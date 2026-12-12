// The outcome model, client-side: match predictions, find-a-win plans and the draft copilot.
//
// MIRRORS THE PYTHON -- ingest/strategy/ratings.py (predict), planner.py (findAWin) and
// copilot.py (simulateDraft / eventOdds / recommendPick). The Python holds the authoritative
// tests and the validation backtest; change it first, then port here, or the two drift.
// The data comes from `python -m ingest.strategy export-web` (web/src/data/outcome-<year>.json).

export interface OutcomeData {
  year: number;
  generated: string;
  matches: number;
  prior_year: number | null;
  model: {
    total: string;
    components: string[];
    rp_flags: string[];
    rp_names: Record<string, string>;
    sigma: number;
    foul_mean: number;
    mean: Record<string, number>;
    rp_models: Record<string, { bias: number; weights: number[] }>;
  };
  /** team -> [matches played, ...rating per component in model.components order] */
  teams: Record<string, number[]>;
  names: Record<string, string>;
  events: Record<string, { name: string; week: number | null; type: string | null; teams: number[]; ranking: number[] }>;
  validation: {
    ours: Summary;
    baseline: Summary;
    by_week: Record<string, { matches: number; accuracy?: number; brier?: number }>;
    by_level: Record<string, { matches: number; accuracy?: number; brier?: number }>;
  };
}

export interface Summary {
  matches: number;
  accuracy: number;
  brier: number;
  log_loss: number;
  score_rmse: number | null;
  score_mae: number | null;
  calibration: Array<{ bin: string; n: number; predicted: number; actual: number }>;
  ranking_points: Record<string, { n: number; brier: number; accuracy: number }>;
}

export type Adjustments = Map<number, number[]>;

export interface Prediction {
  redWinProb: number;
  redScore: number;
  blueScore: number;
  margin: number;
  sigma: number;
  red: number[];
  blue: number[];
  redRp: Record<string, number>;
  blueRp: Record<string, number>;
}

/** Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7) -- matches Python's math.erf to the digits shown. */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}

export function normCdf(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

export const isRpFlag = (name: string) => name.startsWith('rp_') || name.endsWith('_rp');

export class OutcomeModel {
  readonly data: OutcomeData;
  readonly components: string[];
  readonly totalIndex: number;

  constructor(data: OutcomeData) {
    this.data = data;
    this.components = data.model.components;
    this.totalIndex = this.components.indexOf(data.model.total);
  }

  known(team: number): boolean {
    return String(team) in this.data.teams;
  }

  name(team: number): string {
    return this.data.names[String(team)] ?? '';
  }

  played(team: number): number {
    return this.data.teams[String(team)]?.[0] ?? 0;
  }

  /** A team's per-component rating; an unseen team starts at the season average share. */
  rating(team: number): number[] {
    const row = this.data.teams[String(team)];
    if (row) return row.slice(1);
    return this.components.map((c) => (this.data.model.mean[c] ?? 0) / 3);
  }

  total(team: number): number {
    return this.rating(team)[this.totalIndex];
  }

  alliance(teams: number[], adj?: Adjustments): number[] {
    const out = this.components.map(() => 0);
    for (const team of teams) {
      const r = this.rating(team);
      const extra = adj?.get(team);
      for (let i = 0; i < out.length; i++) out[i] += r[i] + (extra?.[i] ?? 0);
    }
    return out;
  }

  private rpOdds(predicted: number[]): Record<string, number> {
    const out: Record<string, number> = {};
    const feats = this.components.map((c, i) => predicted[i] / Math.max(Math.abs(this.data.model.mean[c] ?? 1), 1));
    for (const flag of this.data.model.rp_flags) {
      const m = this.data.model.rp_models[flag];
      let z = m.bias;
      for (let i = 0; i < feats.length; i++) z += (m.weights[i] ?? 0) * feats[i];
      z = Math.max(-30, Math.min(30, z));
      out[flag] = 1 / (1 + Math.exp(-z));
    }
    return out;
  }

  predict(red: number[], blue: number[], adj?: Adjustments): Prediction {
    const r = this.alliance(red, adj);
    const b = this.alliance(blue, adj);
    const margin = r[this.totalIndex] - b[this.totalIndex];
    const sigma = this.data.model.sigma;
    return {
      redWinProb: normCdf(margin / sigma),
      redScore: r[this.totalIndex] + this.data.model.foul_mean,
      blueScore: b[this.totalIndex] + this.data.model.foul_mean,
      margin,
      sigma,
      red: r,
      blue: b,
      redRp: this.rpOdds(r),
      blueRp: this.rpOdds(b),
    };
  }
}

// ------------------------------------------------------------------ find a win (planner.py)

export const DEFENDER_COST = 0.85;
export const DEFAULT_TELEOP_SHARE = 0.6;
export const PRIOR_EFFECTIVENESS = 0.3;
export const RP_WIN = 3;
export const DESPERATION_BELOW = 0.3;

export interface Role { role: 'score' | 'defend'; target: number | null }
export type Plan = Map<number, Role>;

const untouched = (name: string) =>
  name.includes('auto') || name.includes('endgame') || isRpFlag(name) || name === 'rp' || name === 'tiebreaker_points';

export function teleopShare(model: OutcomeModel, team: number): number {
  const r = model.rating(team);
  const total = r[model.totalIndex];
  if (total <= 0) return DEFAULT_TELEOP_SHARE;
  const teleopIdx = model.components.findIndex((c) => c.startsWith('teleop') && c.endsWith('points'));
  if (teleopIdx >= 0) return Math.min(Math.max(r[teleopIdx] / total, 0), 1);
  let other = 0;
  model.components.forEach((c, i) => {
    if (i !== model.totalIndex && c.includes('points') && (c.includes('auto') || c.includes('endgame'))) other += r[i];
  });
  return other ? Math.min(Math.max(1 - other / total, 0), 1) : DEFAULT_TELEOP_SHARE;
}

function reduce(model: OutcomeModel, team: number, fraction: number, into: Adjustments) {
  const r = model.rating(team);
  const adj = into.get(team) ?? model.components.map(() => 0);
  model.components.forEach((c, i) => {
    if (i === model.totalIndex) adj[i] -= fraction * teleopShare(model, team) * r[i];
    else if (!untouched(c)) adj[i] -= fraction * Math.max(r[i], 0);
  });
  into.set(team, adj);
}

export function plansFor(alliance: number[], opponents: number[], maxDefenders = 1): Plan[] {
  const choices: Role[] = [{ role: 'score', target: null }, ...opponents.map((o) => ({ role: 'defend' as const, target: o }))];
  const plans: Plan[] = [];
  const walk = (i: number, roles: Role[]) => {
    if (i === alliance.length) {
      const defenders = roles.filter((r) => r.role === 'defend');
      if (defenders.length > maxDefenders) return;
      if (new Set(defenders.map((d) => d.target)).size !== defenders.length) return;
      plans.push(new Map(alliance.map((t, k) => [t, roles[k]])));
      return;
    }
    for (const c of choices) walk(i + 1, [...roles, c]);
  };
  walk(0, []);
  return plans;
}

export function planAdjustments(model: OutcomeModel, plan: Plan, effectiveness: (team: number) => number): Adjustments {
  const adj: Adjustments = new Map();
  for (const [team, role] of plan) {
    if (role.role !== 'defend' || role.target == null) continue;
    reduce(model, team, DEFENDER_COST, adj);
    reduce(model, role.target, effectiveness(team), adj);
  }
  return adj;
}

export function describePlan(plan: Plan): string {
  const parts = [...plan].filter(([, r]) => r.role === 'defend').map(([t, r]) => `${t} defends ${r.target}`);
  return parts.length === 0 ? 'All three score' : `${parts.join('; ')}; others score`;
}

export interface PlanRow {
  plan: Plan;
  summary: string;
  winProb: number;
  expectedRp: number;
  ourScore: number;
  theirScore: number;
  rpOdds: Record<string, number>;
  theirPlan: string;
}

export interface FindAWinResult {
  objective: 'win' | 'rp';
  baseline: PlanRow;
  best: PlanRow;
  plans: PlanRow[];
  desperation: PlanRow | null;
}

export function findAWin(
  model: OutcomeModel, ours: number[], theirs: number[], ourSide: 'red' | 'blue',
  objective: 'win' | 'rp', effectiveness: (team: number) => number = () => PRIOR_EFFECTIVENESS,
  maxDefenders = 1, opponentResponse = true,
): FindAWinResult {
  const ourPlans = plansFor(ours, theirs, maxDefenders);
  const theirPlans = opponentResponse
    ? plansFor(theirs, ours, maxDefenders)
    : [new Map(theirs.map((t) => [t, { role: 'score', target: null } as Role]))];
  const [red, blue] = ourSide === 'red' ? [ours, theirs] : [theirs, ours];
  const key: 'winProb' | 'expectedRp' = objective === 'win' ? 'winProb' : 'expectedRp';
  const rows: PlanRow[] = ourPlans.map((plan) => {
    let worst: PlanRow | null = null;
    for (const response of theirPlans) {
      const adj = planAdjustments(model, plan, effectiveness);
      for (const [team, extra] of planAdjustments(model, response, effectiveness)) {
        const slot = adj.get(team) ?? model.components.map(() => 0);
        extra.forEach((v, i) => { slot[i] += v; });
        adj.set(team, slot);
      }
      const p = model.predict(red, blue, adj);
      const winProb = ourSide === 'red' ? p.redWinProb : 1 - p.redWinProb;
      const rpOdds = ourSide === 'red' ? p.redRp : p.blueRp;
      const row: PlanRow = {
        plan, summary: describePlan(plan), winProb,
        expectedRp: RP_WIN * winProb + Object.values(rpOdds).reduce((a, b) => a + b, 0),
        ourScore: ourSide === 'red' ? p.redScore : p.blueScore,
        theirScore: ourSide === 'red' ? p.blueScore : p.redScore,
        rpOdds, theirPlan: describePlan(response),
      };
      if (worst == null || row[key] < worst[key]) worst = row;
    }
    return worst!;
  });
  rows.sort((a, b) => b[key] - a[key]);
  const baseline = rows.find((r) => r.summary === 'All three score') ?? rows[0];
  const best = rows[0];
  const byWin = rows.reduce((a, b) => (b.winProb > a.winProb ? b : a), rows[0]);
  return {
    objective, baseline, best, plans: rows.slice(0, 8),
    desperation: baseline.winProb < DESPERATION_BELOW && byWin !== best ? byWin : null,
  };
}

// ------------------------------------------------------------------ draft copilot (copilot.py)

const BRACKET: Array<[number, string, string]> = [
  [1, 's1', 's8'], [2, 's4', 's5'], [3, 's2', 's7'], [4, 's3', 's6'],
  [5, 'l1', 'l2'], [6, 'l3', 'l4'], [7, 'w1', 'w2'], [8, 'w3', 'w4'],
  [9, 'l7', 'w6'], [10, 'l8', 'w5'], [11, 'w7', 'w8'], [12, 'w10', 'w9'],
  [13, 'l11', 'w12'],
];

/** Deterministic PRNG so the same board gives the same odds on every render. */
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function simulateDraft(
  model: OutcomeModel, ranking: number[], opts: { alliances?: number; rounds?: number; forced?: Map<number, number>; exclude?: Set<number>; declined?: Set<number> } = {},
): number[][] {
  const alliances = opts.alliances ?? 8;
  const rounds = opts.rounds ?? 2;
  const forced = new Map(opts.forced ?? []);
  const taken = new Set<number>(opts.exclude ?? []);
  const declined = opts.declined ?? new Set<number>();
  const teams: number[][] = [];
  const pool = () => ranking.filter((t) => !taken.has(t));
  const pickFor = (index: number) => {
    const available = pool().filter((t) => !declined.has(t));
    if (available.length === 0) return;
    let team = forced.get(index + 1);
    forced.delete(index + 1);
    if (team == null || taken.has(team)) team = available.reduce((a, b) => (model.total(b) > model.total(a) ? b : a));
    teams[index].push(team);
    taken.add(team);
  };
  for (let i = 0; i < alliances; i++) {
    const available = pool();
    if (available.length === 0) break;
    teams.push([available[0]]);
    taken.add(available[0]);
    pickFor(i);
  }
  for (let round = 1; round < rounds; round++) {
    const order = [...teams.keys()];
    if (round % 2 === 1) order.reverse();
    for (const i of order) pickFor(i);
  }
  return teams;
}

export interface EventOdds { seed: number; teams: number[]; winEvent: number; reachFinals: number }

export function eventOdds(model: OutcomeModel, alliances: number[][], sims = 4000, seed = 7): EventOdds[] {
  const n = alliances.length;
  const matrix = Array.from({ length: n }, () => Array(n).fill(0.5) as number[]);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const p = model.predict(alliances[i], alliances[j]).redWinProb;
      matrix[i][j] = p;
      matrix[j][i] = 1 - p;
    }
  }
  const rng = mulberry32(seed);
  const wins = Array(n).fill(0) as number[];
  const finals = Array(n).fill(0) as number[];
  for (let s = 0; s < sims; s++) {
    const res = new Map<string, number>();
    const slot = (name: string) => (name[0] === 's' ? Number(name.slice(1)) - 1 : res.get(name)!);
    for (const [m, an, bn] of BRACKET) {
      const a = slot(an);
      const b = slot(bn);
      const aWins = rng() < matrix[a][b];
      res.set(`w${m}`, aWins ? a : b);
      res.set(`l${m}`, aWins ? b : a);
    }
    const upper = res.get('w11')!;
    const lower = res.get('w13')!;
    let wu = 0;
    let wl = 0;
    while (wu < 2 && wl < 2) {
      if (rng() < matrix[upper][lower]) wu++; else wl++;
    }
    const champ = wu === 2 ? upper : lower;
    wins[champ]++;
    finals[upper]++;
    finals[lower]++;
  }
  return alliances.map((teams, i) => ({ seed: i + 1, teams, winEvent: wins[i] / sims, reachFinals: finals[i] / sims }));
}

export interface PickRow { pick: number; rating: number; alliance: number[]; winEvent: number; reachFinals: number }

export function recommendPick(
  model: OutcomeModel, ranking: number[], us: number, opts: { candidates?: number; sims?: number; exclude?: Set<number> } = {},
): { seed: number; candidates: PickRow[]; bestRated: number | null } | { error: string } {
  const exclude = opts.exclude ?? new Set<number>();
  const base = simulateDraft(model, ranking, { exclude });
  const seat = base.findIndex((a) => a.includes(us));
  if (seat < 0 || base[seat][0] !== us) return { error: `${us} is not an alliance captain with this ranking` };
  const takenBefore = new Set<number>([...base.slice(0, seat).flat(), us, ...exclude]);
  const pool = ranking.filter((t) => !takenBefore.has(t)).sort((a, b) => model.total(b) - model.total(a));
  const rows: PickRow[] = pool.slice(0, opts.candidates ?? 12).map((pick) => {
    const alliances = simulateDraft(model, ranking, { forced: new Map([[seat + 1, pick]]), exclude });
    const odds = eventOdds(model, alliances, opts.sims ?? 2500);
    return { pick, rating: model.total(pick), alliance: odds[seat].teams, winEvent: odds[seat].winEvent, reachFinals: odds[seat].reachFinals };
  });
  rows.sort((a, b) => b.winEvent - a.winEvent || b.reachFinals - a.reachFinals);
  return { seed: seat + 1, candidates: rows, bestRated: pool[0] ?? null };
}
