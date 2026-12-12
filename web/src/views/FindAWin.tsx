import { useMemo, useState } from 'react';
import { TeamsInput } from '../components/TeamsInput';
import { findAWin, type OutcomeModel } from '../lib/outcome';
import { usePersisted } from '../state/useOutcome';
import { Odds } from './Predictor';

// "Find a win": every role plan for our alliance (score, or defend one named opponent), each scored
// by the outcome model against the opponents' best response. Mirrors ingest/strategy/planner.py.

const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
const DEFENSE_LEVELS: Array<[string, number]> = [
  ['weak (15% of their scoring removed)', 0.15],
  ['average (30%)', 0.30],
  ['strong (45%)', 0.45],
  ['elite (60%)', 0.60],
];

export function FindAWin({ model }: { model: OutcomeModel }) {
  const [ours, setOurs] = usePersisted<number[]>('plan.ours', [254, 1678, 971]);
  const [theirs, setTheirs] = usePersisted<number[]>('plan.theirs', [4414, 1690, 2056]);
  const [side, setSide] = usePersisted<'red' | 'blue'>('plan.side', 'red');
  const [objective, setObjective] = usePersisted<'win' | 'rp'>('plan.objective', 'rp');
  const [defense, setDefense] = useState(0.30);
  const [maxDefenders, setMaxDefenders] = useState(1);

  const result = useMemo(() => {
    if (ours.length === 0 || theirs.length === 0) return null;
    return findAWin(model, ours, theirs, side, objective, () => defense, maxDefenders, true);
  }, [model, ours, theirs, side, objective, defense, maxDefenders]);

  const rpNames = model.data.model.rp_names;
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Find a win</h2>
        <span className="muted">every role plan, scored against the opponents' best answer</span>
      </div>
      <div className="matchup">
        <TeamsInput label="Our alliance" tone="us" value={ours} onChange={setOurs} model={model} />
        <TeamsInput label="Opponents" tone="them" value={theirs} onChange={setTheirs} model={model} />
      </div>
      <div className="controls">
        <label>We are
          <select value={side} onChange={(e) => setSide(e.target.value as 'red' | 'blue')}>
            <option value="red">red</option><option value="blue">blue</option>
          </select>
        </label>
        <label>Optimise for
          <select value={objective} onChange={(e) => setObjective(e.target.value as 'win' | 'rp')}>
            <option value="rp">ranking points (quals)</option>
            <option value="win">winning (playoffs)</option>
          </select>
        </label>
        <label>Our defense is
          <select value={defense} onChange={(e) => setDefense(Number(e.target.value))}>
            {DEFENSE_LEVELS.map(([label, v]) => <option key={v} value={v}>{label}</option>)}
          </select>
        </label>
        <label>Defenders allowed
          <select value={maxDefenders} onChange={(e) => setMaxDefenders(Number(e.target.value))}>
            <option value={0}>none</option><option value={1}>one</option><option value={2}>two</option>
          </select>
        </label>
      </div>

      {!result ? <p className="empty">Enter both alliances.</p> : (
        <>
          <div className="callout good">
            <div className="callout-title">Best plan: {result.best.summary}</div>
            <div className="callout-body">
              Win chance <b>{pct(result.best.winProb)}</b> · expected RP <b>{result.best.expectedRp.toFixed(2)}</b>
              {result.best.summary !== result.baseline.summary ? (
                <> · <span className="good-text">
                  {result.best.winProb >= result.baseline.winProb ? '+' : ''}{((result.best.winProb - result.baseline.winProb) * 100).toFixed(1)} pts win,
                  {' '}{result.best.expectedRp >= result.baseline.expectedRp ? '+' : ''}{(result.best.expectedRp - result.baseline.expectedRp).toFixed(2)} RP
                </span> vs all three scoring</>
              ) : <> · straight scoring is already the best call</>}
            </div>
          </div>
          {result.desperation && (
            <div className="callout warn-box">
              <div className="callout-title">Desperation play: {result.desperation.summary}</div>
              <div className="callout-body">
                Straight up we win {pct(result.baseline.winProb)}. This plan maximises the upset chance
                ({pct(result.desperation.winProb)}) at the cost of expected ranking points.
              </div>
            </div>
          )}

          <h3>All plans</h3>
          <div className="table-scroll">
            <table className="picklist">
              <thead>
                <tr><th>#</th><th>Plan</th><th className="num">Win</th><th className="num">Exp. RP</th>
                  <th className="num">Score</th>
                  {model.data.model.rp_flags.map((f) => <th key={f} className="num">{rpNames[f] ?? f}</th>)}
                  <th>Their best answer</th></tr>
              </thead>
              <tbody>
                {result.plans.map((row, i) => (
                  <tr key={row.summary} className={i === 0 ? 'best' : ''}>
                    <td className="muted">{i + 1}</td>
                    <td className="plan-summary">{row.summary}</td>
                    <td className="num score">{pct(row.winProb)}</td>
                    <td className="num">{row.expectedRp.toFixed(2)}</td>
                    <td className="num">{row.ourScore.toFixed(0)}–{row.theirScore.toFixed(0)}</td>
                    {model.data.model.rp_flags.map((f) => <td key={f} className="num"><Odds p={row.rpOdds[f]} /></td>)}
                    <td className="muted">{row.theirPlan}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            A defender gives up most of its own teleop scoring; the robot it marks loses the share set by
            "our defense is". Once a team's defense has been measured from video (points denied), use that
            level. Opponents are assumed to pick whichever plan hurts us most, so a plan only ranks high
            if it holds up against their best answer.
          </p>
        </>
      )}
    </div>
  );
}
