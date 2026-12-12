import { useState } from 'react';
import type { OutcomeModel, Summary } from '../lib/outcome';

// How often the model was right -- on every official match of the season, each predicted using only
// the matches before it, with hyper-parameters tuned on the previous season. Statbotics' own
// pre-match predictions for the same matches are the yardstick. (ingest/strategy/backtest.py)

// Two-series palette, validated for the dark surface (dataviz validate_palette.js: CVD ΔE 29.8).
const OURS = '#3d84f0';
const THEIRS = '#c9901a';

const pct = (p: number | undefined) => (p == null ? '–' : `${(p * 100).toFixed(1)}%`);

function better(a: number | null | undefined, b: number | null | undefined, lowerIsBetter: boolean) {
  if (a == null || b == null) return '';
  if (a === b) return '';
  return (lowerIsBetter ? a < b : a > b) ? 'win' : 'lose';
}

function CalibrationChart({ ours, theirs }: { ours: Summary; theirs: Summary }) {
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);
  const W = 520;
  const H = 360;
  const m = { l: 48, r: 92, t: 14, b: 40 };
  const x = (p: number) => m.l + p * (W - m.l - m.r);
  const y = (p: number) => H - m.b - p * (H - m.t - m.b);
  const series = [
    { name: 'Tengen', color: OURS, rows: ours.calibration },
    { name: 'Statbotics', color: THEIRS, rows: theirs.calibration },
  ];
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  // End labels: whichever series finishes higher is labelled above its last point, the other below,
  // so the two names never collide.
  const lastActual = (rows: Summary['calibration']) => rows.filter((r) => r.n >= 30).slice(-1)[0]?.actual ?? 0;
  const higher = lastActual(ours.calibration) >= lastActual(theirs.calibration) ? 'Tengen' : 'Statbotics';
  const endAbove = (name: string) => name === higher;
  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
           aria-label="Calibration: predicted win chance against how often red actually won">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} className="grid" />
            <text x={m.l - 8} y={y(t) + 4} className="axis" textAnchor="end">{t * 100}%</text>
            <text x={x(t)} y={H - m.b + 18} className="axis" textAnchor="middle">{t * 100}%</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="ref" />
        <text x={x(0.70)} y={y(0.60)} className="axis ref-label" transform={`rotate(-38 ${x(0.70)} ${y(0.60)})`}>perfect calibration</text>
        {series.map((s) => {
          const pts = s.rows.filter((r) => r.n >= 30);
          const d = pts.map((r, i) => `${i ? 'L' : 'M'}${x(r.predicted)},${y(r.actual)}`).join(' ');
          const last = pts[pts.length - 1];
          return (
            <g key={s.name}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
              {pts.map((r) => (
                <circle key={r.bin} cx={x(r.predicted)} cy={y(r.actual)} r={4.5} fill={s.color}
                        stroke="var(--panel)" strokeWidth={2} />
              ))}
              {pts.map((r) => (
                <circle key={`hit-${r.bin}`} cx={x(r.predicted)} cy={y(r.actual)} r={12} fill="transparent"
                        onMouseEnter={() => setHover({ x: x(r.predicted), y: y(r.actual),
                          text: `${s.name}: said ${pct(r.predicted)} → red won ${pct(r.actual)} (${r.n.toLocaleString()} matches)` })}
                        onMouseLeave={() => setHover(null)} />
              ))}
              {last && <text x={x(last.predicted) + 10} y={y(last.actual) + (endAbove(s.name) ? -6 : 14)}
                             className="series-label">{s.name}</text>}
            </g>
          );
        })}
        <text x={(m.l + W - m.r) / 2} y={H - 4} className="axis-title" textAnchor="middle">predicted chance red wins</text>
        <text x={12} y={(m.t + H - m.b) / 2} className="axis-title" textAnchor="middle"
              transform={`rotate(-90 12 ${(m.t + H - m.b) / 2})`}>how often red won</text>
      </svg>
      {hover && <div className="chart-tip" style={{ left: `${(hover.x / W) * 100}%`, top: `${(hover.y / H) * 100}%` }}>{hover.text}</div>}
      <div className="legend">
        <span><i style={{ background: OURS }} />Tengen</span>
        <span><i style={{ background: THEIRS }} />Statbotics</span>
      </div>
    </div>
  );
}

export function ModelAccuracy({ model }: { model: OutcomeModel }) {
  const v = model.data.validation;
  const ours = v.ours;
  const base = v.baseline;
  const rpNames = model.data.model.rp_names;
  const rows: Array<[string, number | null, number | null, boolean, (n: number | null) => string]> = [
    ['Winner called correctly', ours.accuracy, base.accuracy, false, (n) => pct(n ?? undefined)],
    ['Brier score (lower is better)', ours.brier, base.brier, true, (n) => (n ?? 0).toFixed(4)],
    ['Log loss (lower is better)', ours.log_loss, base.log_loss, true, (n) => (n ?? 0).toFixed(4)],
    ['Score error, RMSE (points)', ours.score_rmse, base.score_rmse, true, (n) => (n ?? 0).toFixed(1)],
  ];
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Model accuracy</h2>
        <span className="muted">every official {model.data.year} match, predicted before it was played</span>
      </div>
      <div className="kpis">
        <div className="kpi"><span>Matches checked</span><b>{ours.matches.toLocaleString()}</b><small>all of {model.data.year}</small></div>
        <div className="kpi"><span>Winner called</span><b>{pct(ours.accuracy)}</b><small>Statbotics {pct(base.accuracy)}</small></div>
        <div className="kpi"><span>Brier score</span><b>{ours.brier.toFixed(3)}</b><small>Statbotics {base.brier.toFixed(3)} · lower is better</small></div>
      </div>

      <h3>Head to head, same matches</h3>
      <table className="picklist compare">
        <thead><tr><th>Measure</th><th className="num">Tengen</th><th className="num">Statbotics</th></tr></thead>
        <tbody>
          {rows.map(([label, a, b, lower, fmt]) => (
            <tr key={label}>
              <td>{label}</td>
              <td className={`num ${better(a, b, lower)}`}>{fmt(a)}</td>
              <td className={`num ${better(b, a, lower)}`}>{fmt(b)}</td>
            </tr>
          ))}
          {Object.entries(ours.ranking_points).map(([flag, row]) => {
            const theirs = base.ranking_points[flag];
            return (
              <tr key={flag}>
                <td>{rpNames[flag] ?? flag} RP — Brier</td>
                <td className={`num ${better(row.brier, theirs?.brier, true)}`}>{row.brier.toFixed(4)}</td>
                <td className={`num ${better(theirs?.brier, row.brier, true)}`}>{theirs ? theirs.brier.toFixed(4) : '–'}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <h3>Are the percentages honest?</h3>
      <p className="muted small">When the model says 70%, red should win about 70% of the time. Points on the dashed line mean it does.</p>
      <CalibrationChart ours={ours} theirs={base} />

      <h3>Through the season</h3>
      <div className="table-scroll">
        <table className="picklist">
          <thead><tr><th>Week</th><th className="num">Matches</th><th className="num">Winner called</th><th className="num">Brier</th></tr></thead>
          <tbody>
            {Object.entries(v.by_week).filter(([, s]) => s.matches > 0).map(([week, s]) => (
              <tr key={week}><td>{week === 'None' ? 'offseason' : week === '8' ? 'Championship' : `Week ${week}`}</td>
                <td className="num">{s.matches.toLocaleString()}</td><td className="num">{pct(s.accuracy)}</td>
                <td className="num">{s.brier?.toFixed(4)}</td></tr>
            ))}
            {Object.entries(v.by_level).map(([level, s]) => (
              <tr key={level} className="subtotal"><td>All {level}</td><td className="num">{s.matches.toLocaleString()}</td>
                <td className="num">{pct(s.accuracy)}</td><td className="num">{s.brier?.toFixed(4)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        Method: matches are replayed in the order they were played; each is predicted from earlier matches
        only, then learned from. The model's settings were tuned on {model.data.prior_year ?? 'the previous'} and
        frozen before {model.data.year} was scored, so nothing here was fitted to the results it is judged on.
        Reproduce with <code>python -m ingest.strategy backtest --year {model.data.year}</code>.
      </p>
    </div>
  );
}
