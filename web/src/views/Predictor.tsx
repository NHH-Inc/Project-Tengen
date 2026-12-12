import { useMemo } from 'react';
import { TeamsInput } from '../components/TeamsInput';
import type { OutcomeModel } from '../lib/outcome';
import { usePersisted } from '../state/useOutcome';

// Any matchup -> win probability, predicted score, ranking-point odds and where the points come
// from. Every number is the validated outcome model (ingest/strategy/ratings.py) run client-side.

const pct = (p: number) => `${(p * 100).toFixed(p > 0.995 || p < 0.005 ? 1 : 0)}%`;

function pretty(name: string): string {
  return name.replace(/_/g, ' ').replace(/\bno foul\b/, 'total (no fouls)');
}

export function Predictor({ model }: { model: OutcomeModel }) {
  const [red, setRed] = usePersisted<number[]>('predict.red', [254, 1678, 971]);
  const [blue, setBlue] = usePersisted<number[]>('predict.blue', [4414, 1690, 2056]);
  const ready = red.length > 0 && blue.length > 0;
  const pred = useMemo(() => (ready ? model.predict(red, blue) : null), [model, red, blue, ready]);
  const rpNames = model.data.model.rp_names;
  const pointComponents = model.components
    .map((c, i) => ({ c, i }))
    .filter(({ c }) => !c.endsWith('_rp') && !c.startsWith('rp_'));

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Match predictor</h2>
        <span className="muted">any six teams · learned from every 2026 match · checked against real results</span>
      </div>
      <div className="matchup">
        <TeamsInput label="Red alliance" tone="red" value={red} onChange={setRed} model={model} />
        <button type="button" className="swap" title="Swap alliances" onClick={() => { setRed(blue); setBlue(red); }}>⇄</button>
        <TeamsInput label="Blue alliance" tone="blue" value={blue} onChange={setBlue} model={model} />
      </div>

      {!pred ? <p className="empty">Enter both alliances.</p> : (
        <>
          <div className="winbar" role="img" aria-label={`Red ${pct(pred.redWinProb)} to win`}>
            <div className="winbar-red" style={{ width: `${pred.redWinProb * 100}%` }}>
              {pred.redWinProb >= 0.12 && <span>Red {pct(pred.redWinProb)}</span>}
            </div>
            <div className="winbar-blue">
              {pred.redWinProb <= 0.88 && <span>Blue {pct(1 - pred.redWinProb)}</span>}
            </div>
          </div>

          <div className="kpis">
            <div className="kpi red"><span>Red predicted</span><b>{pred.redScore.toFixed(0)}</b></div>
            <div className="kpi"><span>Margin</span><b>{pred.margin >= 0 ? '+' : ''}{pred.margin.toFixed(0)}</b>
              <small>± {pred.sigma.toFixed(0)} typical</small></div>
            <div className="kpi blue"><span>Blue predicted</span><b>{pred.blueScore.toFixed(0)}</b></div>
          </div>

          <h3>Ranking-point odds</h3>
          <table className="picklist">
            <thead><tr><th>Bonus RP</th><th className="num">Red</th><th className="num">Blue</th></tr></thead>
            <tbody>
              {model.data.model.rp_flags.map((flag) => (
                <tr key={flag}>
                  <td>{rpNames[flag] ?? flag}</td>
                  <td className="num"><Odds p={pred.redRp[flag]} tone="red" /></td>
                  <td className="num"><Odds p={pred.blueRp[flag]} tone="blue" /></td>
                </tr>
              ))}
            </tbody>
          </table>

          <h3>Where the points come from</h3>
          <div className="table-scroll">
            <table className="picklist">
              <thead>
                <tr><th>Component</th>{red.map((t) => <th key={`r${t}`} className="num red-text">{t}</th>)}
                  {blue.map((t) => <th key={`b${t}`} className="num blue-text">{t}</th>)}</tr>
              </thead>
              <tbody>
                {pointComponents.map(({ c, i }) => (
                  <tr key={c} className={c === model.data.model.total ? 'best' : ''}>
                    <td>{pretty(c)}</td>
                    {red.map((t) => <td key={`r${t}`} className="num">{model.rating(t)[i].toFixed(1)}</td>)}
                    {blue.map((t) => <td key={`b${t}`} className="num">{model.rating(t)[i].toFixed(1)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            Each number is that team's learned contribution to its alliance. A win chance is the predicted
            margin over the typical spread of real 2026 margins; see <b>Model accuracy</b> for how often
            these calls came true.
          </p>
        </>
      )}
    </div>
  );
}

export function Odds({ p, tone }: { p: number | undefined; tone?: 'red' | 'blue' }) {
  if (p == null) return <span className="muted">–</span>;
  return (
    <span className="odds">
      <span className={`odds-bar ${tone ?? ''}`}><span style={{ width: `${p * 100}%` }} /></span>
      {pct(p)}
    </span>
  );
}
