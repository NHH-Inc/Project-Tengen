import { useEffect, useMemo, useState } from 'react';
import { parseTeams } from '../components/TeamsInput';
import { eventOdds, recommendPick, simulateDraft, type OutcomeModel, type PickRow } from '../lib/outcome';
import { usePersisted } from '../state/useOutcome';

// Alliance selection, live: for our next pick, every candidate scored by the chance it gives us to
// win the event -- the rest of the draft simulated, then the double-elimination playoff played
// thousands of times. Mirrors ingest/strategy/copilot.py.

const pct = (p: number) => `${(p * 100).toFixed(1)}%`;

export function DraftCopilot({ model, eventKey }: { model: OutcomeModel; eventKey: string | null }) {
  const event = eventKey ? model.data.events[eventKey] : null;
  const [us, setUs] = usePersisted<number | null>('copilot.us', null);
  const [rankingText, setRankingText] = useState('');
  const [taken, setTaken] = useState<number[]>([]);
  const [rows, setRows] = useState<PickRow[] | null>(null);
  const [seed, setSeed] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setRankingText(event ? event.ranking.join(' ') : '');
    setTaken([]);
    setRows(null);
  }, [eventKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const ranking = useMemo(() => parseTeams(rankingText), [rankingText]);
  const exclude = useMemo(() => new Set(taken), [taken]);
  const projected = useMemo(() => {
    if (ranking.length < 24) return null;
    return eventOdds(model, simulateDraft(model, ranking, { exclude }), 3000);
  }, [model, ranking, exclude]);

  const run = () => {
    if (us == null) return;
    setBusy(true);
    setError(null);
    // Yield a frame so the button shows "working" before ~0.3 s of simulation.
    setTimeout(() => {
      const res = recommendPick(model, ranking, us, { exclude, candidates: 14, sims: 2500 });
      if ('error' in res) {
        setError(res.error);
        setRows(null);
      } else {
        setRows(res.candidates);
        setSeed(res.seed);
      }
      setBusy(false);
    }, 16);
  };

  const captains = projected?.map((p) => p.teams[0]) ?? [];

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Draft copilot</h2>
        <span className="muted">our pick, by chance to win the event — not by rating alone</span>
      </div>
      {!event && <p className="empty">Choose an event at the top to load its teams and ranking.</p>}
      {event && (
        <>
          <div className="controls">
            <label>Our team
              <select value={us ?? ''} onChange={(e) => { setUs(e.target.value ? Number(e.target.value) : null); setRows(null); }}>
                <option value="">choose…</option>
                {[...event.teams].sort((a, b) => a - b).map((t) => (
                  <option key={t} value={t}>{t} {model.name(t)}</option>
                ))}
              </select>
            </label>
            <button type="button" className="primary" disabled={us == null || busy || ranking.length < 24} onClick={run}>
              {busy ? 'Simulating…' : 'Recommend our pick'}
            </button>
            {us != null && captains.length > 0 && !captains.includes(us) && (
              <span className="warn">With this ranking {us} is not a captain — it would be picked, not picking.</span>
            )}
          </div>
          <label className="ranking-edit">
            <span className="muted">Ranking, best first (estimated from results — paste the live rankings during selection)</span>
            <textarea rows={2} value={rankingText} onChange={(e) => { setRankingText(e.target.value); setRows(null); }} />
          </label>
          {error && <p className="error">{error}</p>}

          {rows && (
            <>
              <h3>Seed {seed}: who to pick</h3>
              <div className="table-scroll">
                <table className="picklist">
                  <thead><tr><th>#</th><th>Pick</th><th>Name</th><th className="num">Win event</th>
                    <th className="num">Reach finals</th><th className="num">Rating</th><th>Projected alliance</th><th></th></tr></thead>
                  <tbody>
                    {rows.map((r, i) => (
                      <tr key={r.pick} className={i === 0 ? 'best' : ''}>
                        <td className="muted">{i + 1}</td>
                        <td className="team">{r.pick}</td>
                        <td className="muted name-cell">{model.name(r.pick)}</td>
                        <td className="num score">{pct(r.winEvent)}</td>
                        <td className="num">{pct(r.reachFinals)}</td>
                        <td className="num">{r.rating.toFixed(0)}</td>
                        <td className="mono">{r.alliance.join(' · ')}</td>
                        <td><button type="button" className="chip" title="Mark as taken by another alliance"
                                    onClick={() => { setTaken([...taken, r.pick]); setRows(null); }}>taken</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {projected && (
            <>
              <h3>Projected playoff odds {taken.length > 0 && <span className="muted">· {taken.length} off the board</span>}</h3>
              <div className="alliance-grid">
                {projected.map((a) => (
                  <div key={a.seed} className={`alliance-card ${us != null && a.teams.includes(us) ? 'ours' : ''}`}>
                    <div className="alliance-seed">A{a.seed}</div>
                    <div className="alliance-teams">{a.teams.join(' · ')}</div>
                    <div className="alliance-odds">
                      <span className="odds-bar"><span style={{ width: `${a.winEvent * 100}%` }} /></span>
                      <b>{pct(a.winEvent)}</b> <span className="muted">win · {pct(a.reachFinals)} finals</span>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
          {taken.length > 0 && (
            <p className="muted">Taken: {taken.join(', ')} · <button type="button" className="linkish" onClick={() => { setTaken([]); setRows(null); }}>reset</button></p>
          )}
          <p className="note">
            Other captains are assumed to pick the best-rated team left; captains follow the real rules (a
            captain picked by a higher seed promotes everyone below). Playoffs are the 8-alliance double
            elimination bracket, finals best of three, every match decided by the validated outcome model.
          </p>
        </>
      )}
    </div>
  );
}
