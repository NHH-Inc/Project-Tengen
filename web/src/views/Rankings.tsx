import { useMemo, useState } from 'react';
import type { OutcomeModel } from '../lib/outcome';

// Our own ranking of every team: learned contribution per component, at one event or the whole season.

export function Rankings({ model, eventKey, onPredict }: {
  model: OutcomeModel; eventKey: string | null; onPredict?: (team: number) => void;
}) {
  const [query, setQuery] = useState('');
  const comps = model.components
    .map((c, i) => ({ c, i }))
    .filter(({ c }) => c.endsWith('points') || c === model.data.model.total);
  const [sortBy, setSortBy] = useState(model.totalIndex);
  const event = eventKey ? model.data.events[eventKey] : null;
  const rows = useMemo(() => {
    const teams = event ? event.teams : Object.keys(model.data.teams).map(Number);
    const q = query.trim().toLowerCase();
    return teams
      .filter((t) => !q || String(t).startsWith(q) || model.name(t).toLowerCase().includes(q))
      .map((t) => ({ team: t, r: model.rating(t), n: model.played(t) }))
      .sort((a, b) => b.r[sortBy] - a.r[sortBy])
      .slice(0, event ? 200 : 150);
  }, [model, event, query, sortBy]);

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>{event ? `${event.name} — team ratings` : 'Season team ratings'}</h2>
        <span className="muted">points each team adds to its alliance, learned from every 2026 match</span>
      </div>
      <div className="controls">
        <label>Find
          <input type="text" placeholder="team number or name" value={query} onChange={(e) => setQuery(e.target.value)} />
        </label>
      </div>
      <div className="table-scroll">
        <table className="picklist sortable">
          <thead>
            <tr>
              <th>#</th><th>Team</th><th>Name</th>
              {comps.map(({ c, i }) => (
                <th key={c} className={`num ${sortBy === i ? 'sorted' : ''}`} onClick={() => setSortBy(i)} title="Sort">
                  {c === model.data.model.total ? 'Total' : c.replace(/_points$/, '').replace(/_/g, ' ')}
                </th>
              ))}
              <th className="num">Matches</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, k) => (
              <tr key={row.team} onClick={() => onPredict?.(row.team)} className={onPredict ? 'clickable' : ''}>
                <td className="muted">{k + 1}</td>
                <td className="team">{row.team}</td>
                <td className="muted name-cell">{model.name(row.team)}</td>
                {comps.map(({ c, i }) => <td key={c} className={`num ${i === model.totalIndex ? 'score' : ''}`}>{row.r[i].toFixed(1)}</td>)}
                <td className="num muted">{row.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
