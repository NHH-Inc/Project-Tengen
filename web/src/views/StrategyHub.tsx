import { useMemo } from 'react';
import { useOutcome, usePersisted } from '../state/useOutcome';
import { DraftCopilot } from './DraftCopilot';
import { FindAWin } from './FindAWin';
import { MatchPlan } from './MatchPlan';
import { ModelAccuracy } from './ModelAccuracy';
import { PickList } from './PickList';
import { Predictor } from './Predictor';
import { Rankings } from './Rankings';
import { Sim } from './Sim';
import { TeamProfiles } from './TeamProfiles';

// The Strategy workspace: everything that answers "what should we do?" for an event, independent of
// which match video is open. Two families of tools share it:
//   * outcome-model tools (results-driven, work for every team at every event today), and
//   * video-scouting tools (driven by our own analysed matches: positions, autos, zones).

export type StrategyPage =
  | 'predict' | 'findawin' | 'copilot' | 'ratings' | 'accuracy'
  | 'picklist' | 'matchplan' | 'profiles' | 'sim';

const OUTCOME_PAGES: Array<[StrategyPage, string]> = [
  ['predict', 'Match predictor'],
  ['findawin', 'Find a win'],
  ['copilot', 'Draft copilot'],
  ['ratings', 'Team ratings'],
  ['accuracy', 'Model accuracy'],
];
const VIDEO_PAGES: Array<[StrategyPage, string]> = [
  ['profiles', 'Team profiles'],
  ['matchplan', 'Match plan'],
  ['picklist', 'Pick list'],
  ['sim', 'Field sim'],
];

export function StrategyHub({ page, onPage, profileTeam, onProfileTeam }: {
  page: StrategyPage;
  onPage: (page: StrategyPage) => void;
  profileTeam: number | null;
  onProfileTeam: (team: number | null) => void;
}) {
  const { model, error } = useOutcome();
  const [eventKey, setEventKey] = usePersisted<string | null>('hub.event', null);
  const events = useMemo(
    () => (model ? Object.entries(model.data.events).sort((a, b) => a[1].name.localeCompare(b[1].name)) : []),
    [model],
  );
  const validated = model?.data.validation;

  return (
    <div className="hub">
      <header className="hub-head">
        <div className="hub-title">
          <h1>Strategy</h1>
          {validated && (
            <span className="trust" title="Every official match of the season, each predicted before it was played">
              ✓ validated on {validated.ours.matches.toLocaleString()} real matches · winner called {(validated.ours.accuracy * 100).toFixed(1)}%
              · Brier {validated.ours.brier.toFixed(3)} (Statbotics {validated.baseline.brier.toFixed(3)})
            </span>
          )}
        </div>
        <label className="event-pick">
          <span className="muted">Event</span>
          <select value={eventKey ?? ''} onChange={(e) => setEventKey(e.target.value || null)} disabled={!model}>
            <option value="">All {model?.data.year ?? ''} teams</option>
            {events.map(([key, ev]) => (
              <option key={key} value={key}>{ev.name}{ev.week != null ? ` · wk ${ev.week}` : ''}</option>
            ))}
          </select>
        </label>
      </header>

      <nav className="subnav" aria-label="Strategy tools">
        <span className="subnav-group">From match results</span>
        {OUTCOME_PAGES.map(([id, label]) => (
          <button key={id} type="button" className={page === id ? 'on' : ''} onClick={() => onPage(id)}>{label}</button>
        ))}
        <span className="subnav-group">From our video</span>
        {VIDEO_PAGES.map(([id, label]) => (
          <button key={id} type="button" className={page === id ? 'on' : ''} onClick={() => onPage(id)}>{label}</button>
        ))}
      </nav>

      {error && <p className="error">Could not load the outcome model: {error}</p>}
      {!model && !error && OUTCOME_PAGES.some(([id]) => id === page) && <div className="panel"><p className="empty">Loading the outcome model…</p></div>}

      {model && page === 'predict' && <Predictor model={model} />}
      {model && page === 'findawin' && <FindAWin model={model} />}
      {model && page === 'copilot' && <DraftCopilot model={model} eventKey={eventKey} />}
      {model && page === 'ratings' && <Rankings model={model} eventKey={eventKey} />}
      {model && page === 'accuracy' && <ModelAccuracy model={model} />}
      {page === 'profiles' && <TeamProfiles team={profileTeam} onSelectTeam={onProfileTeam} />}
      {page === 'matchplan' && <MatchPlan />}
      {page === 'picklist' && <PickList />}
      {page === 'sim' && <Sim />}
    </div>
  );
}
