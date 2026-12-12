import { useEffect, useState } from 'react';
import type { OutcomeModel } from '../lib/outcome';

// Type team numbers ("254 1678 971" or "254,1678,971"); each becomes a chip with the team's name
// and rating, and unknown numbers are flagged instead of silently predicted at the league average.

export function parseTeams(text: string): number[] {
  return [...new Set(text.split(/[^0-9]+/).filter(Boolean).map(Number))].filter((n) => n > 0);
}

export function TeamsInput(props: {
  label: string;
  tone?: 'red' | 'blue' | 'us' | 'them';
  value: number[];
  onChange: (teams: number[]) => void;
  model: OutcomeModel;
  max?: number;
  placeholder?: string;
}) {
  const { label, tone, value, onChange, model, max = 3, placeholder } = props;
  const [text, setText] = useState(value.join(' '));
  useEffect(() => {
    if (parseTeams(text).join(' ') !== value.join(' ')) setText(value.join(' '));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
  return (
    <div className={`teams-input ${tone ?? ''}`}>
      <label>
        <span className="teams-label">{label}</span>
        <input
          type="text"
          value={text}
          placeholder={placeholder ?? 'e.g. 254 1678 971'}
          onChange={(e) => {
            setText(e.target.value);
            onChange(parseTeams(e.target.value).slice(0, max));
          }}
        />
      </label>
      <div className="team-chips">
        {value.map((team) => (
          <span key={team} className={`team-chip ${model.known(team) ? '' : 'unknown'}`}
                title={model.known(team) ? `${model.played(team)} matches rated` : 'No 2026 matches: predicted at the league average'}>
            <b>{team}</b>
            <span className="team-chip-name">{model.name(team) || (model.known(team) ? '' : 'unknown')}</span>
            <span className="team-chip-rating">{model.total(team).toFixed(0)}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
