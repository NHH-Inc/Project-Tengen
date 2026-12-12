import { useEffect, useState } from 'react';
import { OutcomeModel, type OutcomeData } from '../lib/outcome';

// The exported outcome model (python -m ingest.strategy export-web) is ~0.6 MB, so it is a lazy
// chunk: the match library and player never pay for it, and it loads once for every strategy view.
let pending: Promise<OutcomeModel> | null = null;

export function loadOutcome(): Promise<OutcomeModel> {
  pending ??= import('../data/outcome-2026.json').then((m) => new OutcomeModel(m.default as unknown as OutcomeData));
  return pending;
}

export function useOutcome(): { model: OutcomeModel | null; error: string | null } {
  const [model, setModel] = useState<OutcomeModel | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadOutcome().then((m) => live && setModel(m)).catch((e) => live && setError(String(e)));
    return () => { live = false; };
  }, []);
  return { model, error };
}

/** A tiny persisted setting (our team, last event) so the hub opens where you left it. */
export function usePersisted<T>(key: string, initial: T): [T, (v: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(`tengen.${key}`);
      return raw == null ? initial : (JSON.parse(raw) as T);
    } catch {
      return initial;
    }
  });
  const set = (v: T) => {
    setValue(v);
    try { localStorage.setItem(`tengen.${key}`, JSON.stringify(v)); } catch { /* private mode */ }
  };
  return [value, set];
}
