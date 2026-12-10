import { useCallback, useEffect, useState } from "react";

/**
 * A local, per-browser researcher notebook: track candidate drug/disease
 * hypotheses with a status and free-text notes while reviewing them. This is
 * deliberately NOT a backend feature -- there is no database table or API
 * endpoint behind it. Entries live only in this browser's localStorage, never
 * reach the server, and are lost if the browser's site data is cleared or a
 * different device or browser is used.
 */

const STORAGE_KEY = "repurposemap.hypothesis-notebook.v1";

export type HypothesisStatus = "idea" | "reviewing" | "planned_experiment" | "dropped";

export const STATUS_LABEL: Record<HypothesisStatus, string> = {
  idea: "Idea",
  reviewing: "Reviewing",
  planned_experiment: "Planned experiment",
  dropped: "Dropped",
};

export const STATUS_ORDER: HypothesisStatus[] = ["idea", "reviewing", "planned_experiment", "dropped"];

export interface HypothesisEntry {
  id: string;
  drugName: string;
  diseaseName: string;
  status: HypothesisStatus;
  notes: string;
  createdAt: string;
  /** Optional: older saved entries do not have these. */
  rationale?: string;
  limitations?: string;
  followUp?: string;
}

function loadEntries(): HypothesisEntry[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as HypothesisEntry[]) : [];
  } catch {
    return [];
  }
}

function saveEntries(entries: HypothesisEntry[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
  } catch {
    // Best effort only: a private window or blocked site data means this
    // session's notebook just will not persist across a reload.
  }
}

export interface Notebook {
  entries: HypothesisEntry[];
  add: (drugName: string, diseaseName: string) => "added" | "exists";
  has: (drugName: string, diseaseName: string) => boolean;
  update: (id: string, patch: Partial<HypothesisEntry>) => void;
  remove: (id: string) => void;
}

export function useNotebook(): Notebook {
  const [entries, setEntries] = useState<HypothesisEntry[]>([]);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    setEntries(loadEntries());
    setLoaded(true);
  }, []);

  useEffect(() => {
    if (loaded) saveEntries(entries);
  }, [entries, loaded]);

  const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

  const has = useCallback(
    (drugName: string, diseaseName: string) =>
      entries.some((entry) => same(entry.drugName, drugName) && same(entry.diseaseName, diseaseName)),
    [entries],
  );

  const add = useCallback(
    (drugName: string, diseaseName: string): "added" | "exists" => {
      const drug = drugName.trim();
      const disease = diseaseName.trim();
      if (entries.some((entry) => same(entry.drugName, drug) && same(entry.diseaseName, disease))) return "exists";
      const entry: HypothesisEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        drugName: drug,
        diseaseName: disease,
        status: "idea",
        notes: "",
        createdAt: new Date().toISOString(),
      };
      setEntries((prev) => [entry, ...prev]);
      return "added";
    },
    [entries],
  );

  const update = useCallback((id: string, patch: Partial<HypothesisEntry>) => {
    setEntries((prev) => prev.map((entry) => (entry.id === id ? { ...entry, ...patch } : entry)));
  }, []);

  const remove = useCallback((id: string) => {
    setEntries((prev) => prev.filter((entry) => entry.id !== id));
  }, []);

  return { entries, add, has, update, remove };
}
