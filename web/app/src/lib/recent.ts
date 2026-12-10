const KEY = "repurposemap.recent-diseases.v1";
const LIMIT = 5;

/** Most recent first, case-insensitive duplicates removed, capped. Pure so it can be tested. */
export function pushRecent(list: readonly string[], name: string): string[] {
  const trimmed = name.trim();
  if (trimmed.length === 0) return [...list];
  const rest = list.filter((item) => item.toLowerCase() !== trimmed.toLowerCase());
  return [trimmed, ...rest].slice(0, LIMIT);
}

export function loadRecent(): string[] {
  try {
    const raw = window.localStorage.getItem(KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === "string").slice(0, LIMIT) : [];
  } catch {
    return [];
  }
}

export function saveRecent(list: readonly string[]): void {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(list));
  } catch {
    // A private window or blocked site data just means recents do not persist.
  }
}
