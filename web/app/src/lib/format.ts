/** Readable form of a PubMed/ClinicalTrials.gov date string, kept as reported when it is not a plain date. */
export function shortDate(value: string | null | undefined): string {
  if (!value) return "";
  return value.length > 10 ? value.slice(0, 10) : value;
}

/** Score to a fixed number of places, for tabular display. */
export function fixed(value: number | null | undefined, places = 3): string {
  return value === null || value === undefined ? "n/a" : value.toFixed(places);
}

export function plural(count: number, singular: string, pluralForm = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}
