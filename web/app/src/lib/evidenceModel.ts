import type { components } from "@repurposemap/api-client";

type SafetyEvidence = components["schemas"]["SafetyEvidence"];

export const SOURCE_LABEL: Record<string, string> = {
  pubmed: "PubMed",
  clinical_trials: "ClinicalTrials.gov",
  openfda: "openFDA label",
  dailymed: "DailyMed label",
};

export function collapse(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

/** Text cut at a word boundary. Returns the original when it already fits. */
export function excerpt(text: string | null | undefined, limit: number): string {
  const clean = collapse(text ?? "");
  if (clean.length <= limit) return clean;
  const cut = clean.slice(0, limit);
  const lastSpace = cut.lastIndexOf(" ");
  return `${(lastSpace > limit * 0.6 ? cut.slice(0, lastSpace) : cut).trimEnd()}...`;
}

/** The first sentence, or the first `limit` characters when there is no early full stop. */
export function headline(text: string, limit = 120): string {
  const clean = collapse(text);
  const stop = clean.search(/[.;:](\s|$)/);
  const sentence = stop > 10 && stop <= limit ? clean.slice(0, stop) : clean;
  return excerpt(sentence, limit);
}

/** True when the title itself names the drug. This only orders a list; it says nothing about whether the paper supports the drug. */
export function titleNamesDrug(title: string, drug: string): boolean {
  const name = drug.trim().toLowerCase();
  return name.length > 0 && title.toLowerCase().includes(name);
}

export function byDrugInTitle<T extends { title: string }>(records: T[], drug: string): T[] {
  return [...records.filter((r) => titleNamesDrug(r.title, drug)), ...records.filter((r) => !titleNamesDrug(r.title, drug))];
}

export function yearOf(date: string | null | undefined): string | null {
  const match = date?.match(/^\d{4}/);
  return match ? match[0] : null;
}

export function humanize(code: string): string {
  const text = code.replace(/_/g, " ").toLowerCase();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function phaseLabel(phase: string | null | undefined): string | null {
  if (!phase) return null;
  if (phase === "NA") return "Phase not applicable";
  return phase
    .split(/[_|/]/)
    .map((part) => part.replace(/^PHASE/, "Phase "))
    .join(" / ");
}

export type StatusMeaning = "ok" | "active" | "caution" | "neutral";

export function trialStatusMeaning(status: string | null | undefined): StatusMeaning {
  if (!status) return "neutral";
  if (status === "COMPLETED") return "ok";
  if (status === "RECRUITING" || status === "ACTIVE_NOT_RECRUITING" || status === "ENROLLING_BY_INVITATION" || status === "NOT_YET_RECRUITING") return "active";
  if (status === "TERMINATED" || status === "WITHDRAWN" || status === "SUSPENDED") return "caution";
  return "neutral";
}

const SECTION_LABEL: Record<string, string> = {
  boxed_warning: "Boxed warning",
  contraindications: "Contraindications",
  warnings: "Warnings",
  warnings_and_cautions: "Warnings and precautions",
  adverse_reactions: "Adverse reactions",
};

export interface SafetyView {
  /** What kind of label text this record carries. */
  category: string;
  /** A one-line lead taken from the label text itself. */
  headline: string;
  /** A longer clipped excerpt. */
  excerpt: string;
  /** "regulatory" = the label's own warning text; "listing" = a label exists but no warning text was fetched; "empty" = the label has none. */
  kind: "regulatory" | "listing" | "empty";
  publishedDate: string | null;
}

/** Turns a safety record into something scannable. Everything shown is taken from the record's own text: the category is the label
 * section the openFDA description starts with, and nothing is inferred about severity. */
export function safetyView(record: Pick<SafetyEvidence, "source" | "description" | "boxed_warning_present">): SafetyView {
  if (record.source === "dailymed") {
    const match = record.description.match(/^(.*?)\s*\(published ([^)]+)\)\s*$/);
    const title = match ? (match[1] ?? record.description) : record.description;
    return { category: "Label on file", headline: excerpt(title, 140), excerpt: "", kind: "listing", publishedDate: match?.[2] ?? null };
  }
  const section = record.description.match(/^(boxed_warning|contraindications|warnings_and_cautions|warnings|adverse_reactions):\s*([\s\S]*)$/);
  if (!section) return { category: "No warning text", headline: "This label has no boxed warning, contraindication, warnings or adverse-reactions text.", excerpt: "", kind: "empty", publishedDate: null };
  const key = section[1] ?? "";
  const body = section[2] ?? "";
  const category = SECTION_LABEL[key] ?? humanize(key);
  return { category, headline: headline(body.replace(/^(boxed warning|warning|warnings)[:\s-]*/i, "")), excerpt: excerpt(body, 360), kind: "regulatory", publishedDate: null };
}

const HOUR = 3_600_000;

/** "Updated 3 hours ago" for recent retrievals, otherwise "Retrieved Dec 9, 2026". Null for a missing or unreadable time. */
export function freshness(iso: string | null | undefined, now: Date = new Date()): string | null {
  if (!iso) return null;
  const then = new Date(iso);
  if (Number.isNaN(then.getTime())) return null;
  const age = now.getTime() - then.getTime();
  if (age >= 0 && age < HOUR) return "Updated less than an hour ago";
  if (age >= 0 && age < 48 * HOUR) {
    const hours = Math.floor(age / HOUR);
    return `Updated ${hours} ${hours === 1 ? "hour" : "hours"} ago`;
  }
  return `Retrieved ${then.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" })}`;
}

export function snapshotDate(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
}
