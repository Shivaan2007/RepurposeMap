import type { components } from "@repurposemap/api-client";

export type RankingResponse = components["schemas"]["RankingResponse"];
export type CandidateDrug = components["schemas"]["CandidateDrug"];
export type EvidenceLookupResponse = components["schemas"]["EvidenceLookupResponse"];
export type SystemInfoResponse = components["schemas"]["SystemInfoResponse"];
export type SupportedDiseaseSummary = components["schemas"]["SupportedDiseaseSummary"];

export type QueryState =
  | { phase: "idle" }
  | { phase: "loading" }
  | { phase: "error"; message: string }
  | { phase: "done"; result: RankingResponse };

export interface Pin {
  drugId: string;
  drugName: string;
  rank: number | null;
  score: number | null;
}

/** What the researcher is currently inspecting, taken from the ranking. Follows them across views. */
export interface SelectedCandidate {
  drugId: string;
  drugName: string;
  rank: number;
  score: number | null;
  pathCount: number;
}

/** A summary of the last evidence lookup for a drug and disease, kept so the context bar and pane can show counts and freshness. */
export interface EvidenceMeta {
  drug: string;
  disease: string;
  retrievedAt: string | null;
  pubmed: number;
  trials: number;
  labels: number;
  boxed: number;
  failed: string[];
}

export function summariseEvidence(result: EvidenceLookupResponse): EvidenceMeta {
  const safety = result.bundle.safety ?? [];
  return {
    drug: result.query.drug_name,
    disease: result.query.disease_name,
    retrievedAt: result.bundle.generated_at ?? null,
    pubmed: result.bundle.pubmed?.length ?? 0,
    trials: result.bundle.clinical_trials?.length ?? 0,
    labels: safety.length,
    boxed: safety.filter((record) => record.boxed_warning_present).length,
    failed: result.source_status.filter((status) => !status.succeeded).map((status) => status.source),
  };
}

export function evidenceKey(drug: string, disease: string): string {
  return `${drug.trim().toLowerCase()}|${disease.trim().toLowerCase()}`;
}

/** The raw model score for a candidate, or null. */
export function scoreOf(candidate: CandidateDrug): number | null {
  const first = (candidate.scores ?? [])[0];
  return first ? first.value : null;
}
