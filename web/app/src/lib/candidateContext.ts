/** Pure helpers for the per-candidate Open Targets context. Everything here is
 * a relabelling of what Open Targets returned; nothing is scored or inferred. */

import type { FlagTone } from "../components/ui.js";

export interface ContextTargetLike {
  approved_symbol: string;
  disease_association_score?: number | null;
}

export interface CandidateContextLike {
  drug_name: string;
  chembl_id?: string | null;
  clinical_stage?: string | null;
  targets?: ContextTargetLike[] | null;
}

const STAGE_LABELS: Record<string, string> = {
  APPROVAL: "Approved",
  PREAPPROVAL: "Pre-approval",
  PHASE_4: "Phase 4",
  PHASE_3: "Phase 3",
  PHASE_2_3: "Phase 2/3",
  PHASE_2: "Phase 2",
  PHASE_1_2: "Phase 1/2",
  PHASE_1: "Phase 1",
  EARLY_PHASE_1: "Early phase 1",
  IND: "IND filed",
  PRECLINICAL: "Preclinical",
  UNKNOWN: "Phase not stated",
};

/** Open Targets' stage code as a reader would say it. Unknown codes are shown
 * as they came, tidied, rather than mapped to a guess. */
export function stageLabel(stage: string): string {
  const known = STAGE_LABELS[stage];
  if (known) return known;
  const tidy = stage.replace(/_/g, " ").toLowerCase();
  return tidy.length === 0 ? stage : tidy[0]!.toUpperCase() + tidy.slice(1);
}

/** "Approved" reads as already in use for the disease, so it is flagged for
 * attention; any trial stage is caution; anything else is neutral. */
export function stageTone(stage: string): FlagTone {
  if (stage === "APPROVAL") return "accent";
  if (stage.startsWith("PHASE") || stage === "EARLY_PHASE_1" || stage === "PREAPPROVAL") return "caution";
  return "neutral";
}

/** One line for a table cell or brief: what Open Targets records for this drug
 * and this disease. */
export function stageSummary(context: CandidateContextLike): string {
  if (!context.chembl_id) return "Not matched to an Open Targets drug";
  if (!context.clinical_stage) return "No clinical record for this disease";
  return `${stageLabel(context.clinical_stage)} for this disease`;
}

/** Targets Open Targets associates with the disease, strongest first, then the
 * rest. Mirrors the server's order but does not rely on it. */
export function associatedTargets<T extends ContextTargetLike>(targets: T[] | null | undefined): { associated: T[]; other: T[] } {
  const all = targets ?? [];
  const associated = all
    .filter((target) => typeof target.disease_association_score === "number")
    .sort((a, b) => (b.disease_association_score ?? 0) - (a.disease_association_score ?? 0));
  const other = all.filter((target) => typeof target.disease_association_score !== "number");
  return { associated, other };
}

export function openTargetsDrugUrl(chemblId: string): string {
  return `https://platform.opentargets.org/drug/${encodeURIComponent(chemblId)}`;
}

export function openTargetsDiseaseUrl(diseaseId: string): string {
  return `https://platform.opentargets.org/disease/${encodeURIComponent(diseaseId)}`;
}

/** The request key for a ranking's context: same disease and same drugs, in order. */
export function candidateContextKey(disease: string, drugNames: string[]): string {
  return `${disease.trim().toLowerCase()}|${drugNames.map((name) => name.trim().toLowerCase()).join("|")}`;
}

/** Find one drug's context, case aside. */
export function contextFor<T extends CandidateContextLike>(contexts: T[] | null | undefined, drugName: string): T | null {
  const wanted = drugName.trim().toLowerCase();
  return (contexts ?? []).find((context) => context.drug_name.trim().toLowerCase() === wanted) ?? null;
}
