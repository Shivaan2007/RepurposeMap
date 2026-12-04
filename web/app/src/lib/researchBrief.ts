import type { components } from "@repurposemap/api-client";

type RankingResponse = components["schemas"]["RankingResponse"];
type EvidenceLookupResponse = components["schemas"]["EvidenceLookupResponse"];

export interface BriefPin {
  drugName: string;
  rank: number | null;
  score: number | null;
  /** The evidence lookup for this drug and the disease, if the person has run one in this session. */
  evidence: EvidenceLookupResponse | undefined;
}

export interface BriefNote {
  drugName: string;
  status: string;
  notes: string;
}

export interface BriefInput {
  disease: string;
  ranking: RankingResponse | null;
  pins: BriefPin[];
  notes: BriefNote[];
  dataSource: string | null;
  generatedAt: string;
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function evidenceLine(evidence: EvidenceLookupResponse | undefined): string {
  if (!evidence) return "Evidence not looked up in this session.";
  const failed = evidence.source_status.filter((status) => !status.succeeded).map((status) => status.source);
  const bundle = evidence.bundle;
  const boxed = (bundle.safety ?? []).filter((record) => record.boxed_warning_present).length;
  const counts = `${(bundle.pubmed ?? []).length} papers, ${(bundle.clinical_trials ?? []).length} trials, ${(bundle.safety ?? []).length} label entries (${boxed} with a boxed warning); up to 5 returned per source`;
  return failed.length > 0 ? `${counts}. Did not answer: ${failed.join(", ")}, so those counts are incomplete.` : counts;
}

/** A Markdown research brief for one disease: the ranking with its provenance, the candidates the person compared with
 * what evidence they looked up, their own notes, and the limits. Everything in it is already on screen or in this
 * browser; nothing is computed or invented here. */
export function buildResearchBrief(input: BriefInput): string {
  const lines: string[] = [];
  lines.push(`# Research brief: ${input.disease}`);
  lines.push("");
  lines.push(`Generated ${input.generatedAt} by RepurposeMap.`);
  lines.push("");
  lines.push("> Research hypotheses for expert review. This is not medical advice or a treatment recommendation. A drug appearing here does not mean it works or is safe for this disease.");

  lines.push("");
  lines.push("## 1. Model ranking");
  const ranking = input.ranking;
  if (!ranking || ranking.model_status === "not_available" || (ranking.candidates ?? []).length === 0) {
    lines.push("No drug ranking is available for this disease in the current deployment. Nothing was estimated in its place.");
  } else {
    lines.push(
      `Method: ${ranking.ranking_method ?? "unknown"}. Candidate universe: ${ranking.candidate_universe ?? "unspecified"}. Mode: ${ranking.serving_mode ?? "unknown"} (precomputed offline, not live inference). Generated ${ranking.generated_at ?? "unknown"}.`,
    );
    lines.push("");
    lines.push("| Rank | Drug | Raw model score |");
    lines.push("|---:|---|---:|");
    (ranking.candidates ?? []).forEach((candidate, index) => {
      const score = (candidate.scores ?? [])[0]?.value;
      lines.push(`| ${index + 1} | ${candidate.drug_name} | ${score === undefined ? "n/a" : score.toFixed(3)} |`);
    });
    lines.push("");
    lines.push("Scores are the model's raw numbers, not probabilities, and only compare within this list. No explanation paths were exported for these rankings.");
  }

  lines.push("");
  lines.push("## 2. Candidates compared");
  if (input.pins.length === 0) {
    lines.push("No candidates were pinned for comparison.");
  } else {
    for (const pin of input.pins) {
      const where = pin.rank === null ? "added by name, not from the ranking" : `rank ${pin.rank}${pin.score === null ? "" : `, score ${pin.score.toFixed(3)}`}`;
      lines.push(`- **${pin.drugName}** (${where}): ${evidenceLine(pin.evidence)}`);
    }
  }

  lines.push("");
  lines.push("## 3. Researcher notes");
  if (input.notes.length === 0) {
    lines.push("No notebook entries for this disease.");
  } else {
    for (const note of input.notes) {
      lines.push(`- **${note.drugName}**, stage: ${note.status}${note.notes.trim() ? `. ${oneLine(note.notes)}` : ""}`);
    }
  }

  lines.push("");
  lines.push("## 4. Provenance and limits");
  lines.push(`- Knowledge graph: ${input.dataSource ?? "PrimeKG"}.`);
  lines.push("- Gene associations: Open Targets. Papers: PubMed. Trials: ClinicalTrials.gov. Labels: openFDA and DailyMed.");
  lines.push("- On 100 held-out diseases the model placed the known drug in its top 10 for about 6 in 100 cases (Hits@10 0.062); this is a low absolute number. See the project's results page for the full evaluation and what it does not show.");
  lines.push("- Notes in section 3 live only in the browser that wrote them.");
  return lines.join("\n");
}
