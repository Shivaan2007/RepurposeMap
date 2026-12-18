import { chainFromPath } from "./pathModel.js";
import { freshness, snapshotDate } from "./evidenceModel.js";
import type { CandidateDrug, EvidenceMeta, RankingResponse } from "./types.js";
import { scoreOf } from "./types.js";
import { associatedTargets, stageSummary } from "./candidateContext.js";
import type { CandidateContextLike } from "./candidateContext.js";

export type Block =
  | { kind: "paragraph"; text: string }
  | { kind: "list"; items: string[] }
  | { kind: "table"; header: string[]; rows: string[][] }
  | { kind: "note"; text: string };

export interface BriefSection {
  title: string;
  blocks: Block[];
}

export interface BriefDoc {
  title: string;
  generatedAt: string;
  sections: BriefSection[];
}

export interface BriefPin {
  drugName: string;
  rank: number | null;
  score: number | null;
  evidence: EvidenceMeta | undefined;
}

export interface BriefNote {
  drugName: string;
  status: string;
  rationale?: string;
  notes: string;
  limitations?: string;
  followUp?: string;
}

export interface BriefInput {
  disease: string;
  ranking: RankingResponse | null;
  selected: { candidate: CandidateDrug; rank: number } | null;
  pins: BriefPin[];
  notes: BriefNote[];
  /** Open Targets disease context for the ranked drugs, when it was loaded. */
  openTargets?: { diseaseId: string; diseaseName: string; retrievedAt: string; candidates: CandidateContextLike[] } | null;
  dataSource: string | null;
  dataRetrieved: string | null;
  generatedAt: string;
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function pathLine(candidate: CandidateDrug, index: number): string {
  const path = (candidate.explanation_paths ?? [])[index];
  if (!path) return "";
  const { nodes, edges } = chainFromPath(path);
  return nodes.map((node, i) => `${node.name}${i < edges.length ? ` --${edges[i]?.relation}-->` : ""}`).join(" ");
}

function evidenceLine(meta: EvidenceMeta | undefined): string {
  if (!meta) return "Evidence not looked up in this session.";
  const counts = `${meta.pubmed} papers (keyword matches), ${meta.trials} registered trials, ${meta.labels} label records (${meta.boxed} with a boxed warning); up to 5 returned per source`;
  const when = freshness(meta.retrievedAt);
  const failed = meta.failed.length > 0 ? ` Did not answer: ${meta.failed.join(", ")}, so those counts are incomplete.` : "";
  return `${counts}.${failed}${when ? ` ${when}.` : ""}`;
}

/** The research brief as structured sections. Everything in it is already on screen or in this browser; nothing is computed or invented here. */
export function buildBriefDoc(input: BriefInput): BriefDoc {
  const ranking = input.ranking;
  const ready = ranking !== null && ranking.model_status !== "not_available" && (ranking.candidates ?? []).length > 0;
  const sections: BriefSection[] = [];

  sections.push({
    title: "Disease",
    blocks: [{ kind: "paragraph", text: input.disease || "No disease selected." }],
  });

  const candidate = input.selected;
  sections.push({
    title: "Candidate",
    blocks: candidate
      ? [{ kind: "paragraph", text: `${candidate.candidate.drug_name} (${candidate.candidate.drug_id}), rank ${candidate.rank}${scoreOf(candidate.candidate) === null ? "" : `, raw model score ${scoreOf(candidate.candidate)?.toFixed(3)}`}.` }]
      : [{ kind: "paragraph", text: "No single candidate was selected. The ranking below lists the top candidates." }],
  });

  const ranking_blocks: Block[] = [];
  if (!ready || !ranking) {
    ranking_blocks.push({ kind: "paragraph", text: "No drug ranking is available for this disease in the current deployment. Nothing was estimated in its place." });
  } else {
    ranking_blocks.push({
      kind: "paragraph",
      text: `Method: ${ranking.ranking_method ?? "not recorded"}. Serving: precomputed ranking, not live inference. Candidate universe: ${ranking.candidate_universe ?? "not recorded"}${universeSuffix(ranking)}. Snapshot: ${snapshotDate(ranking.generated_at) ?? "not recorded"}.`,
    });
    const ot = input.openTargets ?? null;
    ranking_blocks.push({
      kind: "table",
      header: ["Rank", "Drug", "Raw model score", "Graph paths", ...(ot ? ["Open Targets context"] : [])],
      rows: (ranking.candidates ?? []).map((item, index) => [
        String(index + 1),
        item.drug_name,
        scoreOf(item) === null ? "n/a" : (scoreOf(item) as number).toFixed(3),
        String((item.explanation_paths ?? []).length),
        ...(ot ? [openTargetsCell(ot.candidates, item.drug_name)] : []),
      ]),
    });
    ranking_blocks.push({ kind: "note", text: "Scores are the model's raw numbers, not probabilities, and compare only within this list." });
    if (ot) {
      ranking_blocks.push({
        kind: "note",
        text: `Open Targets context: Open Targets Platform, disease ${ot.diseaseName} (${ot.diseaseId}), retrieved ${ot.retrievedAt}. Stage is Open Targets' highest clinical stage for that drug and this disease; targets are the drug's mechanism-of-action targets with Open Targets' 0 to 1 association score for this disease. Drugs are matched by exact name.`,
      });
    }
  }
  sections.push({ title: "Model ranking", blocks: ranking_blocks });

  const rationale: Block[] = [];
  const paths = candidate?.candidate.explanation_paths ?? [];
  if (candidate && paths.length > 0) {
    rationale.push({ kind: "paragraph", text: `${paths.length} graph routes connect ${candidate.candidate.drug_name} to ${input.disease} (direct drug-disease edges and side-effect relations excluded). Shown in the direction recorded:` });
    rationale.push({ kind: "list", items: paths.slice(0, 5).map((_, index) => pathLine(candidate.candidate, index)) });
    rationale.push({ kind: "note", text: "Graph connectivity is not evidence of efficacy. A route shows that entities and relations exist in PrimeKG, not that the drug treats the disease." });
  } else if (candidate) {
    rationale.push({ kind: "paragraph", text: `No explanation path is recorded for ${candidate.candidate.drug_name}; the graph search found no qualifying route within three hops.` });
  } else {
    rationale.push({ kind: "paragraph", text: "Select a candidate to include its explanation paths." });
  }
  sections.push({ title: "Biological rationale", blocks: rationale });

  const evidenceBlocks: Block[] = [];
  if (input.pins.length === 0) {
    evidenceBlocks.push({ kind: "paragraph", text: "No candidates were added to the comparison." });
  } else {
    evidenceBlocks.push({ kind: "list", items: input.pins.map((pin) => `${pin.drugName} (${pin.rank === null ? "added by name, not from the ranking" : `rank ${pin.rank}${pin.score === null ? "" : `, score ${pin.score.toFixed(3)}`}`}): ${evidenceLine(pin.evidence)}`) });
  }
  sections.push({ title: "Evidence", blocks: evidenceBlocks });

  const boxed = input.pins.reduce((total, pin) => total + (pin.evidence?.boxed ?? 0), 0);
  const looked = input.pins.filter((pin) => pin.evidence).length;
  sections.push({
    title: "Safety context",
    blocks: [
      {
        kind: "paragraph",
        text: looked === 0 ? "No label evidence was looked up in this session." : `${boxed} label record${boxed === 1 ? "" : "s"} with a boxed warning across ${looked} looked-up candidate${looked === 1 ? "" : "s"}. Label text describes warnings in general, not whether a drug suits this disease.`,
      },
    ],
  });

  sections.push({
    title: "Researcher notes",
    blocks:
      input.notes.length === 0
        ? [{ kind: "paragraph", text: "No notebook entries for this disease." }]
        : [
            {
              kind: "list",
              items: input.notes.map((note) => {
                const parts = [note.rationale && `Rationale: ${oneLine(note.rationale)}`, note.notes.trim() && `Notes: ${oneLine(note.notes)}`, note.limitations && `Limitations: ${oneLine(note.limitations)}`, note.followUp && `Follow-up: ${oneLine(note.followUp)}`].filter(Boolean);
                return `${note.drugName}, stage ${note.status}${parts.length > 0 ? `. ${parts.join(" ")}` : ""}`;
              }),
            },
          ],
  });

  sections.push({
    title: "Limitations",
    blocks: [
      {
        kind: "list",
        items: [
          "Rankings are research hypotheses for expert review, not treatment recommendations.",
          "On 100 held-out diseases the model placed a known drug in its top 10 for about 6 in 100 cases (Hits@10 0.062), a low absolute number. See the results page for the full evaluation.",
          "Literature matches are keyword results, registered trials are not proof of efficacy, and label text is regulatory context, not a safety score.",
          "Notebook notes live only in the browser that wrote them.",
        ],
      },
    ],
  });

  sections.push({
    title: "Provenance",
    blocks: [
      {
        kind: "list",
        items: [
          `Knowledge graph: ${input.dataSource ?? "PrimeKG"}${input.dataRetrieved ? `, retrieved ${input.dataRetrieved}` : ""}.`,
          ready && ranking ? `Ranking artifact: ${ranking.artifact?.source_experiment_file ?? "experiment file not recorded"}; source commit ${ranking.artifact?.source_commit ?? "not recorded"}.` : "Ranking artifact: none for this disease.",
          "Gene associations, drug targets and clinical stages: Open Targets. Papers: PubMed. Trials: ClinicalTrials.gov. Labels: openFDA and DailyMed.",
        ],
      },
    ],
  });

  sections.push({
    title: "Research-only disclaimer",
    blocks: [{ kind: "note", text: "Research hypotheses for expert review. This is not medical advice or a treatment recommendation. A drug appearing here does not mean it works or is safe for this disease." }],
  });

  return { title: `Research brief: ${input.disease || "no disease selected"}`, generatedAt: input.generatedAt, sections };
}

function openTargetsCell(candidates: CandidateContextLike[], drugName: string): string {
  const wanted = drugName.trim().toLowerCase();
  const context = candidates.find((item) => item.drug_name.trim().toLowerCase() === wanted);
  if (!context) return "not looked up";
  const { associated } = associatedTargets(context.targets);
  const targets = associated.slice(0, 3).map((target) => `${target.approved_symbol} ${(target.disease_association_score as number).toFixed(2)}`);
  return [stageSummary(context), targets.length > 0 ? `targets ${targets.join(", ")}` : ""].filter(Boolean).join("; ");
}

export function briefToMarkdown(doc: BriefDoc): string {
  const lines: string[] = [`# ${doc.title}`, "", `Generated ${doc.generatedAt} by RepurposeMap.`];
  doc.sections.forEach((section, index) => {
    lines.push("", `## ${index + 1}. ${section.title}`);
    for (const block of section.blocks) {
      if (block.kind === "paragraph") lines.push("", block.text);
      else if (block.kind === "note") lines.push("", `> ${block.text}`);
      else if (block.kind === "list") lines.push("", ...block.items.map((item) => `- ${item}`));
      else {
        lines.push("", `| ${block.header.join(" | ")} |`, `|${block.header.map(() => "---").join("|")}|`);
        for (const row of block.rows) lines.push(`| ${row.join(" | ")} |`);
      }
    }
  });
  return `${lines.join("\n")}\n`;
}

export function buildResearchBrief(input: BriefInput): string {
  return briefToMarkdown(buildBriefDoc(input));
}

/** Adds the artifact's universe size only when the description does not already state it. */
export function universeSuffix(ranking: { candidate_universe?: string | null; artifact?: { candidate_universe_size?: number | null } | null }): string {
  const size = ranking.artifact?.candidate_universe_size;
  if (size == null) return "";
  const text = ranking.candidate_universe ?? "";
  if (text.includes(String(size)) || text.includes(size.toLocaleString())) return "";
  return ` (${size.toLocaleString()} drugs)`;
}
