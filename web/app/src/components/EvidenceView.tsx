import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { track } from "../lib/analytics.js";
import { shortDate } from "../lib/format.js";
import { Chip, Notice, Skeleton, Tabs, ViewHeader } from "./ui.js";
import type { ChipTone } from "./ui.js";

type EvidenceLookupResponse = components["schemas"]["EvidenceLookupResponse"];
type PubMedEvidence = components["schemas"]["PubMedEvidence"];
type ClinicalTrialEvidence = components["schemas"]["ClinicalTrialEvidence"];
type SafetyEvidence = components["schemas"]["SafetyEvidence"];

export interface EvidenceRequest {
  drug: string;
  disease: string;
  nonce: number;
}

const SOURCE_LABEL: Record<string, string> = {
  pubmed: "PubMed",
  clinical_trials: "ClinicalTrials.gov",
  openfda: "openFDA",
  dailymed: "DailyMed",
};

type TabId = "literature" | "trials" | "labels";

export function evidenceKey(drug: string, disease: string): string {
  return `${drug.trim().toLowerCase()}|${disease.trim().toLowerCase()}`;
}

export function EvidenceView({ request, workspaceDisease }: { request: EvidenceRequest | null; workspaceDisease: string }) {
  const [drug, setDrug] = useState(request?.drug ?? "");
  const [disease, setDisease] = useState(request?.disease ?? workspaceDisease);
  const [tab, setTab] = useState<TabId>("literature");
  const { state, key, run } = useLookup<EvidenceLookupResponse>("evidence");

  function lookup(drugName: string, diseaseName: string) {
    const d = drugName.trim();
    const x = diseaseName.trim();
    if (d.length === 0 || x.length === 0) return;
    void run(
      evidenceKey(d, x),
      () => apiClient.lookupEvidence({ drug_name: d, disease_name: x, max_results: 5 }),
      () => "Could not reach the evidence API.",
      (result) => result.source_status.every((status) => status.succeeded),
    );
  }

  useEffect(() => {
    if (!request) return;
    setDrug(request.drug);
    setDisease(request.disease);
    setTab("literature");
    if (key !== evidenceKey(request.drug, request.disease)) lookup(request.drug, request.disease);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request?.nonce]);

  useEffect(() => {
    if (!request && disease.length === 0 && workspaceDisease) setDisease(workspaceDisease);
  }, [workspaceDisease, request, disease]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setTab("literature");
    lookup(drug, disease);
  }


  return (
    <div className="view">
      <ViewHeader
        title="Evidence"
        lede="Live PubMed, ClinicalTrials.gov, openFDA and DailyMed records for a drug and disease pair. A record being there is not proof that the drug works or is safe. Read each source."
      />
      <form className="inline-form two-fields" onSubmit={submit}>
        <div className="field">
          <label htmlFor="evidence-drug-input">Drug</label>
          <input id="evidence-drug-input" type="text" value={drug} onChange={(event) => setDrug(event.target.value)} placeholder="e.g. sildenafil" autoComplete="off" />
        </div>
        <div className="field">
          <label htmlFor="evidence-disease-input">Disease or condition</label>
          <input id="evidence-disease-input" type="text" value={disease} onChange={(event) => setDisease(event.target.value)} placeholder="e.g. pulmonary arterial hypertension" autoComplete="off" />
        </div>
        <button type="submit" className="btn btn-primary" disabled={state.phase === "loading" || drug.trim().length === 0 || disease.trim().length === 0}>
          Look up
        </button>
      </form>

      <div aria-live="polite">
        {state.phase === "idle" && <Notice>Open a candidate and choose "Look up evidence", or type a drug and disease above.</Notice>}
        {state.phase === "loading" && <Skeleton rows={7} label="Querying PubMed, ClinicalTrials.gov, openFDA and DailyMed" />}
        {state.phase === "error" && <Notice tone="bad">{state.message}</Notice>}
        {state.phase === "done" && <Result result={state.result} drug={state.result.query.drug_name} disease={state.result.query.disease_name} tab={tab} onTab={setTab} />}
      </div>
    </div>
  );
}

function Result({ result, drug, disease, tab, onTab }: { result: EvidenceLookupResponse; drug: string; disease: string; tab: TabId; onTab: (tab: TabId) => void }) {
  const pubmed = byDrugInTitle(result.bundle.pubmed ?? [], drug);
  const trials = result.bundle.clinical_trials ?? [];
  const safety = result.bundle.safety ?? [];

  return (
    <>
      <p className="pair-title">
        <strong>{drug}</strong> <span className="muted">for</span> <strong>{disease}</strong>
      </p>
      <div className="source-row">
        {result.source_status.map((status) => (
          <Chip key={status.source} tone={status.succeeded ? "ok" : "warn"} title={status.error ?? undefined}>
            {SOURCE_LABEL[status.source] ?? status.source}: {status.succeeded ? "answered" : "failed"}
          </Chip>
        ))}
        <button
          type="button"
          className="btn btn-small"
          onClick={() => {
            const slug = `${drug}-${disease}`.toLowerCase().replace(/[^a-z0-9]+/g, "-");
            track("brief_downloaded");
            downloadMarkdown(`evidence-brief-${slug}.md`, buildEvidenceBriefMarkdown(result, drug, disease));
          }}
        >
          Download brief (Markdown)
        </button>
      </div>
      <p className="axis-note">Up to five records per source are shown. Papers whose title names the drug are listed first; that is a keyword match, not a relevance judgement.</p>

      <Tabs
        label="Evidence type"
        active={tab}
        onChange={onTab}
        tabs={[
          { id: "literature", label: "Literature", count: pubmed.length },
          { id: "trials", label: "Trials", count: trials.length },
          { id: "labels", label: "Label warnings", count: safety.length },
        ]}
      />
      <div role="tabpanel" className="tabpanel">
        {tab === "literature" &&
          (pubmed.length === 0 ? <Notice>No matching papers.</Notice> : <ul className="records">{pubmed.map((record) => <PubMedItem key={record.pmid} record={record} drug={drug} />)}</ul>)}
        {tab === "trials" &&
          (trials.length === 0 ? <Notice>No matching trials.</Notice> : <ul className="records">{trials.map((record) => <TrialItem key={record.nct_id} record={record} />)}</ul>)}
        {tab === "labels" &&
          (safety.length === 0 ? <Notice>No matching labels.</Notice> : <ul className="records">{safety.map((record) => <SafetyItem key={`${record.source}-${record.source_id}`} record={record} />)}</ul>)}
      </div>
      <p className="disclaimer">{result.disclaimer}</p>
    </>
  );
}

/** True when the title itself names the drug. This only reorders the list; it says nothing about whether the paper supports the drug. */
function titleNamesDrug(title: string, drug: string): boolean {
  const name = drug.trim().toLowerCase();
  return name.length > 0 && title.toLowerCase().includes(name);
}

function byDrugInTitle<T extends { title: string }>(records: T[], drug: string): T[] {
  return [...records.filter((r) => titleNamesDrug(r.title, drug)), ...records.filter((r) => !titleNamesDrug(r.title, drug))];
}

const BRIEF_NOTE_LIMIT = 300;
const UI_TITLE_LIMIT = 240;

function clip(text: string, limit: number): string {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length <= limit ? clean : `${clean.slice(0, limit).trimEnd()}... (shortened, see the label)`;
}

function strengthTone(strength: string): ChipTone {
  return strength === "systematic_review" || strength === "controlled_trial" ? "ok" : "plain";
}

function PubMedItem({ record, drug }: { record: PubMedEvidence; drug: string }) {
  return (
    <li className="record">
      <span className="record-date mono">{shortDate(record.publication_date) || "n/d"}</span>
      <div className="record-main">
        <p className="record-title">
          {record.url ? (
            <a href={record.url} target="_blank" rel="noreferrer">
              {record.title}
            </a>
          ) : (
            record.title
          )}
        </p>
        <p className="record-meta">
          {record.journal ?? "Journal not reported"}
          {record.strength !== "unknown" ? <Chip tone={strengthTone(record.strength)}>{record.strength.replace("_", " ")}</Chip> : null}
          {titleNamesDrug(record.title, drug) ? <Chip tone="signal">title names the drug</Chip> : null}
        </p>
      </div>
    </li>
  );
}

function statusTone(status: string | null | undefined): ChipTone {
  if (!status) return "plain";
  if (status === "COMPLETED") return "ok";
  if (status === "RECRUITING" || status === "ACTIVE_NOT_RECRUITING" || status === "ENROLLING_BY_INVITATION") return "signal";
  if (status === "TERMINATED" || status === "WITHDRAWN" || status === "SUSPENDED") return "warn";
  return "plain";
}

function TrialItem({ record }: { record: ClinicalTrialEvidence }) {
  return (
    <li className="record">
      <span className="record-date mono">{record.nct_id}</span>
      <div className="record-main">
        <p className="record-title">
          {record.url ? (
            <a href={record.url} target="_blank" rel="noreferrer">
              {record.title}
            </a>
          ) : (
            record.title
          )}
        </p>
        <p className="record-meta">
          {record.status ? <Chip tone={statusTone(record.status)}>{record.status.replace(/_/g, " ").toLowerCase()}</Chip> : null}
          {record.phase ? <Chip>{record.phase.replace("PHASE", "Phase ").replace(/_/g, " ")}</Chip> : null}
          {record.sponsor ? <span>{record.sponsor}</span> : null}
          {record.enrollment != null ? <span>{record.enrollment} enrolled</span> : null}
        </p>
      </div>
    </li>
  );
}

function SafetyItem({ record }: { record: SafetyEvidence }) {
  return (
    <li className="record">
      <span className="record-date">{SOURCE_LABEL[record.source] ?? record.source}</span>
      <div className="record-main">
        <p className="record-title">
          {record.url ? (
            <a href={record.url} target="_blank" rel="noreferrer">
              {clip(record.description, UI_TITLE_LIMIT)}
            </a>
          ) : (
            clip(record.description, UI_TITLE_LIMIT)
          )}
        </p>
        <p className="record-meta">{record.boxed_warning_present ? <Chip tone="bad">boxed warning</Chip> : null}</p>
        {record.contraindication_text ? (
          <details className="record-note">
            <summary>Contraindications</summary>
            <p>{record.contraindication_text}</p>
          </details>
        ) : null}
      </div>
    </li>
  );
}

export function buildEvidenceBriefMarkdown(result: EvidenceLookupResponse, drugName: string, diseaseName: string): string {
  const pubmed = byDrugInTitle(result.bundle.pubmed ?? [], drugName);
  const clinicalTrials = result.bundle.clinical_trials ?? [];
  const safety = result.bundle.safety ?? [];
  const lines: string[] = [];

  lines.push(`# Evidence brief: ${drugName} for ${diseaseName}`);
  lines.push("");
  lines.push(`Generated ${new Date().toISOString()} by RepurposeMap. ${result.disclaimer}`);
  lines.push("");
  lines.push("## Source status");
  for (const status of result.source_status) {
    const label = SOURCE_LABEL[status.source] ?? status.source;
    lines.push(`- ${label}: ${status.succeeded ? "ok" : `failed (${status.error ?? "unknown error"})`}`);
  }

  lines.push("");
  lines.push(`## Literature (PubMed) -- ${pubmed.length}`);
  if (pubmed.length === 0) {
    lines.push("No matching papers.");
  } else {
    for (const record of pubmed) {
      const parts = [record.journal, record.publication_date, record.strength !== "unknown" ? record.strength : null].filter(Boolean);
      const suffix = parts.length > 0 ? ` (${parts.join(", ")})` : "";
      const titleMarkdown = record.url ? `[${record.title}](${record.url})` : record.title;
      const named = titleNamesDrug(record.title, drugName) ? " -- title names the drug" : "";
      lines.push(`- ${titleMarkdown}${suffix}${named}`);
    }
  }

  lines.push("");
  lines.push(`## Clinical trials -- ${clinicalTrials.length}`);
  if (clinicalTrials.length === 0) {
    lines.push("No matching trials.");
  } else {
    for (const record of clinicalTrials) {
      const parts = [record.nct_id, record.status, record.phase, record.strength !== "unknown" ? record.strength : null].filter(Boolean);
      const suffix = parts.length > 0 ? ` (${parts.join(", ")})` : "";
      const titleMarkdown = record.url ? `[${record.title}](${record.url})` : record.title;
      lines.push(`- ${titleMarkdown}${suffix}`);
    }
  }

  lines.push("");
  lines.push(`## Safety (openFDA / DailyMed) -- ${safety.length}`);
  if (safety.length === 0) {
    lines.push("No matching labels.");
  } else {
    for (const record of safety) {
      const label = SOURCE_LABEL[record.source] ?? record.source;
      const warning = record.boxed_warning_present ? " **boxed warning**" : "";
      lines.push(`- ${label}: ${clip(record.description, BRIEF_NOTE_LIMIT)}${warning}`);
      if (record.contraindication_text) {
        lines.push(`  - Contraindications: ${clip(record.contraindication_text, BRIEF_NOTE_LIMIT)}`);
      }
    }
  }

  lines.push("");
  lines.push("_Research hypothesis only, not a treatment recommendation. A record's presence is not proof of efficacy or safety -- see each item's own source._");
  return lines.join("\n");
}

function downloadMarkdown(filename: string, markdown: string): void {
  const blob = new Blob([markdown], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}
