import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { track } from "../lib/analytics.js";
import { downloadMarkdown, slugify } from "../lib/download.js";
import { SOURCE_LABEL, byDrugInTitle, excerpt, freshness, humanize, phaseLabel, safetyView, titleNamesDrug, trialStatusMeaning, yearOf } from "../lib/evidenceModel.js";
import { shortDate } from "../lib/format.js";
import { evidenceKey, summariseEvidence } from "../lib/types.js";
import type { EvidenceLookupResponse, EvidenceMeta } from "../lib/types.js";
import { EmptyState, Flag, Notice, PageHead, Skeleton, Tabs, describeLookupFailure } from "./ui.js";

type PubMedEvidence = components["schemas"]["PubMedEvidence"];
type ClinicalTrialEvidence = components["schemas"]["ClinicalTrialEvidence"];
type SafetyEvidence = components["schemas"]["SafetyEvidence"];

export interface EvidenceRequest {
  drug: string;
  disease: string;
  nonce: number;
}

type TabId = "literature" | "trials" | "safety" | "mechanisms";
const RECORD_LIMIT = 5;

interface EvidenceViewProps {
  request: EvidenceRequest | null;
  workspaceDisease: string;
  selectedName: string | null;
  mechanismGenes: string[];
  onResult: (meta: EvidenceMeta) => void;
  onOpenTarget: (gene: string) => void;
}

export function EvidenceView({ request, workspaceDisease, selectedName, mechanismGenes, onResult, onOpenTarget }: EvidenceViewProps) {
  const [drug, setDrug] = useState(request?.drug ?? selectedName ?? "");
  const [disease, setDisease] = useState(request?.disease ?? workspaceDisease);
  const [tab, setTab] = useState<TabId>("literature");
  const { state, key, run } = useLookup<EvidenceLookupResponse>("evidence");

  function lookup(drugName: string, diseaseName: string) {
    const d = drugName.trim();
    const x = diseaseName.trim();
    if (d.length === 0 || x.length === 0) return;
    void run(
      evidenceKey(d, x),
      async () => {
        const result = await apiClient.lookupEvidence({ drug_name: d, disease_name: x, max_results: RECORD_LIMIT });
        onResult(summariseEvidence(result));
        return result;
      },
      (error) => describeLookupFailure(error, "evidence"),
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

  useEffect(() => {
    if (!request && drug.length === 0 && selectedName) setDrug(selectedName);
  }, [selectedName, request, drug]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setTab("literature");
    lookup(drug, disease);
  }

  return (
    <div className="page">
      <PageHead
        eyebrow="Evidence"
        title="Evidence for a drug and disease"
        lede="Live records from PubMed, ClinicalTrials.gov, openFDA and DailyMed. Each kind of record means something different, and none of them on its own shows that a drug works or is safe."
      />
      <form className="lookup-form lookup-form-wide" onSubmit={submit}>
        <div className="field">
          <label htmlFor="evidence-drug-input">Drug</label>
          <input id="evidence-drug-input" type="text" value={drug} onChange={(event) => setDrug(event.target.value)} placeholder="e.g. sildenafil" autoComplete="off" />
        </div>
        <div className="field">
          <label htmlFor="evidence-disease-input">Disease or condition</label>
          <input id="evidence-disease-input" type="text" value={disease} onChange={(event) => setDisease(event.target.value)} placeholder="e.g. pulmonary arterial hypertension" autoComplete="off" />
        </div>
        <button type="submit" className="button button-primary" disabled={state.phase === "loading" || drug.trim().length === 0 || disease.trim().length === 0}>
          {state.phase === "loading" ? "Looking up" : "Look up evidence"}
        </button>
      </form>

      <div aria-live="polite">
        {state.phase === "idle" && (
          <EmptyState title="No evidence requested yet">
            <p>Select a candidate and choose Look up evidence, or enter a drug and a disease above. Four public sources are queried live; results are not stored.</p>
          </EmptyState>
        )}
        {state.phase === "loading" && <Skeleton rows={8} label="Querying PubMed, ClinicalTrials.gov, openFDA and DailyMed" />}
        {state.phase === "error" && (
          <Notice tone="danger" title="Evidence could not be retrieved">
            {state.message}
          </Notice>
        )}
        {state.phase === "done" && <Result result={state.result} tab={tab} onTab={setTab} mechanismGenes={mechanismGenes} onOpenTarget={onOpenTarget} />}
      </div>
    </div>
  );
}

function Result({ result, tab, onTab, mechanismGenes, onOpenTarget }: { result: EvidenceLookupResponse; tab: TabId; onTab: (tab: TabId) => void; mechanismGenes: string[]; onOpenTarget: (gene: string) => void }) {
  const drug = result.query.drug_name;
  const disease = result.query.disease_name;
  const pubmed = useMemo(() => byDrugInTitle(result.bundle.pubmed ?? [], drug), [result, drug]);
  const trials = result.bundle.clinical_trials ?? [];
  const safety = result.bundle.safety ?? [];
  const failed = (source: string[]) => source.filter((name) => result.source_status.some((status) => status.source === name && !status.succeeded));
  const unavailable = {
    literature: failed(["pubmed"]),
    trials: failed(["clinical_trials"]),
    safety: failed(["openfda", "dailymed"]),
  };
  const count = (n: number, sources: string[]) => (sources.length > 0 && n === 0 ? null : n);
  const freshText = freshness(result.bundle.generated_at);

  return (
    <>
      <div className="evidence-head">
        <p className="pair-title">
          <strong>{drug}</strong> <span className="muted">for</span> <strong>{disease}</strong>
        </p>
        <div className="evidence-head-actions">
          {freshText ? <span className="meta-text">{freshText}</span> : null}
          <button
            type="button"
            className="button button-small"
            onClick={() => {
              track("brief_downloaded");
              downloadMarkdown(`evidence-brief-${slugify(drug, disease)}.md`, buildEvidenceBriefMarkdown(result, drug, disease));
            }}
          >
            Download evidence brief
          </button>
        </div>
      </div>

      <ul className="source-strip" aria-label="Source status">
        {result.source_status.map((status) => (
          <li key={status.source} className={status.succeeded ? "is-ok" : "is-caution"} title={status.error ?? undefined}>
            <span className="status-dot" aria-hidden="true" />
            <span className="source-name">{SOURCE_LABEL[status.source] ?? status.source}</span>
            <span className="source-state">{status.succeeded ? "answered" : "did not answer"}</span>
          </li>
        ))}
      </ul>
      {result.source_status.some((status) => !status.succeeded) && (
        <Notice tone="caution" title="Some sources did not answer">
          Their tabs show "unavailable" instead of zero, because no answer is different from no records. Failed sources: {result.source_status.filter((status) => !status.succeeded).map((status) => `${SOURCE_LABEL[status.source] ?? status.source}${status.error ? ` (${excerpt(status.error, 90)})` : ""}`).join("; ")}.
        </Notice>
      )}

      <Tabs
        idPrefix="evidence"
        label="Evidence category"
        active={tab}
        onChange={onTab}
        tabs={[
          { id: "literature", label: "Literature", count: count(pubmed.length, unavailable.literature) },
          { id: "trials", label: "Clinical trials", count: count(trials.length, unavailable.trials) },
          { id: "safety", label: "Safety and labels", count: count(safety.length, unavailable.safety) },
          { id: "mechanisms", label: "Targets and mechanisms", count: mechanismGenes.length },
        ]}
      />

      <div role="tabpanel" id={`evidence-panel-${tab}`} aria-labelledby={`evidence-tab-${tab}`} className="tab-panel" tabIndex={0}>
        {tab === "literature" && (
          <>
            <p className="kind-note">
              <Flag>Keyword match</Flag> Papers returned by searching PubMed for the drug and disease names. A match is not biological or clinical support; read the paper. Up to {RECORD_LIMIT} are shown, papers whose title names the drug first.
            </p>
            {unavailable.literature.length > 0 ? (
              <Notice tone="caution">PubMed did not answer, so literature is unavailable. Try again shortly.</Notice>
            ) : pubmed.length === 0 ? (
              <EmptyState title="No papers matched this search">
                <p>PubMed answered, and the drug and disease terms returned nothing. Try the generic drug name or a broader disease term.</p>
              </EmptyState>
            ) : (
              <ul className="evidence-list">
                {pubmed.map((record) => (
                  <PubMedRow key={record.pmid} record={record} drug={drug} />
                ))}
              </ul>
            )}
          </>
        )}
        {tab === "trials" && (
          <>
            <p className="kind-note">
              <Flag>Trial registered</Flag> Studies registered on ClinicalTrials.gov for these terms. A registered or completed trial does not mean the drug worked.
            </p>
            {unavailable.trials.length > 0 ? (
              <Notice tone="caution">ClinicalTrials.gov did not answer, so trials are unavailable. Try again shortly.</Notice>
            ) : trials.length === 0 ? (
              <EmptyState title="No registered trials matched">
                <p>ClinicalTrials.gov answered with no studies for these terms.</p>
              </EmptyState>
            ) : (
              <ul className="evidence-list">
                {trials.map((record) => (
                  <TrialRow key={record.nct_id} record={record} />
                ))}
              </ul>
            )}
          </>
        )}
        {tab === "safety" && (
          <>
            <p className="kind-note">
              <Flag>Regulatory label</Flag> Text from the drug's official label. It describes warnings in general, not whether the drug suits {disease}. Boxed warnings are the labels' own flag, nothing is scored here.
            </p>
            {unavailable.safety.length > 0 && (
              <Notice tone="caution">{unavailable.safety.map((source) => SOURCE_LABEL[source] ?? source).join(" and ")} did not answer, so this list may be incomplete.</Notice>
            )}
            {safety.length === 0 ? (
              unavailable.safety.length === 0 && (
                <EmptyState title="No label records found">
                  <p>openFDA and DailyMed answered with no labels for this drug name.</p>
                </EmptyState>
              )
            ) : (
              <ul className="evidence-list">
                {safety.map((record) => (
                  <SafetyRow key={`${record.source}-${record.source_id}`} record={record} />
                ))}
              </ul>
            )}
          </>
        )}
        {tab === "mechanisms" && (
          <>
            <p className="kind-note">
              <Flag>Graph link</Flag> Genes on the selected candidate's explanation paths in PrimeKG. This shows connectivity in the graph, not that the drug acts on them.
            </p>
            {mechanismGenes.length === 0 ? (
              <EmptyState title="No mechanism links to show">
                <p>Select a ranked candidate that has explanation paths to see the genes its routes pass through. Evidence typed in by hand has no graph paths.</p>
              </EmptyState>
            ) : (
              <ul className="pill-row pill-row-large">
                {mechanismGenes.map((gene) => (
                  <li key={gene}>
                    <button type="button" className="entity-link" onClick={() => onOpenTarget(gene)}>
                      {gene}
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
      <p className="disclaimer">{result.disclaimer}</p>
    </>
  );
}

function ExternalLink({ href, children }: { href: string | null | undefined; children: React.ReactNode }) {
  if (!href) return <>{children}</>;
  return (
    <a href={href} target="_blank" rel="noreferrer" className="source-link">
      {children}
      <span className="visually-hidden"> (opens the source in a new tab)</span>
    </a>
  );
}

function PubMedRow({ record, drug }: { record: PubMedEvidence; drug: string }) {
  const [open, setOpen] = useState(false);
  const year = yearOf(record.publication_date);
  const summary = record.summary ?? "";
  return (
    <li className="evidence-row">
      <div className="evidence-meta">
        <span className="source-label source-pubmed">PubMed</span>
        <span className="mono">PMID {record.pmid}</span>
        {year ? <span>{year}</span> : null}
        {record.journal ? <span>{record.journal}</span> : null}
      </div>
      <h3 className="evidence-title">
        <ExternalLink href={record.url}>{record.title}</ExternalLink>
      </h3>
      {summary ? (
        <p className="evidence-excerpt">
          {open ? summary : excerpt(summary, 260)}{" "}
          {summary.length > 260 && (
            <button type="button" className="text-button" onClick={() => setOpen((value) => !value)}>
              {open ? "Show less" : "Show more"}
            </button>
          )}
        </p>
      ) : (
        <p className="evidence-excerpt muted">No abstract text was returned for this record.</p>
      )}
      <p className="evidence-flags">
        {titleNamesDrug(record.title, drug) ? <Flag>Title names the drug</Flag> : <Flag>Keyword match</Flag>}
        {record.strength !== "unknown" ? <Flag title="Publication type reported by PubMed, not a judgement of the result">{humanize(record.strength)} (publication type)</Flag> : null}
      </p>
    </li>
  );
}

function TrialRow({ record }: { record: ClinicalTrialEvidence }) {
  const meaning = trialStatusMeaning(record.status);
  const phase = phaseLabel(record.phase);
  const conditions = (record.condition_names ?? []).join(", ");
  const interventions = (record.intervention_names ?? []).join(", ");
  const tone = meaning === "ok" ? "ok" : meaning === "caution" ? "caution" : meaning === "active" ? "accent" : "neutral";
  return (
    <li className="evidence-row">
      <div className="evidence-meta">
        <span className="source-label source-trials">ClinicalTrials.gov</span>
        <span className="mono">{record.nct_id}</span>
        {record.status ? <Flag tone={tone}>{humanize(record.status)}</Flag> : null}
        {phase ? <span>{phase}</span> : null}
      </div>
      <h3 className="evidence-title">
        <ExternalLink href={record.url}>{record.title}</ExternalLink>
      </h3>
      <dl className="evidence-facts">
        {interventions ? (
          <div>
            <dt>Intervention</dt>
            <dd>{excerpt(interventions, 120)}</dd>
          </div>
        ) : null}
        {conditions ? (
          <div>
            <dt>Condition</dt>
            <dd>{excerpt(conditions, 120)}</dd>
          </div>
        ) : null}
        {record.enrollment != null ? (
          <div>
            <dt>Enrollment</dt>
            <dd>{record.enrollment.toLocaleString()}</dd>
          </div>
        ) : null}
        {record.start_date ? (
          <div>
            <dt>Started</dt>
            <dd>{shortDate(record.start_date)}</dd>
          </div>
        ) : null}
        {record.completion_date ? (
          <div>
            <dt>Completion</dt>
            <dd>{shortDate(record.completion_date)}</dd>
          </div>
        ) : null}
        {record.sponsor ? (
          <div>
            <dt>Sponsor</dt>
            <dd>{record.sponsor}</dd>
          </div>
        ) : null}
      </dl>
      <p className="evidence-flags">
        <Flag>Trial registered</Flag>
      </p>
    </li>
  );
}

function SafetyRow({ record }: { record: SafetyEvidence }) {
  const view = safetyView(record);
  const full = [
    record.warning_text ? { label: "Warnings", text: record.warning_text } : null,
    record.contraindication_text ? { label: "Contraindications", text: record.contraindication_text } : null,
    record.adverse_event_context ? { label: "Adverse reactions", text: record.adverse_event_context } : null,
  ].filter((item): item is { label: string; text: string } => item !== null);
  const boxed = record.boxed_warning_present;
  return (
    <li className={`evidence-row${boxed ? " is-boxed" : ""}`}>
      <div className="evidence-meta">
        <span className={`source-label source-${record.source}`}>{SOURCE_LABEL[record.source] ?? record.source}</span>
        {record.drug_name ? <span>{record.drug_name}</span> : null}
        {view.publishedDate ? <span>Published {view.publishedDate}</span> : null}
        {record.retrieved_at ? <span>{freshness(record.retrieved_at)}</span> : null}
      </div>
      <h3 className="evidence-title">
        <span className="evidence-category">{view.category}</span>
        {view.kind === "regulatory" ? <>: {view.headline}</> : view.kind === "listing" ? <>: {view.headline}</> : null}
      </h3>
      <p className="evidence-flags">
        {boxed ? <Flag tone="danger">Boxed warning</Flag> : null}
        {view.kind === "regulatory" ? <Flag>Regulatory label</Flag> : null}
        {view.kind === "listing" ? <Flag title="DailyMed returns the label's title only here; warning text was not fetched">Label on file, warnings not parsed</Flag> : null}
        {view.kind === "empty" ? <Flag>No warning text in this label</Flag> : null}
      </p>
      {view.kind === "regulatory" && view.excerpt ? <p className="evidence-excerpt">{view.excerpt}</p> : null}
      {(full.length > 0 || view.kind === "regulatory") && (
        <details className="evidence-details">
          <summary>Full returned text</summary>
          {view.kind === "regulatory" && <p className="detail-block">{record.description.replace(/^[a-z_]+:\s*/, "")}</p>}
          {full.map((item) => (
            <div key={item.label} className="detail-block">
              <h4>{item.label}</h4>
              <p>{item.text}</p>
            </div>
          ))}
        </details>
      )}
      {record.url ? (
        <p className="evidence-link">
          <ExternalLink href={record.url}>View the label on DailyMed</ExternalLink>
        </p>
      ) : null}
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
  lines.push(`Generated ${new Date().toISOString()} by RepurposeMap. Evidence retrieved ${result.bundle.generated_at ?? "at an unrecorded time"}. ${result.disclaimer}`);
  lines.push("");
  lines.push("## Source status");
  for (const status of result.source_status) {
    lines.push(`- ${SOURCE_LABEL[status.source] ?? status.source}: ${status.succeeded ? "answered" : `did not answer (${status.error ?? "unknown error"})`}`);
  }

  lines.push("");
  lines.push(`## Literature (PubMed keyword matches) -- ${pubmed.length}`);
  if (pubmed.length === 0) lines.push("No matching papers.");
  for (const record of pubmed) {
    const parts = [record.journal, record.publication_date, record.strength !== "unknown" ? `publication type: ${record.strength}` : null].filter(Boolean);
    lines.push(`- ${record.url ? `[${record.title}](${record.url})` : record.title}${parts.length > 0 ? ` (${parts.join(", ")})` : ""}${titleNamesDrug(record.title, drugName) ? " -- title names the drug" : ""}`);
  }

  lines.push("");
  lines.push(`## Clinical trials (registered, not proof of efficacy) -- ${clinicalTrials.length}`);
  if (clinicalTrials.length === 0) lines.push("No matching trials.");
  for (const record of clinicalTrials) {
    const parts = [record.nct_id, record.status, record.phase].filter(Boolean);
    lines.push(`- ${record.url ? `[${record.title}](${record.url})` : record.title}${parts.length > 0 ? ` (${parts.join(", ")})` : ""}`);
  }

  lines.push("");
  lines.push(`## Safety (label text from openFDA and DailyMed) -- ${safety.length}`);
  if (safety.length === 0) lines.push("No matching labels.");
  for (const record of safety) {
    const view = safetyView(record);
    lines.push(`- ${SOURCE_LABEL[record.source] ?? record.source}: ${view.category}${view.headline ? ` -- ${view.headline}` : ""}${record.boxed_warning_present ? " **boxed warning**" : ""}`);
  }

  lines.push("");
  lines.push("_Research hypothesis only, not a treatment recommendation. A record's presence is not proof of efficacy or safety. See each item's own source._");
  return lines.join("\n");
}
