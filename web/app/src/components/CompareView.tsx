import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";

import { apiClient } from "../api.js";
import { peekLookup, storeLookup } from "../hooks/useLookup.js";
import { freshness } from "../lib/evidenceModel.js";
import { fixed } from "../lib/format.js";
import { associatedTargets, stageLabel, stageTone } from "../lib/candidateContext.js";
import type { CandidateContextLike } from "../lib/candidateContext.js";
import { intermediates } from "../lib/pathModel.js";
import { evidenceKey, summariseEvidence } from "../lib/types.js";
import type { CandidateDrug, EvidenceLookupResponse, EvidenceMeta, Pin } from "../lib/types.js";
import type { HypothesisEntry } from "../hooks/useNotebook.js";
import { STATUS_LABEL } from "../hooks/useNotebook.js";
import { EmptyState, Flag, PageHead, ScoreBar } from "./ui.js";

const MIN_PINS = 2;
const RECORD_CAP = 5;

type Column = { phase: "pending" } | { phase: "loading" } | { phase: "error" } | { phase: "done"; meta: EvidenceMeta };

interface CompareViewProps {
  disease: string;
  pins: Pin[];
  maxPins: number;
  candidateFor: (drugId: string) => CandidateDrug | null;
  /** Open Targets context for one drug in the ranked disease, when it was fetched. */
  contextOf: (drugName: string) => CandidateContextLike | null;
  universeSize: number | null;
  notebookFor: (drugName: string) => HypothesisEntry | null;
  onUnpin: (drugId: string) => void;
  onAddByName: (drugName: string) => void;
  onEvidence: (drugName: string) => void;
  onResult: (meta: EvidenceMeta) => void;
  onOpenTarget: (gene: string) => void;
}

export function CompareView({ disease, pins, maxPins, candidateFor, contextOf, universeSize, notebookFor, onUnpin, onAddByName, onEvidence, onResult, onOpenTarget }: CompareViewProps) {
  const [columns, setColumns] = useState<Record<string, Column>>({});
  const [draft, setDraft] = useState("");
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (!disease) return;
    setColumns((current) => {
      const next = { ...current };
      for (const pin of pins) {
        const cached = peekLookup<EvidenceLookupResponse>("evidence", evidenceKey(pin.drugName, disease));
        if (cached && next[pin.drugId]?.phase !== "done") next[pin.drugId] = { phase: "done", meta: summariseEvidence(cached) };
      }
      return next;
    });
  }, [pins, disease]);

  async function lookupAll() {
    if (!disease || pins.length < MIN_PINS) return;
    setRunning(true);
    setColumns((current) => {
      const next = { ...current };
      for (const pin of pins) {
        const column = next[pin.drugId];
        if (!column || column.phase !== "done" || column.meta.failed.length > 0) next[pin.drugId] = { phase: "loading" };
      }
      return next;
    });
    // One drug at a time: the sources rate-limit, and four at once is how a lookup ends up half-answered.
    for (const pin of pins) {
      const key = evidenceKey(pin.drugName, disease);
      const cached = peekLookup<EvidenceLookupResponse>("evidence", key);
      try {
        const result = cached ?? (await apiClient.lookupEvidence({ drug_name: pin.drugName, disease_name: disease, max_results: RECORD_CAP }));
        if (!cached && result.source_status.every((status) => status.succeeded)) storeLookup("evidence", key, result);
        const meta = summariseEvidence(result);
        onResult(meta);
        setColumns((current) => ({ ...current, [pin.drugId]: { phase: "done", meta } }));
      } catch {
        setColumns((current) => ({ ...current, [pin.drugId]: { phase: "error" } }));
      }
    }
    setRunning(false);
  }

  function addByName(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const name = draft.trim();
    if (name.length === 0) return;
    onAddByName(name);
    setDraft("");
  }

  const maxScore = useMemo(() => Math.max(0, ...pins.map((pin) => pin.score ?? 0)), [pins]);
  const canAdd = pins.length < maxPins;
  const ready = pins.length >= MIN_PINS && disease.length > 0;

  return (
    <div className="page page-wide">
      <PageHead
        eyebrow={disease ? `Compare for ${disease}` : "Compare"}
        title="Candidate comparison"
        lede={`Two to ${maxPins} candidates side by side. The table lays out facts and never picks a best candidate.`}
        actions={
          <button type="button" className="button button-primary" onClick={() => void lookupAll()} disabled={!ready || running}>
            {running ? "Looking up evidence" : "Look up evidence for all"}
          </button>
        }
      />

      <form className="lookup-form" onSubmit={addByName}>
        <div className="field">
          <label htmlFor="compare-add-input">Add a drug by name</label>
          <input id="compare-add-input" type="text" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="e.g. sildenafil" autoComplete="off" disabled={!canAdd} />
        </div>
        <button type="submit" className="button" disabled={!canAdd || draft.trim().length === 0}>
          Add
        </button>
      </form>

      {pins.length === 0 ? (
        <EmptyState title="Nothing to compare yet">
          <p>Add candidates from the Candidates table with Compare, from the selected-candidate panel, or by typing a drug name above. Drugs added by name have no model rank.</p>
        </EmptyState>
      ) : (
        <>
          {!ready && <p className="section-note">{disease ? `Add at least ${MIN_PINS} candidates to compare.` : "Choose a disease to look up evidence."}</p>}
          <div className="table-wrap">
            <table className="data-table compare-table">
              <caption className="visually-hidden">Comparison of {pins.length} candidates</caption>
              <thead>
                <tr>
                  <th scope="col">
                    <span className="visually-hidden">Measure</span>
                  </th>
                  {pins.map((pin) => (
                    <th key={pin.drugId} scope="col" className="compare-head">
                      <span className="compare-drug">{pin.drugName}</span>
                      <span className="compare-links">
                        <button type="button" className="text-button" onClick={() => onEvidence(pin.drugName)}>
                          Evidence
                        </button>
                        <button type="button" className="text-button" onClick={() => onUnpin(pin.drugId)}>
                          Remove
                        </button>
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <Group label="Ranking" span={pins.length + 1} />
                <tr>
                  <th scope="row">Model rank</th>
                  {pins.map((pin) => (
                    <td key={pin.drugId}>{pin.rank !== null ? <span className="mono">#{pin.rank}</span> : <span className="muted">Not from this ranking</span>}</td>
                  ))}
                </tr>
                <tr>
                  <th scope="row">Raw model score</th>
                  {pins.map((pin) => (
                    <td key={pin.drugId}>
                      {pin.score !== null ? (
                        <span className="cell-bar">
                          <ScoreBar value={pin.score} max={maxScore} label={`${pin.drugName}: raw score ${fixed(pin.score)}`} />
                          <span className="mono">{fixed(pin.score)}</span>
                        </span>
                      ) : (
                        <span className="muted">None</span>
                      )}
                    </td>
                  ))}
                </tr>
                <tr>
                  <th scope="row">Candidate universe</th>
                  <td colSpan={pins.length} className="muted">
                    {universeSize !== null ? `${universeSize.toLocaleString()} drugs scored; ranks and scores compare only within this ranking.` : "Not recorded in this artifact."}
                  </td>
                </tr>

                <Group label="Biology" span={pins.length + 1} />
                <tr>
                  <th scope="row">Explanation paths</th>
                  {pins.map((pin) => {
                    const candidate = candidateFor(pin.drugId);
                    if (!candidate) return <td key={pin.drugId} className="muted">No graph data</td>;
                    const count = (candidate.explanation_paths ?? []).length;
                    return <td key={pin.drugId}>{count > 0 ? <span className="mono">{count}</span> : <span className="muted">None recorded</span>}</td>;
                  })}
                </tr>
                <tr>
                  <th scope="row">Clinical stage for this disease</th>
                  {pins.map((pin) => {
                    const context = contextOf(pin.drugName);
                    if (!context) return <td key={pin.drugId} className="muted">Not looked up</td>;
                    if (!context.chembl_id) return <td key={pin.drugId} className="muted">Not in Open Targets</td>;
                    if (!context.clinical_stage) return <td key={pin.drugId} className="muted">No clinical record</td>;
                    return (
                      <td key={pin.drugId}>
                        <Flag tone={stageTone(context.clinical_stage)}>{stageLabel(context.clinical_stage)}</Flag>
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <th scope="row">Acts on (disease association)</th>
                  {pins.map((pin) => {
                    const context = contextOf(pin.drugName);
                    if (!context) return <td key={pin.drugId} className="muted">Not looked up</td>;
                    const { associated, other } = associatedTargets(context.targets);
                    if (associated.length === 0 && other.length === 0) return <td key={pin.drugId} className="muted">No mechanism recorded</td>;
                    return (
                      <td key={pin.drugId}>
                        <ul className="plain-list">
                          {associated.slice(0, 3).map((target) => (
                            <li key={target.approved_symbol}>
                              <span className="mono">{target.approved_symbol}</span> <span className="muted">{fixed(target.disease_association_score ?? 0, 2)}</span>
                            </li>
                          ))}
                          {associated.length === 0 && (
                            <li className="muted">
                              <span className="mono">{other.slice(0, 3).map((target) => target.approved_symbol).join(", ")}</span>: no association recorded
                            </li>
                          )}
                        </ul>
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <th scope="row">Genes on its paths</th>
                  {pins.map((pin) => {
                    const candidate = candidateFor(pin.drugId);
                    const genes = candidate ? intermediates(candidate.explanation_paths ?? []).filter((node) => node.type.toLowerCase().includes("gene")) : [];
                    return (
                      <td key={pin.drugId}>
                        {genes.length === 0 ? (
                          <span className="muted">None</span>
                        ) : (
                          <ul className="pill-row">
                            {genes.slice(0, 5).map((gene) => (
                              <li key={gene.id}>
                                <button type="button" className="entity-link" onClick={() => onOpenTarget(gene.name)}>
                                  {gene.name}
                                </button>
                              </li>
                            ))}
                            {genes.length > 5 ? <li className="muted">+{genes.length - 5}</li> : null}
                          </ul>
                        )}
                      </td>
                    );
                  })}
                </tr>

                <Group label="Live evidence" span={pins.length + 1} />
                <CountRow label="Papers (keyword matches)" pins={pins} columns={columns} field="pubmed" sources={["pubmed"]} />
                <CountRow label="Registered trials" pins={pins} columns={columns} field="trials" sources={["clinical_trials"]} />
                <CountRow label="Label records" pins={pins} columns={columns} field="labels" sources={["openfda", "dailymed"]} />
                <tr>
                  <th scope="row">Boxed warnings on labels</th>
                  {pins.map((pin) => {
                    const column = columns[pin.drugId];
                    if (!column || column.phase !== "done") return <td key={pin.drugId} className="muted">{column?.phase === "error" ? "Unavailable" : "Not looked up"}</td>;
                    const openfdaFailed = column.meta.failed.includes("openfda");
                    if (openfdaFailed) return <td key={pin.drugId} className="muted">Unavailable</td>;
                    return <td key={pin.drugId}>{column.meta.boxed > 0 ? <Flag tone="danger">{column.meta.boxed} boxed</Flag> : <span className="muted">None flagged</span>}</td>;
                  })}
                </tr>

                <Group label="Research context" span={pins.length + 1} />
                <tr>
                  <th scope="row">Lookup status</th>
                  {pins.map((pin) => (
                    <td key={pin.drugId}>{statusText(columns[pin.drugId])}</td>
                  ))}
                </tr>
                <tr>
                  <th scope="row">Evidence retrieved</th>
                  {pins.map((pin) => {
                    const column = columns[pin.drugId];
                    return <td key={pin.drugId}>{column?.phase === "done" ? (freshness(column.meta.retrievedAt) ?? <span className="muted">Not recorded</span>) : <span className="muted">-</span>}</td>;
                  })}
                </tr>
                <tr>
                  <th scope="row">Notebook</th>
                  {pins.map((pin) => {
                    const entry = notebookFor(pin.drugName);
                    return <td key={pin.drugId}>{entry ? <Flag tone="accent">{STATUS_LABEL[entry.status]}</Flag> : <span className="muted">Not saved</span>}</td>;
                  })}
                </tr>
              </tbody>
            </table>
          </div>
          <p className="table-note">Clinical stage and targets are what Open Targets records for the drug in this disease; drugs are matched by exact name, and a target with no recorded association is said to have none rather than scored zero.</p>
          <p className="table-note">Counts are records returned, up to {RECORD_CAP} per source, so they show whether records exist, not how much evidence there is. "Unavailable" means a source did not answer; zero means it answered with nothing.</p>
        </>
      )}
    </div>
  );
}

function Group({ label, span }: { label: string; span: number }) {
  return (
    <tr className="group-row">
      <th scope="colgroup" colSpan={span}>
        {label}
      </th>
    </tr>
  );
}

function statusText(column: Column | undefined) {
  if (!column || column.phase === "pending") return <span className="muted">Not looked up</span>;
  if (column.phase === "loading") return <span className="muted">Looking up</span>;
  if (column.phase === "error") return <span className="is-danger-text">Could not reach the evidence API</span>;
  return column.meta.failed.length === 0 ? "All sources answered" : <span className="is-caution-text">Partial: {column.meta.failed.join(", ")} unavailable</span>;
}

function CountRow({ label, pins, columns, field, sources }: { label: string; pins: Pin[]; columns: Record<string, Column>; field: "pubmed" | "trials" | "labels"; sources: string[] }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      {pins.map((pin) => {
        const column = columns[pin.drugId];
        if (!column || column.phase === "pending") return <td key={pin.drugId} className="muted">Not looked up</td>;
        if (column.phase === "loading") return <td key={pin.drugId} className="muted">Looking up</td>;
        if (column.phase === "error") return <td key={pin.drugId} className="muted">Unavailable</td>;
        const failedHere = sources.filter((source) => column.meta.failed.includes(source));
        if (failedHere.length === sources.length) return <td key={pin.drugId} className="muted" title={`${failedHere.join(", ")} did not answer`}>Unavailable</td>;
        const value = column.meta[field];
        return (
          <td key={pin.drugId}>
            <span className="cell-bar">
              <ScoreBar value={value} max={RECORD_CAP} label={`${pin.drugName}: ${value} ${label.toLowerCase()}`} tone="ink" />
              <span className="mono" title={failedHere.length > 0 ? "One source did not answer, so this count is incomplete" : undefined}>
                {value}
                {failedHere.length > 0 ? "*" : ""}
              </span>
            </span>
          </td>
        );
      })}
    </tr>
  );
}
