import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { peekLookup, storeLookup } from "../hooks/useLookup.js";
import { fixed } from "../lib/format.js";
import { evidenceKey } from "./EvidenceView.js";
import type { Pin } from "./CandidatesView.js";
import { Notice, ScoreBar, ViewHeader } from "./ui.js";

type EvidenceLookupResponse = components["schemas"]["EvidenceLookupResponse"];

const MIN_PINS = 2;
const RECORD_CAP = 5;

type Column =
  | { phase: "pending" }
  | { phase: "loading" }
  | { phase: "error" }
  | { phase: "done"; pubmed: number; trials: number; labels: number; failed: string[] };

function summarise(result: EvidenceLookupResponse): Column {
  return {
    phase: "done",
    pubmed: result.bundle.pubmed?.length ?? 0,
    trials: result.bundle.clinical_trials?.length ?? 0,
    labels: result.bundle.safety?.length ?? 0,
    failed: result.source_status.filter((status) => !status.succeeded).map((status) => status.source),
  };
}

interface CompareViewProps {
  disease: string;
  pins: Pin[];
  maxPins: number;
  onUnpin: (drugId: string) => void;
  onAddByName: (drugName: string) => void;
  onEvidence: (drugName: string) => void;
}

export function CompareView({ disease, pins, maxPins, onUnpin, onAddByName, onEvidence }: CompareViewProps) {
  const [columns, setColumns] = useState<Record<string, Column>>({});
  const [draft, setDraft] = useState("");
  const [running, setRunning] = useState(false);

  // Reuse anything the Evidence view already fetched for these drugs. Only complete answers are kept there.
  useEffect(() => {
    if (!disease) return;
    setColumns((current) => {
      const next = { ...current };
      for (const pin of pins) {
        const cached = peekLookup<EvidenceLookupResponse>("evidence", evidenceKey(pin.drugName, disease));
        if (cached && next[pin.drugId]?.phase !== "done") next[pin.drugId] = summarise(cached);
      }
      return next;
    });
  }, [pins, disease]);

  async function lookupAll() {
    if (!disease || pins.length < MIN_PINS) return;
    setRunning(true);
    setColumns((current) => {
      const next = { ...current };
      // Columns that are missing, errored or only partly answered are asked again; complete ones are left alone.
      for (const pin of pins) {
        const column = next[pin.drugId];
        if (!column || column.phase !== "done" || column.failed.length > 0) next[pin.drugId] = { phase: "loading" };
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
        setColumns((current) => ({ ...current, [pin.drugId]: summarise(result) }));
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

  const scores = pins.map((pin) => pin.score ?? 0);
  const maxScore = Math.max(...scores, 0);
  const canAdd = pins.length < maxPins;
  const ready = pins.length >= MIN_PINS && disease.length > 0;

  return (
    <div className="view">
      <ViewHeader
        title="Compare"
        lede={`Put two to ${maxPins} candidates side by side for ${disease || "a disease"}. This only lays out facts. It never picks a best candidate.`}
      />

      {pins.length === 0 ? (
        <Notice>Nothing pinned yet. Open a candidate in the Candidates view and choose "Pin to compare", or add a drug by name below.</Notice>
      ) : null}

      <form className="inline-form" onSubmit={addByName}>
        <label htmlFor="compare-add-input">Add a drug by name</label>
        <input id="compare-add-input" type="text" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="e.g. sildenafil" autoComplete="off" disabled={!canAdd} />
        <button type="submit" className="btn" disabled={!canAdd || draft.trim().length === 0}>
          Add
        </button>
      </form>

      {pins.length > 0 && (
        <>
          <div className="actions">
            <button type="button" className="btn btn-primary" onClick={() => void lookupAll()} disabled={!ready || running}>
              {running ? "Looking up" : "Look up evidence for all"}
            </button>
            <span className="muted">{ready ? `Counts are records returned, up to ${RECORD_CAP} per source.` : `Pin at least ${MIN_PINS} candidates and choose a disease to compare.`}</span>
          </div>

          <div className="matrix-wrap">
            <table className="compare">
              <thead>
                <tr>
                  <th scope="col">
                    <span className="sr-only">Measure</span>
                  </th>
                  {pins.map((pin) => (
                    <th key={pin.drugId} scope="col">
                      <span className="compare-drug">{pin.drugName}</span>
                      <span className="compare-links">
                        <button type="button" className="link" onClick={() => onEvidence(pin.drugName)}>
                          Evidence
                        </button>
                        <button type="button" className="link" onClick={() => onUnpin(pin.drugId)}>
                          Remove
                        </button>
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Position in the ranking</th>
                  {pins.map((pin) => (
                    <td key={pin.drugId}>{pin.rank !== null ? <span className="mono">#{pin.rank}</span> : <span className="muted">not from this ranking</span>}</td>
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
                        <span className="muted">none</span>
                      )}
                    </td>
                  ))}
                </tr>
                <CountRow label="Papers returned" pins={pins} columns={columns} field="pubmed" />
                <CountRow label="Trials returned" pins={pins} columns={columns} field="trials" />
                <CountRow label="Label records returned" pins={pins} columns={columns} field="labels" />
                <tr>
                  <th scope="row">Lookup status</th>
                  {pins.map((pin) => {
                    const column = columns[pin.drugId];
                    return <td key={pin.drugId}>{statusText(column)}</td>;
                  })}
                </tr>
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function statusText(column: Column | undefined): React.ReactNode {
  if (!column || column.phase === "pending") return <span className="muted">not looked up</span>;
  if (column.phase === "loading") return <span className="muted">looking up</span>;
  if (column.phase === "error") return <span className="text-bad">could not reach the evidence API</span>;
  return column.failed.length === 0 ? "all sources answered" : <span className="text-warn">partial: {column.failed.join(", ")} unavailable</span>;
}

const SOURCES_FOR: Record<"pubmed" | "trials" | "labels", string[]> = {
  pubmed: ["pubmed"],
  trials: ["clinical_trials"],
  labels: ["openfda", "dailymed"],
};

function CountRow({ label, pins, columns, field }: { label: string; pins: Pin[]; columns: Record<string, Column>; field: "pubmed" | "trials" | "labels" }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      {pins.map((pin) => {
        const column = columns[pin.drugId];
        if (!column || column.phase === "pending") return <td key={pin.drugId} className="muted">-</td>;
        if (column.phase === "loading") return <td key={pin.drugId} className="muted">...</td>;
        if (column.phase === "error") return <td key={pin.drugId} className="muted">unavailable</td>;
        const sources = SOURCES_FOR[field];
        const failedHere = sources.filter((source) => column.failed.includes(source));
        // Every source behind this row failed: say so, never show a zero that looks like "none found".
        if (failedHere.length === sources.length) return <td key={pin.drugId} className="muted" title={`${failedHere.join(", ")} did not answer`}>unavailable</td>;
        const partial = failedHere.length > 0;
        return (
          <td key={pin.drugId}>
            <span className="cell-bar">
              <ScoreBar value={column[field]} max={RECORD_CAP} label={`${pin.drugName}: ${column[field]} ${label.toLowerCase()}`} tone="ink" />
              <span className="mono" title={partial ? `${failedHere.join(", ")} did not answer, so this count is incomplete` : undefined}>
                {column[field]}
                {partial ? "*" : ""}
              </span>
            </span>
          </td>
        );
      })}
    </tr>
  );
}
