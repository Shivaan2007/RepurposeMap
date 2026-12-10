import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";
import { RepurposeMapApiError } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { fixed } from "../lib/format.js";
import { freshness } from "../lib/evidenceModel.js";
import { DivergingBar, EmptyState, Flag, Notice, PageHead, ScoreBar, Section, Skeleton, describeLookupFailure } from "./ui.js";

type TargetScorecardResponse = components["schemas"]["TargetScorecardResponse"];

export interface TargetRequest {
  gene: string;
  nonce: number;
}

const MODALITY_NAME: Record<string, string> = {
  SM: "Small molecule",
  AB: "Antibody",
  PR: "PROTAC",
  OC: "Other modalities",
};

function describeError(error: unknown): string {
  if (error instanceof RepurposeMapApiError && error.status === 404) return "Open Targets found no matching gene.";
  return describeLookupFailure(error, "target scorecard");
}

export function TargetsView({ request, pathGenes, candidateName }: { request: TargetRequest | null; pathGenes: string[]; candidateName: string | null }) {
  const [draft, setDraft] = useState(request?.gene ?? "");
  const { state, key, run } = useLookup<TargetScorecardResponse>("target");

  function lookup(gene: string) {
    const trimmed = gene.trim();
    if (trimmed.length === 0) return;
    void run(trimmed.toLowerCase(), () => apiClient.lookupTargetScorecard({ gene_symbol: trimmed }), describeError);
  }

  useEffect(() => {
    if (!request) return;
    setDraft(request.gene);
    if (key !== request.gene.trim().toLowerCase()) lookup(request.gene);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request?.nonce]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    lookup(draft);
  }

  return (
    <div className="page">
      <PageHead
        eyebrow="Targets"
        title="Target scorecard"
        lede="Is a gene a workable target? Tractability, Open Targets' own prioritisation factors and where the gene is most expressed. There is no disease context on this page."
      />
      <form className="lookup-form" onSubmit={submit}>
        <div className="field">
          <label htmlFor="scorecard-gene-input">Gene symbol</label>
          <input id="scorecard-gene-input" type="text" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="e.g. BMPR2" autoComplete="off" />
        </div>
        <button type="submit" className="button button-primary" disabled={state.phase === "loading" || draft.trim().length === 0}>
          {state.phase === "loading" ? "Looking up" : "Look up"}
        </button>
      </form>
      {pathGenes.length > 0 && (
        <p className="section-note">
          Genes on {candidateName ? `${candidateName}'s` : "the selected candidate's"} explanation paths:{" "}
          {pathGenes.slice(0, 10).map((gene, index) => (
            <span key={gene}>
              {index > 0 ? ", " : ""}
              <button type="button" className="entity-link" onClick={() => lookup(gene)}>
                {gene}
              </button>
            </span>
          ))}
        </p>
      )}
      <div aria-live="polite">
        {state.phase === "idle" && (
          <EmptyState title="No gene selected">
            <p>Type a gene symbol above, or open a gene from the Biology page, or from a candidate's explanation paths.</p>
          </EmptyState>
        )}
        {state.phase === "loading" && <Skeleton rows={8} label="Querying Open Targets" />}
        {state.phase === "error" && <Notice tone="danger" title="Target scorecard unavailable">{state.message}</Notice>}
        {state.phase === "done" && <Result result={state.result} onPath={pathGenes.some((gene) => gene.toLowerCase() === state.result.scorecard.approved_symbol.toLowerCase())} candidateName={candidateName} />}
      </div>
    </div>
  );
}

function Result({ result, onPath, candidateName }: { result: TargetScorecardResponse; onPath: boolean; candidateName: string | null }) {
  const { scorecard, resolved_from: resolvedFrom } = result;
  const [order, setOrder] = useState<"value" | "name">("value");
  const tractability = scorecard.tractability ?? [];
  const modalities = [...new Set(tractability.map((item) => item.modality))];
  const labels = [...new Set(tractability.map((item) => item.label))];
  const met = new Map(tractability.map((item) => [`${item.modality}|${item.label}`, item.value]));
  const anyMet = tractability.some((item) => item.value);
  const factors = Object.entries(scorecard.prioritisation_factors ?? {}).sort(([nameA, valueA], [nameB, valueB]) =>
    order === "name" ? nameA.localeCompare(nameB) : valueB - valueA,
  );
  const tissues = scorecard.top_tissue_expression ?? [];
  const tissueMax = Math.max(...tissues.map((tissue) => tissue.median ?? 0), 0);
  const unit = tissues.find((tissue) => tissue.unit)?.unit;

  return (
    <>
      <header className="entity-head">
        <div>
          <h2 className="entity-symbol">{scorecard.approved_symbol}</h2>
          <p className="entity-name">{scorecard.approved_name}</p>
        </div>
        <dl className="entity-ids">
          <div>
            <dt>Ensembl ID</dt>
            <dd className="mono">{scorecard.ensembl_id}</dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>Open Targets Platform</dd>
          </div>
          <div>
            <dt>Retrieved</dt>
            <dd>{freshness(scorecard.retrieved_at) ?? "Not recorded"}</dd>
          </div>
        </dl>
      </header>
      {resolvedFrom && resolvedFrom.length > 1 ? <p className="provenance-line">Matched from {resolvedFrom.length} candidate genes; showing the best match.</p> : null}
      {onPath && (
        <p className="section-note">
          <Flag tone="accent">Linked to candidate</Flag> This gene sits on an explanation path for {candidateName ?? "the selected candidate"}. That is graph connectivity, not evidence the drug acts on it.
        </p>
      )}

      <Section title="Tractability" id="tractability-heading">
        {tractability.length === 0 ? (
          <Notice>No tractability criteria were reported.</Notice>
        ) : (
          <>
            <p className="table-note">{anyMet ? "A filled dot means the criterion is met." : "No tractability criterion is met for this gene."}</p>
            <div className="table-wrap">
              <table className="data-table matrix-table">
                <thead>
                  <tr>
                    <th scope="col">Criterion</th>
                    {modalities.map((modality) => (
                      <th key={modality} scope="col" title={MODALITY_NAME[modality] ?? modality}>
                        {MODALITY_NAME[modality] ?? modality}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {labels.map((label) => (
                    <tr key={label}>
                      <th scope="row">{label}</th>
                      {modalities.map((modality) => {
                        const value = met.get(`${modality}|${label}`);
                        return (
                          <td key={modality}>
                            {value === undefined ? (
                              <span className="muted" aria-label="not applicable">
                                -
                              </span>
                            ) : (
                              <span className={`cell-dot${value ? " is-met" : ""}`} role="img" aria-label={`${MODALITY_NAME[modality] ?? modality}, ${label}: ${value ? "met" : "not met"}`} />
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </Section>

      <Section
        title="Prioritisation factors"
        id="factors-heading"
        aside={
          <div className="segmented" role="group" aria-label="Order factors by">
            <button type="button" aria-pressed={order === "value"} onClick={() => setOrder("value")}>
              By value
            </button>
            <button type="button" aria-pressed={order === "name"} onClick={() => setOrder("name")}>
              By name
            </button>
          </div>
        }
      >
        {factors.length === 0 ? (
          <Notice>No prioritisation factors were reported.</Notice>
        ) : (
          <>
            <p className="table-note">Each factor is on a scale from -1 to +1; negative values grow left of the centre line.</p>
            <ul className="factor-list">
              {factors.map(([name, value]) => (
                <li key={name}>
                  <span className="factor-name">{name}</span>
                  <DivergingBar value={value} label={`${name}: ${fixed(value)}`} />
                  <span className="mono factor-val">{fixed(value, 2)}</span>
                </li>
              ))}
            </ul>
          </>
        )}
      </Section>

      <Section title="Highest-expressing tissues" id="tissues-heading">
        {tissues.length === 0 ? (
          <Notice>No tissue expression data was reported.</Notice>
        ) : (
          <>
            <p className="table-note">Bars start at zero{unit ? `. Unit: ${unit}` : ""}. The same tissue can appear more than once: these are separate records as reported.</p>
            <ul className="factor-list">
              {tissues.map((tissue, index) => (
                <li key={`${tissue.tissue}-${index}`}>
                  <span className="factor-name">{tissue.tissue}</span>
                  <ScoreBar value={tissue.median ?? 0} max={tissueMax} label={`${tissue.tissue}: ${fixed(tissue.median, 1)}`} tone="ink" />
                  <span className="mono factor-val">{tissue.median === null || tissue.median === undefined ? "n/a" : tissue.median.toFixed(1)}</span>
                </li>
              ))}
            </ul>
          </>
        )}
      </Section>
      <p className="disclaimer">{result.disclaimer}</p>
    </>
  );
}
