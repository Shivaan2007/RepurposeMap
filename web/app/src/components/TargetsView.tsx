import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";
import { RepurposeMapApiError } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { fixed } from "../lib/format.js";
import { DivergingBar, Notice, ScoreBar, Skeleton, ViewHeader } from "./ui.js";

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
  return "Could not reach the target-scorecard API.";
}

export function TargetsView({ request }: { request: TargetRequest | null }) {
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
    <div className="view">
      <ViewHeader
        title="Target scorecard"
        lede="Which proteins are worth hitting? Tractability, Open Targets' own prioritisation factors, and the tissues where a gene is most highly expressed. There is no disease context here."
      />
      <form className="inline-form" onSubmit={submit}>
        <label htmlFor="scorecard-gene-input">Gene symbol</label>
        <input id="scorecard-gene-input" type="text" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="e.g. BMPR2" autoComplete="off" />
        <button type="submit" className="btn btn-primary" disabled={state.phase === "loading" || draft.trim().length === 0}>
          Look up
        </button>
      </form>
      <div aria-live="polite">
        {state.phase === "idle" && <Notice>Type a gene symbol, or open one from the Biology view by clicking a gene.</Notice>}
        {state.phase === "loading" && <Skeleton rows={8} label="Querying Open Targets" />}
        {state.phase === "error" && <Notice tone="bad">{state.message}</Notice>}
        {state.phase === "done" && <Result result={state.result} />}
      </div>
    </div>
  );
}

function Result({ result }: { result: TargetScorecardResponse }) {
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
      <div className="gene-title">
        <span className="gene-title-symbol">{scorecard.approved_symbol}</span>
        <span className="gene-title-name">{scorecard.approved_name}</span>
      </div>
      <p className="provenance">
        Resolved to <strong>{scorecard.approved_symbol}</strong> <span className="mono">{scorecard.ensembl_id}</span>
        {resolvedFrom && resolvedFrom.length > 1 ? `. ${resolvedFrom.length} other candidates were considered.` : "."}
      </p>

      <section className="block">
        <h3>Tractability</h3>
        {tractability.length === 0 ? (
          <Notice>No tractability criteria were reported.</Notice>
        ) : (
          <>
            <p className="axis-note">{anyMet ? "A filled dot means the criterion is met." : "No tractability criterion is met for this gene."}</p>
            <div className="matrix-wrap">
              <table className="matrix">
                <thead>
                  <tr>
                    <th scope="col">
                      <span className="sr-only">Criterion</span>
                    </th>
                    {modalities.map((modality) => (
                      <th key={modality} scope="col" title={MODALITY_NAME[modality] ?? modality}>
                        {modality}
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
                              <span className="cell-none" aria-label="not applicable">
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
            <p className="legend">
              {modalities.map((modality) => `${modality} = ${MODALITY_NAME[modality] ?? modality}`).join(". ")}.
            </p>
          </>
        )}
      </section>

      <section className="block">
        <div className="list-head">
          <h3>Prioritisation factors</h3>
          <div className="segmented" role="group" aria-label="Order factors by">
            <button type="button" aria-pressed={order === "value"} onClick={() => setOrder("value")}>
              By value
            </button>
            <button type="button" aria-pressed={order === "name"} onClick={() => setOrder("name")}>
              By name
            </button>
          </div>
        </div>
        {factors.length === 0 ? (
          <Notice>No prioritisation factors were reported.</Notice>
        ) : (
          <>
            <p className="axis-note">Each factor is reported on a scale from -1 to +1. The bar grows left of the centre line for negative values.</p>
            <ul className="factor-list">
              {factors.map(([name, value], index) => (
                <li key={name} style={{ ["--i" as string]: index }}>
                  <span className="factor-name">{name}</span>
                  <DivergingBar value={value} label={`${name}: ${fixed(value)}`} />
                  <span className="factor-val">{fixed(value, 2)}</span>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>

      <section className="block">
        <h3>Highest-expressing tissues</h3>
        {tissues.length === 0 ? (
          <Notice>No tissue expression data.</Notice>
        ) : (
          <>
            <p className="axis-note">
              Bars start at zero{unit ? `. Unit: ${unit}` : ""}. The same tissue can appear more than once: these are separate records as reported.
            </p>
            <ul className="factor-list">
              {tissues.map((tissue, index) => (
                <li key={`${tissue.tissue}-${index}`} style={{ ["--i" as string]: index }}>
                  <span className="factor-name">{tissue.tissue}</span>
                  <ScoreBar value={tissue.median ?? 0} max={tissueMax} label={`${tissue.tissue}: ${fixed(tissue.median, 1)}`} tone="ink" />
                  <span className="factor-val">{tissue.median === null || tissue.median === undefined ? "n/a" : tissue.median.toFixed(1)}</span>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>
      <p className="disclaimer">{result.disclaimer}</p>
    </>
  );
}
