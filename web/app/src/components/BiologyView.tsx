import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";
import { RepurposeMapApiError } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { fixed } from "../lib/format.js";
import { AllGenes } from "./AllGenes.js";
import { Notice, ScoreBar, Skeleton, ViewHeader } from "./ui.js";

type DiseaseBiologyResponse = components["schemas"]["DiseaseBiologyResponse"];
type TargetAssociation = components["schemas"]["TargetAssociation"];

type SortKey = "overall" | "genetic";

function describeError(error: unknown): string {
  if (error instanceof RepurposeMapApiError && error.status === 404) return "Open Targets found no matching disease.";
  return "Could not reach the disease-biology API.";
}

export function BiologyView({ disease, onOpenTarget }: { disease: string; onOpenTarget: (gene: string) => void }) {
  const [draft, setDraft] = useState(disease);
  const [sort, setSort] = useState<SortKey>("overall");
  const { state, key, run } = useLookup<DiseaseBiologyResponse>("biology");

  function lookup(name: string) {
    const trimmed = name.trim();
    if (trimmed.length === 0) return;
    void run(trimmed.toLowerCase(), () => apiClient.lookupDiseaseBiology({ disease_name: trimmed, max_targets: 10 }), describeError);
  }

  useEffect(() => {
    setDraft(disease);
    if (disease && key !== disease.trim().toLowerCase()) lookup(disease);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [disease]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    lookup(draft);
  }

  return (
    <div className="view">
      <ViewHeader
        title="Disease biology"
        lede="What goes wrong in this disease? The genes most strongly associated with it, ranked by genetic evidence, from Open Targets. An association is a research signal, not a causal claim."
      />
      <form className="inline-form" onSubmit={submit}>
        <label htmlFor="biology-disease-input">Disease or condition</label>
        <input id="biology-disease-input" type="text" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="e.g. pulmonary arterial hypertension" />
        <button type="submit" className="btn btn-primary" disabled={state.phase === "loading" || draft.trim().length === 0}>
          Look up
        </button>
      </form>

      <div aria-live="polite">
        {state.phase === "idle" && <Notice>Choose a disease on the left, or type one above, to see its associated genes.</Notice>}
        {state.phase === "loading" && <Skeleton rows={8} label="Querying Open Targets" />}
        {state.phase === "error" && <Notice tone="bad">{state.message}</Notice>}
        {state.phase === "done" && <Result result={state.result} sort={sort} onSort={setSort} onOpenTarget={onOpenTarget} />}
      </div>
    </div>
  );
}

function Result({ result, sort, onSort, onOpenTarget }: { result: DiseaseBiologyResponse; sort: SortKey; onSort: (key: SortKey) => void; onOpenTarget: (gene: string) => void }) {
  const { module, resolved_from: resolvedFrom } = result;
  const [openGene, setOpenGene] = useState<string | null>(null);
  const [expandedText, setExpandedText] = useState(false);
  const targets = [...(module.targets ?? [])].sort((a, b) => {
    const left = sort === "genetic" ? (a.genetic_association_score ?? -1) : a.overall_score;
    const right = sort === "genetic" ? (b.genetic_association_score ?? -1) : b.overall_score;
    return right - left;
  });
  const description = module.disease_description ?? "";
  const long = description.length > 320;

  return (
    <>
      <p className="provenance">
        Resolved to <strong>{module.disease_name}</strong> <span className="mono">{module.disease_id}</span>
        {resolvedFrom && resolvedFrom.length > 1 ? `. ${resolvedFrom.length} other candidates were considered.` : "."}
      </p>
      {description && (
        <p className="prose">
          {long && !expandedText ? `${description.slice(0, 320)}...` : description}{" "}
          {long && (
            <button type="button" className="link" onClick={() => setExpandedText((value) => !value)}>
              {expandedText ? "Show less" : "Show more"}
            </button>
          )}
        </p>
      )}

      {targets.length === 0 ? null : (
        <>
      <div className="list-head">
        <h3>
          Associated genes <span className="muted">{targets.length} of {module.total_associated_targets.toLocaleString()}</span>
        </h3>
        <div className="segmented" role="group" aria-label="Sort genes by">
          <button type="button" aria-pressed={sort === "overall"} onClick={() => onSort("overall")}>
            Overall score
          </button>
          <button type="button" aria-pressed={sort === "genetic"} onClick={() => onSort("genetic")}>
            Genetic evidence
          </button>
        </div>
      </div>
      <p className="axis-note legend-line">
        <span className="swatch swatch-ink" aria-hidden="true" /> Overall score
        <span className="swatch swatch-signal" aria-hidden="true" /> Genetic evidence
        <span className="legend-scale">Both bars run from 0 to 1, as reported by Open Targets.</span>
      </p>

        </>
      )}

      {targets.length === 0 ? (
        <Notice>
          Open Targets lists no gene associations for this exact term. For narrow or rare subtypes it usually records
          the evidence on a broader parent disease, so try a more general name.
        </Notice>
      ) : (
        <ol className="gene-list">
          {targets.map((target, index) => (
            <GeneRow
              key={target.ensembl_id}
              target={target}
              index={index}
              open={openGene === target.ensembl_id}
              onToggle={() => setOpenGene((current) => (current === target.ensembl_id ? null : target.ensembl_id))}
              onOpenTarget={onOpenTarget}
            />
          ))}
        </ol>
      )}
      {module.total_associated_targets > targets.length && (
        <AllGenes diseaseId={module.disease_id} diseaseName={module.disease_name} total={module.total_associated_targets} onOpenTarget={onOpenTarget} />
      )}
      <p className="disclaimer">{result.disclaimer}</p>
    </>
  );
}

function GeneRow({ target, index, open, onToggle, onOpenTarget }: { target: TargetAssociation; index: number; open: boolean; onToggle: () => void; onOpenTarget: (gene: string) => void }) {
  const pathways = target.pathways ?? [];
  const genetic = target.genetic_association_score;
  return (
    <li className={`gene-item${open ? " is-open" : ""}`} style={{ ["--i" as string]: index }}>
      <button type="button" className="gene-row" aria-expanded={open} onClick={onToggle}>
        <span className="gene-symbol">{target.approved_symbol}</span>
        <span className="gene-name">{target.approved_name}</span>
        <span className="gene-bars">
          <span className="gene-bar-line">
            <ScoreBar value={target.overall_score} max={1} label={`${target.approved_symbol} overall score ${fixed(target.overall_score)}`} tone="ink" />
            <span className="gene-val">{fixed(target.overall_score, 2)}</span>
          </span>
          <span className="gene-bar-line">
            {genetic !== null && genetic !== undefined ? (
              <>
                <ScoreBar value={genetic} max={1} label={`${target.approved_symbol} genetic association ${fixed(genetic)}`} />
                <span className="gene-val">{fixed(genetic, 2)}</span>
              </>
            ) : (
              <span className="gene-val muted">no genetic score</span>
            )}
          </span>
        </span>
      </button>
      {open && (
        <div className="gene-detail">
          {pathways.length > 0 ? (
            <>
              <h4>Pathways</h4>
              <ul className="tag-list">
                {pathways.map((pathway) => (
                  <li key={pathway.pathway}>{pathway.pathway}</li>
                ))}
              </ul>
            </>
          ) : (
            <p className="detail-note">No pathways reported for this gene.</p>
          )}
          <div className="actions">
            <button type="button" className="btn btn-primary" onClick={() => onOpenTarget(target.approved_symbol)}>
              Open target scorecard for {target.approved_symbol}
            </button>
            <span className="muted mono">{target.ensembl_id}</span>
          </div>
        </div>
      )}
    </li>
  );
}
