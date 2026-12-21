import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";
import { RepurposeMapApiError } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { fixed } from "../lib/format.js";
import { freshness } from "../lib/evidenceModel.js";
import { intermediates } from "../lib/pathModel.js";
import type { CandidateDrug, QueryState, SelectedCandidate } from "../lib/types.js";
import { AllGenes } from "./AllGenes.js";
import { BodySystemStrip } from "./BodySystems.js";
import { ReactomeFigure } from "./ReactomeFigure.js";
import { DiseaseContext } from "./DiseaseContext.js";
import { PathChain } from "./PathChain.js";
import { EmptyState, Flag, Notice, PageHead, ScoreBar, Section, Skeleton, describeLookupFailure } from "./ui.js";

type DiseaseBiologyResponse = components["schemas"]["DiseaseBiologyResponse"];
type TargetAssociation = components["schemas"]["TargetAssociation"];

type SortKey = "overall" | "genetic";

function describeError(error: unknown): string {
  if (error instanceof RepurposeMapApiError && error.status === 404) return "Open Targets found no disease matching this name. Try a broader term.";
  return describeLookupFailure(error, "disease-biology");
}

interface BiologyViewProps {
  disease: string;
  ranking: QueryState;
  selected: SelectedCandidate | null;
  candidate: CandidateDrug | null;
  onOpenTarget: (gene: string) => void;
  onSelectRank: (rank: number) => void;
}

export function BiologyView({ disease, ranking, selected, candidate, onOpenTarget, onSelectRank }: BiologyViewProps) {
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
    <div className="page">
      <PageHead
        eyebrow={disease ? `Biology of ${disease}` : "Biology"}
        title="Disease biology and explanation paths"
        lede="What the knowledge graph connects between a candidate and the disease, and which genes Open Targets associates with the disease. A connection is a research signal, not a causal claim."
      />

      {state.phase === "done" && (
        <>
          <DiseaseContext module={state.result.module} />
          <Section title="Body systems Open Targets files this under" id="body-systems-heading">
            <BodySystemStrip module={state.result.module} />
          </Section>
        </>
      )}
      {state.phase === "loading" && (
        <Section title="About this disease" id="disease-context-loading">
          <Skeleton rows={3} label="Loading the disease description from Open Targets" />
        </Section>
      )}

      <Section title="Explanation paths" id="paths-heading" aside={selected ? <Flag>{selected.drugName}</Flag> : null}>
        <Paths ranking={ranking} selected={selected} candidate={candidate} disease={disease} onOpenTarget={onOpenTarget} onSelectRank={onSelectRank} />
      </Section>

      {selected && candidate && (
        <Section title="Pathway figure" id="pathway-figure-heading" aside={<span>Source: Reactome</span>}>
          <ReactomeFigure
            drugName={selected.drugName}
            pathGenes={intermediates(candidate.explanation_paths ?? [])
              .filter((node) => node.type.toLowerCase().includes("gene"))
              .map((node) => node.name)}
          />
        </Section>
      )}

      <Section title="Genes associated with the disease" id="genes-heading">
        <form className="lookup-form" onSubmit={submit}>
          <div className="field">
            <label htmlFor="biology-disease-input">Disease or condition</label>
            <input id="biology-disease-input" type="text" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="e.g. pulmonary arterial hypertension" autoComplete="off" />
          </div>
          <button type="submit" className="button button-primary" disabled={state.phase === "loading" || draft.trim().length === 0}>
            {state.phase === "loading" ? "Looking up" : "Look up"}
          </button>
        </form>
        <div aria-live="polite">
          {state.phase === "idle" && (
            <EmptyState title="No disease selected">
              <p>Choose a disease in the sidebar, or type one above, to see its associated genes from Open Targets.</p>
            </EmptyState>
          )}
          {state.phase === "loading" && <Skeleton rows={8} label="Querying Open Targets" />}
          {state.phase === "error" && <Notice tone="danger" title="Gene associations unavailable">{state.message}</Notice>}
          {state.phase === "done" && <Genes result={state.result} sort={sort} onSort={setSort} onOpenTarget={onOpenTarget} />}
        </div>
      </Section>
    </div>
  );
}

function Paths({ ranking, selected, candidate, disease, onOpenTarget, onSelectRank }: { ranking: QueryState; selected: SelectedCandidate | null; candidate: CandidateDrug | null; disease: string; onOpenTarget: (gene: string) => void; onSelectRank: (rank: number) => void }) {
  if (ranking.phase !== "done" || ranking.result.model_status === "not_available") {
    return (
      <EmptyState title={ranking.phase === "loading" ? "Loading the ranking" : "No ranked candidates, so no explanation paths"}>
        <p>Explanation paths come from a precomputed ranking, so they exist only for diseases that have one. The gene associations below do not depend on it.</p>
      </EmptyState>
    );
  }
  const candidates = ranking.result.candidates ?? [];
  if (!selected || !candidate) {
    return (
      <>
        <p className="section-note">Select a candidate to see how the graph connects it to {disease || "the disease"}.</p>
        <ul className="pick-list">
          {candidates.map((item, index) => {
            const count = (item.explanation_paths ?? []).length;
            return (
              <li key={item.drug_id}>
                <button type="button" className="pick-row" onClick={() => onSelectRank(index + 1)}>
                  <span className="mono pick-rank">#{index + 1}</span>
                  <span className="pick-name">{item.drug_name}</span>
                  <span className="pick-meta">{count > 0 ? `${count} ${count === 1 ? "path" : "paths"}` : "no path"}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </>
    );
  }
  const paths = candidate.explanation_paths ?? [];
  if (paths.length === 0) {
    return (
      <EmptyState title={`No explanation path recorded for ${selected.drugName}`}>
        <p>
          The graph search found no route within three hops from this drug to {disease}, after excluding direct drug-disease edges and side-effect style relations. That means no explanation is available, not that the drug is unrelated.
        </p>
      </EmptyState>
    );
  }
  const genes = intermediates(paths).filter((node) => node.type.toLowerCase().includes("gene"));
  return (
    <>
      <p className="section-note">
        {paths.length} {paths.length === 1 ? "route" : "routes"} from <strong>{selected.drugName}</strong> to {disease}, read in the direction recorded (drug first). Direct drug-disease edges and side-effect relations are excluded.
        {genes.length > 0 ? (
          <>
            {" "}
            Genes on these routes:{" "}
            {genes.slice(0, 6).map((gene, index) => (
              <span key={gene.id}>
                {index > 0 ? ", " : ""}
                <button type="button" className="entity-link" onClick={() => onOpenTarget(gene.name)}>
                  {gene.name}
                </button>
              </span>
            ))}
            .
          </>
        ) : null}
      </p>
      <ol className="path-list">
        {paths.map((path, index) => {
          const hops = (path.steps ?? []).length;
          return (
            <li key={index}>
              <details open={index < 3}>
                <summary>
                  <span className="path-summary-title">Route {index + 1}</span>
                  <span className="path-summary-meta">
                    {hops} {hops === 1 ? "hop" : "hops"}
                    {path.path_score != null ? ` · heuristic quality ${path.path_score.toFixed(2)}` : ""}
                  </span>
                </summary>
                <PathChain path={path} />
              </details>
            </li>
          );
        })}
      </ol>
      <p className="section-note is-caution">Graph connectivity is not evidence of efficacy. A route shows that entities and relations exist in PrimeKG, not that the drug treats the disease. The quality value is a heuristic, not a probability.</p>
    </>
  );
}

function Genes({ result, sort, onSort, onOpenTarget }: { result: DiseaseBiologyResponse; sort: SortKey; onSort: (key: SortKey) => void; onOpenTarget: (gene: string) => void }) {
  const { module, resolved_from: resolvedFrom } = result;
  const targets = [...(module.targets ?? [])].sort((a, b) => {
    const left = sort === "genetic" ? (a.genetic_association_score ?? -1) : a.overall_score;
    const right = sort === "genetic" ? (b.genetic_association_score ?? -1) : b.overall_score;
    return right - left;
  });

  return (
    <>
      <p className="provenance-line">
        Resolved to <strong>{module.disease_name}</strong> <span className="mono">{module.disease_id}</span>
        {resolvedFrom && resolvedFrom.length > 1 ? `. ${resolvedFrom.length - 1} other candidate matches were considered.` : "."} {freshness(module.retrieved_at)}.
      </p>
      {targets.length === 0 ? (
        <Notice title="No gene associations for this exact term">Open Targets usually records evidence for narrow or rare subtypes on a broader parent disease. Try a more general name.</Notice>
      ) : (
        <>
          <div className="table-tools">
            <p className="table-note">
              Top {targets.length} of {module.total_associated_targets.toLocaleString()} associated genes. Both bars run from 0 to 1 as reported by Open Targets.
            </p>
            <div className="segmented" role="group" aria-label="Sort genes by">
              <button type="button" aria-pressed={sort === "overall"} onClick={() => onSort("overall")}>
                Overall score
              </button>
              <button type="button" aria-pressed={sort === "genetic"} onClick={() => onSort("genetic")}>
                Genetic evidence
              </button>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <caption className="visually-hidden">Top genes associated with {module.disease_name}</caption>
              <thead>
                <tr>
                  <th scope="col" className="col-rank">
                    #
                  </th>
                  <th scope="col">Gene</th>
                  <th scope="col">Overall score</th>
                  <th scope="col">Genetic evidence</th>
                  <th scope="col">Pathways</th>
                </tr>
              </thead>
              <tbody>
                {targets.map((target, index) => (
                  <GeneRow key={target.ensembl_id} target={target} index={index} onOpenTarget={onOpenTarget} />
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {module.total_associated_targets > targets.length && <AllGenes diseaseId={module.disease_id} diseaseName={module.disease_name} total={module.total_associated_targets} onOpenTarget={onOpenTarget} />}
    </>
  );
}

function GeneRow({ target, index, onOpenTarget }: { target: TargetAssociation; index: number; onOpenTarget: (gene: string) => void }) {
  const genetic = target.genetic_association_score;
  const pathways = target.pathways ?? [];
  return (
    <tr>
      <td className="mono col-rank">{index + 1}</td>
      <th scope="row" className="cell-candidate">
        <button type="button" className="row-select" onClick={() => onOpenTarget(target.approved_symbol)} title={`Open target scorecard for ${target.approved_symbol}`}>
          {target.approved_symbol}
        </button>
        <span className="cell-id">{target.approved_name}</span>
      </th>
      <td>
        <span className="cell-bar">
          <ScoreBar value={target.overall_score} max={1} label={`${target.approved_symbol} overall score ${fixed(target.overall_score)}`} tone="ink" />
          <span className="mono">{fixed(target.overall_score, 2)}</span>
        </span>
      </td>
      <td>
        {genetic !== null && genetic !== undefined ? (
          <span className="cell-bar">
            <ScoreBar value={genetic} max={1} label={`${target.approved_symbol} genetic association ${fixed(genetic)}`} />
            <span className="mono">{fixed(genetic, 2)}</span>
          </span>
        ) : (
          <span className="muted">No genetic score</span>
        )}
      </td>
      <td className="cell-pathways">
        {pathways.length > 0 ? (
          <details>
            <summary>{pathways.length} Reactome</summary>
            <ul className="plain-list">
              {pathways.slice(0, 12).map((pathway) => (
                <li key={pathway.pathway_id}>{pathway.pathway}</li>
              ))}
            </ul>
          </details>
        ) : (
          <span className="muted">None reported</span>
        )}
      </td>
    </tr>
  );
}
