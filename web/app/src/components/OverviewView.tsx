import { useEffect } from "react";
import type { components } from "@repurposemap/api-client";
import { RepurposeMapApiError } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import type { View } from "../hooks/useHashView.js";
import { fixed } from "../lib/format.js";
import { suggest } from "../lib/suggest.js";
import type { QueryState } from "./CandidatesView.js";
import { SearchBox } from "./SearchBox.js";
import { Notice, ScoreBar, Skeleton } from "./ui.js";

type DiseaseBiologyResponse = components["schemas"]["DiseaseBiologyResponse"];

function biologyError(error: unknown): string {
  if (error instanceof RepurposeMapApiError && error.status === 404) {
    return "The gene database did not recognise this name. Try a more common name for the condition.";
  }
  return "Could not reach the gene database. The server may still be waking up; try again in a minute.";
}

/** One page for one disease: the drug ranking if there is one, and the biology either way. */
export function OverviewView({
  disease,
  state,
  rankedNames,
  busy,
  onSearch,
  onView,
  onEvidence,
  onOpenTarget,
  onBrief,
}: {
  disease: string;
  state: QueryState;
  rankedNames: string[];
  busy: boolean;
  onSearch: (name: string) => void;
  onView: (view: View) => void;
  onEvidence: (drug: string) => void;
  onOpenTarget: (gene: string) => void;
  onBrief: () => void;
}) {
  const biology = useLookup<DiseaseBiologyResponse>("biology");

  useEffect(() => {
    const name = disease.trim();
    if (name.length === 0) return;
    if (biology.key !== name.toLowerCase()) {
      void biology.run(name.toLowerCase(), () => apiClient.lookupDiseaseBiology({ disease_name: name, max_targets: 10 }), biologyError);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [disease]);

  if (disease.trim().length === 0) {
    return (
      <div className="view">
        <header className="view-header">
          <div>
            <h2>Overview</h2>
            <p className="lede">Search a disease to see everything we have on it in one place.</p>
          </div>
        </header>
        <SearchBox options={rankedNames} onSearch={onSearch} large />
      </div>
    );
  }

  return (
    <div className="view">
      <header className="view-header">
        <div>
          <h2>{disease}</h2>
          <p className="lede">Everything we have for this disease on one page. Each part says where it comes from.</p>
        </div>
        <button type="button" className="btn" onClick={onBrief} title="Ranking, compared candidates, your notes and provenance, as one Markdown file">
          Download research brief
        </button>
      </header>
      <SearchBox initial={disease} options={rankedNames} busy={busy} onSearch={onSearch} />

      <section className="ov-panel" aria-labelledby="ov-drugs">
        <h3 id="ov-drugs">Existing drugs a model ranked for this disease</h3>
        <Drugs state={state} disease={disease} rankedNames={rankedNames} onSearch={onSearch} onView={onView} onEvidence={onEvidence} />
      </section>

      <section className="ov-panel" aria-labelledby="ov-bio">
        <h3 id="ov-bio">Genes linked to this disease</h3>
        <Biology state={biology.state} onView={onView} onOpenTarget={onOpenTarget} />
      </section>

      <section className="ov-panel ov-how" aria-labelledby="ov-read">
        <h3 id="ov-read">How to read this page</h3>
        <ul>
          <li>A drug's position is a model's guess based on what is already known about similar drugs and diseases. It is a starting point for researchers, not a result.</li>
          <li>A gene being "linked" to a disease is a statistical association. It does not prove the gene causes the disease.</li>
          <li>Open a drug to check live papers, trials and label warnings before drawing any conclusion.</li>
        </ul>
      </section>
    </div>
  );
}

function Drugs({
  state,
  disease,
  rankedNames,
  onSearch,
  onView,
  onEvidence,
}: {
  state: QueryState;
  disease: string;
  rankedNames: string[];
  onSearch: (name: string) => void;
  onView: (view: View) => void;
  onEvidence: (drug: string) => void;
}) {
  if (state.phase === "idle" || state.phase === "loading") return <Skeleton rows={5} label="Loading the drug ranking" />;
  if (state.phase === "error") {
    return <Notice tone="bad">{state.message} The server may still be waking up; try again in a minute.</Notice>;
  }

  const result = state.result;
  const candidates = result.candidates ?? [];

  if (result.model_status === "not_available" || candidates.length === 0) {
    const near = suggest(disease, rankedNames);
    return (
      <div className="ov-empty">
        <p className="ov-empty-title">We have not ranked drugs for "{disease}" yet.</p>
        <p>
          The model's rankings are prepared in advance, one disease at a time, and only {rankedNames.length} are ready. We do not guess or make one up on
          the spot. The gene information below is live and works for most diseases.
        </p>
        {near.length > 0 && (
          <p>
            Did you mean:{" "}
            {near.map((name) => (
              <button key={name} type="button" className="disease-chip" onClick={() => onSearch(name)}>
                {name}
              </button>
            ))}
          </p>
        )}
        {rankedNames.length > 0 && (
          <div className="try">
            <span className="try-label">Diseases that do have a ranking:</span>
            <div className="chip-set">
              {rankedNames.map((name) => (
                <button key={name} type="button" className="disease-chip" onClick={() => onSearch(name)}>
                  {name}
                </button>
              ))}
            </div>
          </div>
        )}
        <p>
          Know a drug you want to check for this disease?{" "}
          <button type="button" className="link" onClick={() => onEvidence("")}>
            Look up papers, trials and label warnings for a drug.
          </button>
        </p>
      </div>
    );
  }

  const top = candidates.slice(0, 5);
  const scores = top.map((candidate) => (candidate.scores ?? [])[0]?.value ?? 0);
  const max = Math.max(...scores, 0);
  return (
    <>
      <ol className="ov-list">
        {top.map((candidate, index) => {
          const value = scores[index] ?? 0;
          return (
            <li key={candidate.drug_id}>
              <span className="ov-rank">{index + 1}</span>
              <span className="ov-name">{candidate.drug_name}</span>
              <ScoreBar value={value} max={max} label={`${candidate.drug_name}: model score ${fixed(value)}`} />
              <button type="button" className="btn btn-small" onClick={() => onEvidence(candidate.drug_name)}>
                Check evidence
              </button>
            </li>
          );
        })}
      </ol>
      <p className="axis-note">
        Showing the top {top.length} of {candidates.length}. Bars start at zero and the scores are the model's own numbers, not chances of working. This is a
        precomputed ranking, not a live prediction.
      </p>
      <p>
        <button type="button" className="link" onClick={() => onView("candidates")}>
          See all {candidates.length} with details and compare them
        </button>
      </p>
    </>
  );
}

function Biology({ state, onView, onOpenTarget }: { state: ReturnType<typeof useLookup<DiseaseBiologyResponse>>["state"]; onView: (view: View) => void; onOpenTarget: (gene: string) => void }) {
  if (state.phase === "idle" || state.phase === "loading") return <Skeleton rows={5} label="Loading gene associations" />;
  if (state.phase === "error") return <Notice tone="bad">{state.message}</Notice>;

  const { module } = state.result;
  const genes = [...(module.targets ?? [])].sort((a, b) => b.overall_score - a.overall_score).slice(0, 5);

  if (genes.length === 0) {
    return (
      <Notice>
        The gene database lists no genes for this exact name ("{module.disease_name}"). For narrow or rare conditions it usually records them under a broader
        disease, so try a more general name.
      </Notice>
    );
  }

  return (
    <>
      <p className="prose">
        Matched to <strong>{module.disease_name}</strong>. {module.total_associated_targets.toLocaleString()} genes are linked to it; these are the top {genes.length}.
      </p>
      <ol className="ov-list">
        {genes.map((gene, index) => (
          <li key={gene.ensembl_id}>
            <span className="ov-rank">{index + 1}</span>
            <span className="ov-name">
              <span className="mono">{gene.approved_symbol}</span> <span className="muted">{gene.approved_name}</span>
            </span>
            <ScoreBar value={gene.overall_score} max={1} tone="ink" label={`${gene.approved_symbol}: association score ${fixed(gene.overall_score, 2)} out of 1`} />
            <button type="button" className="btn btn-small" onClick={() => onOpenTarget(gene.approved_symbol)}>
              Is it druggable?
            </button>
          </li>
        ))}
      </ol>
      <p className="axis-note">Bars run from 0 to 1, as scored by Open Targets.</p>
      <p>
        <button type="button" className="link" onClick={() => onView("biology")}>
          See more genes and pathways
        </button>
      </p>
    </>
  );
}
