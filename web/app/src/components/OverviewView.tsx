import { useEffect } from "react";
import type { components } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import type { View } from "../hooks/useHashView.js";
import { fixed } from "../lib/format.js";
import { freshness, snapshotDate } from "../lib/evidenceModel.js";
import { scoreOf } from "../lib/types.js";
import type { EvidenceMeta, QueryState, SelectedCandidate } from "../lib/types.js";
import { BodySystemChips } from "./BodySystems.js";
import { EmptyState, Flag, PageHead, ScoreBar, Skeleton } from "./ui.js";

type DiseaseBiologyResponse = components["schemas"]["DiseaseBiologyResponse"];

interface OverviewProps {
  disease: string;
  state: QueryState;
  examples: string[];
  selected: SelectedCandidate | null;
  evidence: EvidenceMeta | null;
  onSearchOther: () => void;
  onDisease: (name: string) => void;
  onView: (view: View) => void;
  onSelectRank: (rank: number) => void;
  onOpenTarget: (gene: string) => void;
}

export function OverviewView({ disease, state, examples, selected, evidence, onSearchOther, onDisease, onView, onSelectRank, onOpenTarget }: OverviewProps) {
  const { state: biology, key, run } = useLookup<DiseaseBiologyResponse>("biology");

  useEffect(() => {
    const name = disease.trim();
    if (name && key !== name.toLowerCase()) void run(name.toLowerCase(), () => apiClient.lookupDiseaseBiology({ disease_name: name, max_targets: 10 }), () => "Gene associations could not be loaded.");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [disease]);

  if (!disease) {
    return (
      <div className="page">
        <PageHead eyebrow="Overview" title="Start with a disease" lede="Pick a disease to see its ranked drug candidates, the biology behind it, and live evidence, all in one workspace." />
        <EmptyState
          title="No disease selected"
          actions={
            <button type="button" className="button" onClick={onSearchOther}>
              Search another disease
            </button>
          }
        >
          <p>Try an example disease:</p>
          <ul className="example-row">
            {examples.map((name) => (
              <li key={name}>
                <button type="button" className="button button-primary" onClick={() => onDisease(name)}>
                  {name}
                </button>
              </li>
            ))}
          </ul>
        </EmptyState>
      </div>
    );
  }

  const ready = state.phase === "done" && state.result.model_status !== "not_available";
  const candidates = state.phase === "done" ? (state.result.candidates ?? []) : [];
  const withPaths = candidates.filter((candidate) => (candidate.explanation_paths ?? []).length > 0).length;
  const maxScore = Math.max(0, ...candidates.map((candidate) => scoreOf(candidate) ?? 0));

  return (
    <div className="page">
      <PageHead eyebrow="Overview" title={disease} lede="The state of this workspace: what the ranking offers, what the graph can explain, which evidence has been looked up, and where to go next." />

      <div className="overview-grid">
        <section className="panel" aria-labelledby="ov-rank">
          <h2 className="panel-title" id="ov-rank">
            Ranking
          </h2>
          {state.phase === "loading" && <Skeleton rows={5} label="Loading the ranking" />}
          {state.phase === "error" && <p className="is-danger-text">The ranking could not be loaded.</p>}
          {state.phase === "done" && !ready && (
            <>
              <p>
                <Flag tone="caution">No ranking</Flag>
              </p>
              <p className="muted">No precomputed ranking exists for this disease, and none is made up. Biology and evidence still work.</p>
            </>
          )}
          {ready && state.phase === "done" && (
            <>
              <p className="panel-facts">
                <Flag tone="ok">Ranking available</Flag>
                <span>{candidates.length} candidates</span>
                <span>{withPaths} with graph paths</span>
              </p>
              <p className="meta-text">
                <span className="mono">{state.result.ranking_method ?? "method not recorded"}</span> · serving: precomputed ranking{snapshotDate(state.result.generated_at) ? ` · snapshot ${snapshotDate(state.result.generated_at)}` : ""}.
              </p>
              <ol className="mini-table">
                {candidates.slice(0, 5).map((candidate, index) => (
                  <li key={candidate.drug_id}>
                    <button type="button" className="mini-row" onClick={() => onSelectRank(index + 1)} aria-pressed={selected?.drugId === candidate.drug_id}>
                      <span className="mono mini-rank">{index + 1}</span>
                      <span className="mini-name">{candidate.drug_name}</span>
                      <ScoreBar value={scoreOf(candidate) ?? 0} max={maxScore} label={`${candidate.drug_name}: raw score ${fixed(scoreOf(candidate))}`} />
                      <span className="mono mini-score">{fixed(scoreOf(candidate))}</span>
                    </button>
                  </li>
                ))}
              </ol>
              <button type="button" className="text-button" onClick={() => onView("candidates")}>
                See all {candidates.length} candidates
              </button>
            </>
          )}
        </section>

        <section className="panel" aria-labelledby="ov-bio">
          <h2 className="panel-title" id="ov-bio">
            Biology
          </h2>
          {biology.phase === "loading" && <Skeleton rows={5} label="Loading gene associations" />}
          {biology.phase === "error" && <p className="muted">{biology.message}</p>}
          {biology.phase === "done" && (
            <>
              <p className="panel-facts">
                <span>{biology.result.module.total_associated_targets.toLocaleString()} associated genes</span>
                <span className="meta-text">Open Targets, {freshness(biology.result.module.retrieved_at)}</span>
              </p>
              <BodySystemChips module={biology.result.module} />
              <ul className="mini-table">
                {(biology.result.module.targets ?? []).slice(0, 5).map((target) => (
                  <li key={target.ensembl_id}>
                    <button type="button" className="mini-row" onClick={() => onOpenTarget(target.approved_symbol)} title={`Open target scorecard for ${target.approved_symbol}`}>
                      <span className="mini-name mono">{target.approved_symbol}</span>
                      <ScoreBar value={target.overall_score} max={1} label={`${target.approved_symbol} overall score ${fixed(target.overall_score)}`} tone="ink" />
                      <span className="mono mini-score">{fixed(target.overall_score, 2)}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <button type="button" className="text-button" onClick={() => onView("biology")}>
                Open biology and all genes
              </button>
            </>
          )}
        </section>

        <section className="panel" aria-labelledby="ov-sel">
          <h2 className="panel-title" id="ov-sel">
            Selected candidate
          </h2>
          {selected ? (
            <>
              <p className="panel-big">
                <span className="mono">#{selected.rank}</span> {selected.drugName}
              </p>
              <p className="meta-text">{selected.pathCount > 0 ? `${selected.pathCount} graph paths to ${disease}` : "No explanation path recorded"}</p>
              <div className="panel-actions">
                <button type="button" className="button button-primary" onClick={() => onView("evidence")}>
                  Look up evidence
                </button>
                <button type="button" className="button" onClick={() => onView("biology")}>
                  See paths
                </button>
              </div>
            </>
          ) : (
            <p className="muted">{ready ? "Choose a candidate from the ranking to follow it through biology, evidence and comparison." : "Candidates appear here once a ranking is available."}</p>
          )}
        </section>

        <section className="panel" aria-labelledby="ov-evidence">
          <h2 className="panel-title" id="ov-evidence">
            Evidence sources
          </h2>
          {evidence ? (
            <>
              <p className="panel-big">{evidence.drug}</p>
              <ul className="pane-counts">
                <li>
                  <span className="mono">{evidence.pubmed}</span> papers
                </li>
                <li>
                  <span className="mono">{evidence.trials}</span> trials
                </li>
                <li>
                  <span className="mono">{evidence.labels}</span> labels
                </li>
              </ul>
              <p className="meta-text">{evidence.failed.length > 0 ? `${evidence.failed.length} source(s) did not answer. ` : ""}{freshness(evidence.retrievedAt)}</p>
            </>
          ) : (
            <p className="muted">PubMed, ClinicalTrials.gov, openFDA and DailyMed are queried live when you ask. Nothing has been looked up in this session.</p>
          )}
        </section>
      </div>
    </div>
  );
}
