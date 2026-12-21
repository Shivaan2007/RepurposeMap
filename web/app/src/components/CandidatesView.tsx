import { useMemo, useState } from "react";

import { fixed } from "../lib/format.js";
import { scoreOf } from "../lib/types.js";
import type { CandidateDrug, Pin, QueryState } from "../lib/types.js";
import type { View } from "../hooks/useHashView.js";
import { CandidateContextCell, CandidateContextSource } from "./CandidateContext.js";
import type { CandidateContextState, CandidateDiseaseContext } from "./CandidateContext.js";
import { EmptyState, Flag, Notice, PageHead, ScoreBar, Skeleton } from "./ui.js";

type SortKey = "rank" | "name";

interface CandidatesViewProps {
  disease: string;
  state: QueryState;
  selectedId: string | null;
  pins: Pin[];
  maxPins: number;
  onSelect: (candidate: CandidateDrug, rank: number) => void;
  contextState: CandidateContextState;
  contextOf: (drugName: string) => CandidateDiseaseContext | null;
  onTogglePin: (pin: Pin) => void;
  onEvidence: (drugName: string) => void;
  onView: (view: View) => void;
}

export function CandidatesView({ disease, state, selectedId, pins, maxPins, onSelect, contextState, contextOf, onTogglePin, onEvidence, onView }: CandidatesViewProps) {
  const [sort, setSort] = useState<SortKey>("rank");
  const [withPathsOnly, setWithPathsOnly] = useState(false);

  const maxScore = useMemo(
    () => (state.phase === "done" ? Math.max(0, ...(state.result.candidates ?? []).map((candidate) => scoreOf(candidate) ?? 0)) : 0),
    [state],
  );

  const rows = useMemo(() => {
    if (state.phase !== "done" || state.result.model_status === "not_available") return [];
    const all = (state.result.candidates ?? []).map((candidate, index) => ({ candidate, rank: index + 1 }));
    const filtered = withPathsOnly ? all.filter((row) => (row.candidate.explanation_paths ?? []).length > 0) : all;
    return sort === "name" ? [...filtered].sort((a, b) => a.candidate.drug_name.localeCompare(b.candidate.drug_name)) : filtered;
  }, [state, sort, withPathsOnly]);

  return (
    <div className="page">
      <PageHead
        eyebrow={disease ? `Candidates for ${disease}` : "Candidates"}
        title="Ranked drug candidates"
        lede="Existing drugs ordered by the R-GCN model's score for this disease. Each is a research hypothesis for expert review, not a recommendation."
      />
      <div aria-live="polite">
        {state.phase === "idle" && (
          <EmptyState title="Choose a disease to see its candidates">
            <p>Use the disease selector on the left. Diseases with a precomputed ranking are marked; any other disease still gives you biology, targets and evidence.</p>
          </EmptyState>
        )}
        {state.phase === "loading" && <Skeleton rows={8} label="Loading the ranking" />}
        {state.phase === "error" && (
          <Notice tone="danger" title="The ranking could not be loaded">
            {state.message} The ranking API may be waking up after a period of inactivity; try again in a minute.
          </Notice>
        )}
        {state.phase === "done" && state.result.model_status === "not_available" && (
          <EmptyState
            title="No precomputed ranking for this disease"
            actions={
              <>
                <button type="button" className="button button-primary" onClick={() => onView("biology")}>
                  Open biology
                </button>
                <button type="button" className="button" onClick={() => onView("evidence")}>
                  Open evidence
                </button>
              </>
            }
          >
            <p>
              Rankings are computed offline by the final R-GCN for a fixed set of diseases and served as saved files. None was exported for {disease || "this disease"}, and nothing is computed live, so no placeholder or random ranking is shown.
            </p>
            <p>Biology, Targets and Evidence query live sources and do not depend on a ranking.</p>
          </EmptyState>
        )}
        {state.phase === "done" && state.result.model_status !== "not_available" && (state.result.candidates ?? []).length === 0 && <Notice>No candidates were returned for this query.</Notice>}
        {state.phase === "done" && state.result.model_status !== "not_available" && (state.result.candidates ?? []).length > 0 && (
          <>
            <div className="table-tools">
              <label className="field-inline">
                <span>Sort by</span>
                <select value={sort} onChange={(event) => setSort(event.target.value as SortKey)}>
                  <option value="rank">Model rank</option>
                  <option value="name">Drug name A to Z</option>
                </select>
              </label>
              <label className="check">
                <input type="checkbox" checked={withPathsOnly} onChange={(event) => setWithPathsOnly(event.target.checked)} />
                <span>Only candidates with explanation paths</span>
              </label>
              <p className="table-note">Bars start at zero. Scores are raw model scores, not probabilities, and compare only within this list.</p>
            </div>
            <div className="table-wrap">
              <table className="data-table candidates-table">
                <caption className="visually-hidden">Top candidates for {disease}, ranked by model score</caption>
                <thead>
                  <tr>
                    <th scope="col" className="col-rank">
                      Rank
                    </th>
                    <th scope="col">Candidate</th>
                    <th scope="col" className="col-score">
                      Model score
                    </th>
                    <th scope="col">Explanation</th>
                    <th scope="col">Open Targets context</th>
                    <th scope="col" className="col-actions">
                      <span className="visually-hidden">Actions</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map(({ candidate, rank }) => {
                    const score = scoreOf(candidate);
                    const paths = (candidate.explanation_paths ?? []).length;
                    const selected = selectedId === candidate.drug_id;
                    const pinned = pins.some((pin) => pin.drugId === candidate.drug_id);
                    const pin: Pin = { drugId: candidate.drug_id, drugName: candidate.drug_name, rank, score };
                    return (
                      <tr key={candidate.drug_id} className={selected ? "is-selected" : undefined}>
                        <td className="mono col-rank">{rank}</td>
                        <th scope="row" className="cell-candidate">
                          <button type="button" className="row-select" aria-pressed={selected} onClick={() => onSelect(candidate, rank)}>
                            {candidate.drug_name}
                          </button>
                          <span className="cell-id mono">{candidate.drug_id}</span>
                        </th>
                        <td className="col-score">
                          <span className="cell-bar">
                            <ScoreBar value={score ?? 0} max={maxScore} label={`${candidate.drug_name}: raw score ${fixed(score)}`} />
                            <span className="mono">{fixed(score)}</span>
                          </span>
                        </td>
                        <td>{paths > 0 ? <Flag tone="neutral">{paths} graph {paths === 1 ? "path" : "paths"}</Flag> : <span className="muted">No path recorded</span>}</td>
                        <td className="col-context">
                          {contextState.phase === "loading" ? (
                            <span className="muted">Loading...</span>
                          ) : contextState.phase === "done" ? (
                            <CandidateContextCell context={contextOf(candidate.drug_name)} />
                          ) : (
                            <span className="muted">Unavailable</span>
                          )}
                        </td>
                        <td className="col-actions">
                          <div className="row-actions">
                            <button type="button" className="button button-small" onClick={() => onEvidence(candidate.drug_name)}>
                              Evidence
                            </button>
                            <button
                              type="button"
                              className="button button-small"
                              aria-pressed={pinned}
                              onClick={() => onTogglePin(pin)}
                              disabled={!pinned && pins.length >= maxPins}
                              title={!pinned && pins.length >= maxPins ? `You can compare up to ${maxPins} candidates` : undefined}
                            >
                              {pinned ? "In compare" : "Compare"}
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <CandidateContextSource state={contextState} disease={disease} />
            {rows.length === 0 && <Notice>No candidate in this list has an explanation path. Clear the filter to see all.</Notice>}
          </>
        )}
      </div>
    </div>
  );
}
