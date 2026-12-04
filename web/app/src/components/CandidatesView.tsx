import { useState } from "react";
import type { components } from "@repurposemap/api-client";

import { track } from "../lib/analytics.js";
import { fixed } from "../lib/format.js";
import { Chip, Notice, ScoreBar, Skeleton, ViewHeader } from "./ui.js";

type RankingResponse = components["schemas"]["RankingResponse"];
type CandidateDrug = components["schemas"]["CandidateDrug"];

export type QueryState =
  | { phase: "idle" }
  | { phase: "loading" }
  | { phase: "error"; message: string }
  | { phase: "done"; result: RankingResponse };

export interface Pin {
  drugId: string;
  drugName: string;
  rank: number | null;
  score: number | null;
}

interface CandidatesViewProps {
  disease: string;
  state: QueryState;
  pins: Pin[];
  maxPins: number;
  onTogglePin: (pin: Pin) => void;
  onEvidence: (drugName: string) => void;
  onNotebook: (drugName: string) => "added" | "exists";
  inNotebook: (drugName: string) => boolean;
}

function primaryScore(candidate: CandidateDrug): { method: string; value: number } | null {
  const first = (candidate.scores ?? [])[0];
  return first ? { method: first.method, value: first.value } : null;
}

export function CandidatesView({ disease, state, pins, maxPins, onTogglePin, onEvidence, onNotebook, inNotebook }: CandidatesViewProps) {
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <div className="view">
      <ViewHeader
        title={disease ? `Candidates for ${disease}` : "Candidates"}
        lede="Existing drugs ranked by the final R-GCN for this disease. Each is a research hypothesis, not a recommendation."
      />
      <div aria-live="polite">
        {state.phase === "idle" && <IdleGuide />}
        {state.phase === "loading" && <Skeleton rows={7} label="Loading the ranking" />}
        {state.phase === "error" && <Notice tone="bad">{state.message}</Notice>}
        {state.phase === "done" && (
          <Ranking
            result={state.result}
            pins={pins}
            maxPins={maxPins}
            openId={openId}
            onOpen={(id) => {
              track("candidate_opened");
              setOpenId((current) => (current === id ? null : id));
            }}
            onTogglePin={onTogglePin}
            onEvidence={onEvidence}
            onNotebook={onNotebook}
            inNotebook={inNotebook}
          />
        )}
      </div>
    </div>
  );
}

function IdleGuide() {
  return (
    <div className="guide">
      <p className="guide-lead">Pick a disease on the left to see its ranked candidates.</p>
      <ol className="guide-steps">
        <li>
          <strong>Rank.</strong> The R-GCN scores all 7,957 drugs in PrimeKG for a disease. The top ten are precomputed for the diseases listed on the left.
        </li>
        <li>
          <strong>Inspect.</strong> Open a candidate, then send it to the evidence lookup, pin it for comparison, or save it to your notebook.
        </li>
        <li>
          <strong>Check the biology.</strong> Look at the genes behind the disease, then open a gene's target scorecard.
        </li>
      </ol>
    </div>
  );
}

function Ranking({
  result,
  pins,
  maxPins,
  openId,
  onOpen,
  onTogglePin,
  onEvidence,
  onNotebook,
  inNotebook,
}: {
  result: RankingResponse;
  pins: Pin[];
  maxPins: number;
  openId: string | null;
  onOpen: (id: string) => void;
  onTogglePin: (pin: Pin) => void;
  onEvidence: (drugName: string) => void;
  onNotebook: (drugName: string) => "added" | "exists";
  inNotebook: (drugName: string) => boolean;
}) {
  if (result.model_status === "not_available") {
    return (
      <div className="empty">
        <p className="empty-title">Ranked candidates are not available for this disease in the current deployed dataset.</p>
        <p>
          Rankings here are precomputed offline by the final R-GCN for a small set of diseases, listed on the left. No ranking has been exported for
          this one, and rankings for other diseases are not computed live. This page never substitutes a mock or random ranking.
        </p>
        <p>
          You can still use <strong>Biology</strong>, <strong>Targets</strong> and <strong>Evidence</strong>, which query live sources and do not depend
          on the ranking.
        </p>
      </div>
    );
  }

  const candidates = result.candidates ?? [];
  if (candidates.length === 0) {
    return <Notice>No candidates were found for this query.</Notice>;
  }

  const scores = candidates.map((candidate) => primaryScore(candidate)?.value ?? 0);
  const max = Math.max(...scores, 0);

  return (
    <>
      {result.serving_mode === "precomputed" && (
        <p className="provenance">
          <strong>Precomputed ranking.</strong> Method: {result.ranking_method ?? "unknown"}. Candidate universe: {result.candidate_universe ?? "unspecified"}.
          Generated {result.generated_at ?? "unknown"}. Not a live model inference result.
        </p>
      )}
      <p className="axis-note">Bars start at zero. Scores are raw model scores, not probabilities, and only compare within this list.</p>
      <ol className="rank-list">
        {candidates.map((candidate, index) => {
          const score = primaryScore(candidate);
          const open = openId === candidate.drug_id;
          const pinned = pins.some((pin) => pin.drugId === candidate.drug_id);
          const pin: Pin = { drugId: candidate.drug_id, drugName: candidate.drug_name, rank: index + 1, score: score?.value ?? null };
          return (
            <li key={candidate.drug_id} className={`rank-item${open ? " is-open" : ""}`} style={{ ["--i" as string]: index }}>
              <button
                type="button"
                className="rank-row"
                aria-expanded={open}
                aria-controls={`detail-${candidate.drug_id}`}
                onClick={() => onOpen(candidate.drug_id)}
              >
                <span className="rank-num">{index + 1}</span>
                <span className="rank-name">
                  {candidate.drug_name}
                  {pinned ? <Chip tone="signal">pinned</Chip> : null}
                </span>
                <ScoreBar value={score?.value ?? 0} max={max} label={`${candidate.drug_name}: raw score ${fixed(score?.value)}`} />
                <span className="rank-score">{fixed(score?.value)}</span>
              </button>
              {open && (
                <div className="rank-detail" id={`detail-${candidate.drug_id}`}>
                  <CandidateDetail candidate={candidate} rank={index + 1} total={candidates.length} />
                  <div className="actions">
                    <button type="button" className="btn btn-primary" onClick={() => onEvidence(candidate.drug_name)}>
                      Look up evidence
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => onTogglePin(pin)}
                      disabled={!pinned && pins.length >= maxPins}
                      title={!pinned && pins.length >= maxPins ? `You can compare up to ${maxPins} candidates` : undefined}
                    >
                      {pinned ? "Unpin" : "Pin to compare"}
                    </button>
                    <button type="button" className="btn" onClick={() => onNotebook(candidate.drug_name)} disabled={inNotebook(candidate.drug_name)}>
                      {inNotebook(candidate.drug_name) ? "In notebook" : "Save to notebook"}
                    </button>
                  </div>
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </>
  );
}

function CandidateDetail({ candidate, rank, total }: { candidate: CandidateDrug; rank: number; total: number }) {
  const evidence = candidate.evidence ?? [];
  const paths = candidate.explanation_paths ?? [];
  const flags = candidate.safety_flags ?? [];
  const score = primaryScore(candidate);
  const nothingRecorded = evidence.length === 0 && paths.length === 0 && flags.length === 0;

  return (
    <div className="detail-body">
      <dl className="facts">
        <div>
          <dt>Position</dt>
          <dd>
            #{rank} of the top {total}
          </dd>
        </div>
        <div>
          <dt>Raw model score</dt>
          <dd className="mono">{fixed(score?.value)}</dd>
        </div>
        <div>
          <dt>PrimeKG drug ID</dt>
          <dd className="mono">{candidate.drug_id}</dd>
        </div>
      </dl>

      {nothingRecorded ? (
        <p className="detail-note">
          This ranking was exported with scores only. No graph evidence, explanation paths or safety flags are recorded for this drug. Use{" "}
          <strong>Look up evidence</strong> for live papers, trials and label warnings.
        </p>
      ) : (
        <>
          {evidence.length > 0 && (
            <section>
              <h4>Graph evidence</h4>
              <ul className="plain-list">
                {evidence.map((item, index) => (
                  <li key={index}>
                    {item.source_node_type} <span className="rel">{item.display_relation}</span> {item.target_node_type}
                  </li>
                ))}
              </ul>
            </section>
          )}
          {paths.length > 0 && (
            <section>
              <h4>Explanation paths</h4>
              {paths.slice(0, 4).map((path, index) => {
                const steps = (path.steps ?? []).slice(0, 4);
                return (
                  <ol key={index} className="path">
                    <li>{steps[0] ? `${steps[0].source_name} (${steps[0].source_type})` : null}</li>
                    {steps.map((step, stepIndex) => (
                      <li key={stepIndex}>
                        <span className="rel">{step.display_relation ?? step.relation}</span> {step.target_name} ({step.target_type})
                      </li>
                    ))}
                    {path.path_score != null ? <li className="path-score">path quality score (heuristic, not a probability): {path.path_score.toFixed(3)}</li> : null}
                  </ol>
                );
              })}
              <p className="detail-note">
                Graph connectivity is not evidence of efficacy. A path shows that these entities and relations exist in PrimeKG, not that the drug treats
                the disease.
              </p>
            </section>
          )}
          {flags.length > 0 && (
            <section>
              <h4>Safety flags</h4>
              <ul className="plain-list">
                {flags.map((flag) => (
                  <li key={flag.code} className={`severity-${flag.severity}`}>
                    {flag.description}
                  </li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}
    </div>
  );
}
