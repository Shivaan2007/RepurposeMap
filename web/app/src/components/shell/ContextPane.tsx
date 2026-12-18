import type { Pin, CandidateDrug, EvidenceMeta, SelectedCandidate } from "../../lib/types.js";
import { evidenceKey } from "../../lib/types.js";
import { fixed } from "../../lib/format.js";
import { freshness } from "../../lib/evidenceModel.js";
import { intermediates } from "../../lib/pathModel.js";
import type { View } from "../../hooks/useHashView.js";
import { ScoreBar } from "../ui.js";
import { CandidateContextDetail } from "../CandidateContext.js";
import type { CandidateContextState, CandidateDiseaseContext } from "../CandidateContext.js";

/** Candidate summary that stays beside the work. Rendered only when a candidate is selected. */
export function ContextPane({
  selected,
  candidate,
  maxScore,
  total,
  disease,
  evidence,
  contextState,
  openTargets,
  pinned,
  pinsFull,
  inNotebook,
  onEvidence,
  onTogglePin,
  onNotebook,
  onOpenTarget,
  onView,
}: {
  selected: SelectedCandidate;
  candidate: CandidateDrug | null;
  maxScore: number;
  total: number;
  disease: string;
  evidence: EvidenceMeta | null;
  contextState: CandidateContextState;
  openTargets: CandidateDiseaseContext | null;
  pinned: boolean;
  pinsFull: boolean;
  inNotebook: boolean;
  onEvidence: () => void;
  onTogglePin: (pin: Pin) => void;
  onNotebook: () => void;
  onOpenTarget: (gene: string) => void;
  onView: (view: View) => void;
}) {
  const paths = candidate?.explanation_paths ?? [];
  const genes = intermediates(paths).filter((node) => node.type.toLowerCase().includes("gene"));
  const evidenceHere = evidence && evidenceKey(evidence.drug, evidence.disease) === evidenceKey(selected.drugName, disease) ? evidence : null;
  const pin: Pin = { drugId: selected.drugId, drugName: selected.drugName, rank: selected.rank, score: selected.score };

  return (
    <aside className="pane" aria-label={`Candidate context: ${selected.drugName}`}>
      <p className="eyebrow">Selected candidate</p>
      <h2 className="pane-title">{selected.drugName}</h2>
      <p className="pane-sub">
        Rank <span className="mono">#{selected.rank}</span> of the top {total} for {disease}
      </p>

      <dl className="pane-facts">
        <div>
          <dt>Raw model score</dt>
          <dd>
            <span className="cell-bar">
              <ScoreBar value={selected.score ?? 0} max={maxScore} label={`${selected.drugName}: raw score ${fixed(selected.score)}`} />
              <span className="mono">{fixed(selected.score)}</span>
            </span>
          </dd>
        </div>
        <div>
          <dt>Explanation paths</dt>
          <dd>
            {selected.pathCount > 0 ? (
              <button type="button" className="text-button" onClick={() => onView("biology")}>
                {selected.pathCount} in the graph
              </button>
            ) : (
              <span className="muted">None recorded</span>
            )}
          </dd>
        </div>
        <div>
          <dt>Drug ID</dt>
          <dd className="mono">{selected.drugId}</dd>
        </div>
      </dl>

      {genes.length > 0 && (
        <section className="pane-section">
          <h3 className="pane-heading">Genes on its paths</h3>
          <ul className="pill-row">
            {genes.slice(0, 8).map((gene) => (
              <li key={gene.id}>
                <button type="button" className="entity-link" onClick={() => onOpenTarget(gene.name)} title={`Open target scorecard for ${gene.name}`}>
                  {gene.name}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="pane-section">
        <h3 className="pane-heading">Disease context (Open Targets)</h3>
        <CandidateContextDetail state={contextState} context={openTargets} disease={disease} />
      </section>

      <section className="pane-section">
        <h3 className="pane-heading">Live evidence</h3>
        {evidenceHere ? (
          <>
            <ul className="pane-counts">
              <li>
                <span className="mono">{evidenceHere.pubmed}</span> papers
              </li>
              <li>
                <span className="mono">{evidenceHere.trials}</span> trials
              </li>
              <li>
                <span className="mono">{evidenceHere.labels}</span> label records
                {evidenceHere.boxed > 0 ? <span className="flag flag-danger">{evidenceHere.boxed} boxed</span> : null}
              </li>
            </ul>
            {evidenceHere.failed.length > 0 ? <p className="pane-note is-caution">Some sources did not answer, so counts may be incomplete.</p> : null}
            <p className="pane-note">{freshness(evidenceHere.retrievedAt) ?? "Retrieval time not recorded"}</p>
          </>
        ) : (
          <p className="pane-note">Not looked up yet for this candidate.</p>
        )}
      </section>

      <div className="pane-actions">
        <button type="button" className="button button-primary" onClick={onEvidence}>
          {evidenceHere ? "Open evidence" : "Look up evidence"}
        </button>
        <button type="button" className="button" onClick={() => onTogglePin(pin)} disabled={!pinned && pinsFull} title={!pinned && pinsFull ? "You can compare up to 4 candidates" : undefined}>
          {pinned ? "Remove from compare" : "Add to compare"}
        </button>
        <button type="button" className="button" onClick={onNotebook} disabled={inNotebook}>
          {inNotebook ? "In notebook" : "Save to notebook"}
        </button>
      </div>
      <p className="pane-foot">A rank is a model's ordering for expert review, not a recommendation.</p>
    </aside>
  );
}
