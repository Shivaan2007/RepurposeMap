import type { EvidenceMeta, RankingResponse, SelectedCandidate } from "../../lib/types.js";
import { freshness, snapshotDate } from "../../lib/evidenceModel.js";

/** One quiet line that answers: which disease, which candidate, which ranking, how fresh is the model result, how fresh is the live evidence. */
export function ContextBar({
  disease,
  ranking,
  selected,
  evidence,
  onClear,
  onMenu,
}: {
  disease: string;
  ranking: RankingResponse | null;
  selected: SelectedCandidate | null;
  evidence: EvidenceMeta | null;
  onClear: () => void;
  onMenu: () => void;
}) {
  const ready = ranking && ranking.model_status !== "not_available";
  const method = ready ? (ranking.ranking_method ?? "method not recorded") : null;
  const snapshot = ready ? snapshotDate(ranking.generated_at) : null;
  const live = evidence ? freshness(evidence.retrievedAt) : null;

  return (
    <div className="ctxbar" role="region" aria-label="Current research context">
      <button type="button" className="menu-button" aria-controls="sidebar" onClick={onMenu}>
        Menu
      </button>
      <dl className="ctx-items">
        <div className="ctx-item">
          <dt>Disease</dt>
          <dd className="ctx-strong">{disease || "None selected"}</dd>
        </div>
        <div className="ctx-item">
          <dt>Candidate</dt>
          <dd className="ctx-strong">
            {selected ? (
              <>
                <span className="mono">#{selected.rank}</span> {selected.drugName}
                <button type="button" className="text-button ctx-clear" onClick={onClear} aria-label={`Clear selected candidate ${selected.drugName}`}>
                  Clear
                </button>
              </>
            ) : (
              <span className="ctx-quiet">None selected</span>
            )}
          </dd>
        </div>
        <div className="ctx-item">
          <dt>Ranking</dt>
          <dd>
            {ready ? (
              <>
                <span className="mono">{method}</span> · serving: precomputed ranking{snapshot ? ` · snapshot ${snapshot}` : ""}
              </>
            ) : (
              <span className="ctx-quiet">{disease ? "No ranking for this disease" : "Not loaded"}</span>
            )}
          </dd>
        </div>
        <div className="ctx-item">
          <dt>Live evidence</dt>
          <dd>{live ?? <span className="ctx-quiet">Not looked up yet</span>}</dd>
        </div>
      </dl>
    </div>
  );
}
