import type { components } from "@repurposemap/api-client";

import { associatedTargets, openTargetsDiseaseUrl, openTargetsDrugUrl, stageLabel, stageSummary, stageTone } from "../lib/candidateContext.js";
import { freshness } from "../lib/evidenceModel.js";
import { fixed } from "../lib/format.js";
import type { LookupState } from "../hooks/useLookup.js";
import { Flag } from "./ui.js";

export type CandidateContextResponse = components["schemas"]["CandidateContextResponse"];
export type CandidateDiseaseContext = components["schemas"]["CandidateDiseaseContext"];
export type CandidateContextState = LookupState<CandidateContextResponse>;

const CELL_TARGETS = 2;

/** The clinical stage flag: what Open Targets records for this drug and this disease. */
export function StageFlag({ context }: { context: CandidateDiseaseContext }) {
  if (!context.chembl_id) return <span className="muted">Not in Open Targets</span>;
  if (!context.clinical_stage) return <span className="muted">No clinical record</span>;
  return (
    <Flag tone={stageTone(context.clinical_stage)} title={`Open Targets' highest clinical stage for ${context.drug_name} in this disease`}>
      {stageLabel(context.clinical_stage)}
    </Flag>
  );
}

/** Compact, table-cell view: the stage, then which of the drug's targets Open Targets ties to the disease. */
export function CandidateContextCell({ context }: { context: CandidateDiseaseContext | null }) {
  if (!context) return <span className="muted">Not looked up</span>;
  const { associated, other } = associatedTargets(context.targets);
  return (
    <div className="ot-cell">
      <StageFlag context={context} />
      {context.chembl_id && (
        <span className="ot-targets">
          {associated.length > 0 ? (
            <>
              Acts on{" "}
              {associated.slice(0, CELL_TARGETS).map((target, index) => (
                <span key={target.ensembl_id}>
                  {index > 0 ? ", " : ""}
                  <span className="mono">{target.approved_symbol}</span> <span className="muted">({fixed(target.disease_association_score, 2)})</span>
                </span>
              ))}
              {associated.length > CELL_TARGETS ? <span className="muted"> +{associated.length - CELL_TARGETS} more</span> : null}
            </>
          ) : other.length > 0 ? (
            <span className="muted">No target linked to this disease</span>
          ) : (
            <span className="muted">No mechanism recorded</span>
          )}
        </span>
      )}
    </div>
  );
}

/** The citation line for the whole list: which Open Targets disease, when, and what the numbers mean. */
export function CandidateContextSource({ state, disease }: { state: CandidateContextState; disease: string }) {
  if (state.phase === "loading") return <p className="table-note">Loading disease context from Open Targets...</p>;
  if (state.phase === "error") return <p className="table-note is-caution">{state.message}</p>;
  if (state.phase !== "done") return null;
  const context = state.result.context;
  const renamed = context.disease_name.trim().toLowerCase() !== disease.trim().toLowerCase();
  const when = freshness(context.retrieved_at);
  return (
    <p className="table-note ot-source">
      Disease context:{" "}
      <a href="https://platform.opentargets.org/" target="_blank" rel="noreferrer">
        Open Targets Platform
      </a>
      , for{" "}
      <a href={openTargetsDiseaseUrl(context.disease_id)} target="_blank" rel="noreferrer">
        {context.disease_name}
      </a>{" "}
      <span className="mono">({context.disease_id})</span>
      {renamed ? `, the closest Open Targets match for "${disease}"` : ""}
      {when ? `. ${when}` : ""}. Stage is Open Targets' highest clinical stage for that drug and this disease ({context.total_clinical_candidates.toLocaleString()} drugs have one). Numbers in brackets are Open Targets' 0 to 1 association scores between the drug's target and the disease. Drugs are matched by exact name.
    </p>
  );
}

/** Fuller view for the side pane: every target with its mechanism, and a link to the drug's Open Targets page. */
export function CandidateContextDetail({ state, context, disease }: { state: CandidateContextState; context: CandidateDiseaseContext | null; disease: string }) {
  if (state.phase === "loading") return <p className="pane-note">Loading from Open Targets...</p>;
  if (state.phase === "error") return <p className="pane-note is-caution">Open Targets context could not be loaded.</p>;
  if (state.phase !== "done" || !context) return <p className="pane-note">Not looked up for this candidate.</p>;
  const set = state.result.context;
  const { associated, other } = associatedTargets(context.targets);
  return (
    <>
      <p className="pane-note ot-stage">
        {context.chembl_id && context.clinical_stage ? (
          <>
            <Flag tone={stageTone(context.clinical_stage)}>{stageLabel(context.clinical_stage)}</Flag>
            <span>for {set.disease_name || disease}, by Open Targets' clinical records</span>
          </>
        ) : (
          <span>{stageSummary(context).replace("this disease", set.disease_name || disease)}</span>
        )}
      </p>
      {context.chembl_id && (associated.length > 0 || other.length > 0) && (
        <ul className="ot-target-list">
          {[...associated, ...other].map((target) => (
            <li key={target.ensembl_id}>
              <span className="mono">{target.approved_symbol}</span>{" "}
              {typeof target.disease_association_score === "number" ? (
                <span>association {fixed(target.disease_association_score, 2)}</span>
              ) : (
                <span className="muted">not linked to this disease</span>
              )}
              <span className="ot-moa muted">{target.mechanism_of_action}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="pane-note">
        Source:{" "}
        {context.chembl_id ? (
          <a href={openTargetsDrugUrl(context.chembl_id)} target="_blank" rel="noreferrer">
            Open Targets, {context.chembl_id}
          </a>
        ) : (
          <a href={openTargetsDiseaseUrl(set.disease_id)} target="_blank" rel="noreferrer">
            Open Targets
          </a>
        )}
        {freshness(set.retrieved_at) ? `. ${freshness(set.retrieved_at)}` : ""}
      </p>
    </>
  );
}
