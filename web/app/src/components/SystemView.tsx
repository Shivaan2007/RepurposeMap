import type { ReactNode } from "react";

import { freshness, snapshotDate } from "../lib/evidenceModel.js";
import type { EvidenceMeta, RankingResponse, SystemInfoResponse } from "../lib/types.js";
import { Flag, Notice, PageHead, Section } from "./ui.js";

const NOT_RECORDED = <span className="muted">Not recorded in this artifact</span>;

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="kv-row">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

export function SystemView({
  systemInfo,
  error,
  waking,
  supportedCount,
  ranking,
  evidence,
}: {
  systemInfo: SystemInfoResponse | null;
  error: string | null;
  waking: boolean;
  supportedCount: number | null;
  ranking: RankingResponse | null;
  evidence: EvidenceMeta | null;
}) {
  const ready = ranking !== null && ranking.model_status !== "not_available";
  const live = systemInfo?.model.available ?? false;

  return (
    <div className="page">
      <PageHead eyebrow="System" title="Provenance and system status" lede="Where the numbers on every other page come from, and what is and is not recorded. Anything the artifacts do not record is shown as not recorded, never inferred." />

      {error && <Notice tone="danger" title="The API is unreachable">The status below could not be loaded. The server may be waking up after a period of inactivity; reload in a minute.</Notice>}
      {!error && !systemInfo && <Notice>{waking ? "The server is waking up. This can take up to a minute." : "Checking the API."}</Notice>}

      <div className="system-grid">
        <Section title="Connection" id="conn-heading">
          <dl className="kv">
            <Row label="API">
              <span className={`status-text ${error ? "is-danger" : systemInfo ? "is-ok" : "is-caution"}`}>
                <span className="status-dot" aria-hidden="true" />
                {error ? "Unreachable" : systemInfo ? `Connected (v${systemInfo.api_version})` : "Checking"}
              </span>
            </Row>
            <Row label="Serving mode">Precomputed rankings{live ? "; live inference on" : "; live inference off"}</Row>
            <Row label="Diseases with a ranking">{supportedCount === null ? "Checking" : supportedCount.toLocaleString()}</Row>
            <Row label="Live model inference">{live ? <Flag tone="ok">On</Flag> : <Flag>Off</Flag>}</Row>
          </dl>
        </Section>

        <Section title="Data" id="data-heading">
          <dl className="kv">
            <Row label="Knowledge graph">{systemInfo?.data_provenance?.source ?? NOT_RECORDED}</Row>
            <Row label="Retrieved">{systemInfo?.data_provenance?.retrieved_date ?? NOT_RECORDED}</Row>
            <Row label="Graph or dataset version">{systemInfo?.data_provenance?.version ?? NOT_RECORDED}</Row>
          </dl>
        </Section>

        <Section title="Model" id="model-heading">
          <dl className="kv">
            <Row label="Ranking method">{ready ? <span className="mono">{ranking?.ranking_method ?? "not recorded"}</span> : <span className="muted">Select a disease with a ranking</span>}</Row>
            <Row label="Latest completed stage">{systemInfo?.model_provenance?.most_recent_completed_stage ?? NOT_RECORDED}</Row>
            <Row label="Inference eligibility">{systemInfo?.model_provenance?.eligibility_reason ?? NOT_RECORDED}</Row>
            <Row label="Model version">{NOT_RECORDED}</Row>
          </dl>
        </Section>

        <Section title="Current ranking artifact" id="artifact-heading">
          {ready && ranking ? (
            <dl className="kv">
              <Row label="Disease">{ranking.disease_query.disease_name ?? ranking.disease_query.disease_id ?? NOT_RECORDED}</Row>
              <Row label="Source experiment">{ranking.artifact?.source_experiment_file ? <span className="mono">{ranking.artifact.source_experiment_file}</span> : NOT_RECORDED}</Row>
              <Row label="Source commit">{ranking.artifact?.source_commit ? <span className="mono">{ranking.artifact.source_commit}</span> : NOT_RECORDED}</Row>
              <Row label="Candidate universe">
                {ranking.candidate_universe ?? NOT_RECORDED}
                {ranking.artifact?.candidate_universe_size != null ? ` (${ranking.artifact.candidate_universe_size.toLocaleString()} drugs)` : ""}
              </Row>
              <Row label="Ranking generated">{snapshotDate(ranking.generated_at) ?? NOT_RECORDED}</Row>
            </dl>
          ) : (
            <p className="muted">Select a disease that has a precomputed ranking to see where its ranking came from.</p>
          )}
        </Section>

        <Section title="Live evidence" id="live-heading">
          <dl className="kv">
            <Row label="Sources">Open Targets, PubMed, ClinicalTrials.gov, openFDA, DailyMed</Row>
            <Row label="Last lookup">{evidence ? `${evidence.drug} for ${evidence.disease}: ${freshness(evidence.retrievedAt) ?? "retrieval time not recorded"}` : <span className="muted">None in this session</span>}</Row>
          </dl>
          <p className="table-note">Live evidence is fetched when you ask for it and is separate from the model snapshot, which does not change until a new ranking is exported.</p>
        </Section>
      </div>
    </div>
  );
}
