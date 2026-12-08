import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import type { components } from "@repurposemap/api-client";

import type { ThemeChoice } from "../hooks/useTheme.js";
import type { View } from "../hooks/useHashView.js";
import { Contours, Mark } from "./Mark.js";

type SystemInfoResponse = components["schemas"]["SystemInfoResponse"];
type SupportedDiseaseSummary = components["schemas"]["SupportedDiseaseSummary"];

const NAV: { id: View; label: string; hint: string }[] = [
  { id: "overview", label: "Overview", hint: "Everything on one disease, on one page" },
  { id: "candidates", label: "Candidates", hint: "Ranked drugs for the disease" },
  { id: "biology", label: "Biology", hint: "Genes behind the disease" },
  { id: "targets", label: "Targets", hint: "Is a gene druggable?" },
  { id: "evidence", label: "Evidence", hint: "Papers, trials, labels" },
  { id: "compare", label: "Compare", hint: "Pinned candidates side by side" },
  { id: "notebook", label: "Notebook", hint: "Your hypotheses and notes" },
];

interface RailProps {
  systemInfo: SystemInfoResponse | null;
  systemInfoError: string | null;
  supported: SupportedDiseaseSummary[] | null;
  disease: string;
  busy: boolean;
  onDisease: (name: string) => void;
  view: View;
  onView: (view: View) => void;
  counts: Partial<Record<View, number>>;
  theme: ThemeChoice;
  onTheme: () => void;
}

const RAIL_CHIP_LIMIT = 6;

export function Rail({ systemInfo, systemInfoError, supported, disease, busy, onDisease, view, onView, counts, theme, onTheme }: RailProps) {
  const [draft, setDraft] = useState(disease);

  useEffect(() => {
    setDraft(disease);
  }, [disease]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = draft.trim();
    if (trimmed.length > 0) onDisease(trimmed);
  }

  const apiState = systemInfoError ? "bad" : systemInfo ? "ok" : "wait";
  const apiText = systemInfoError ?? (systemInfo ? "Connected" : "Checking");
  const supportedCount = supported?.length ?? 0;
  const [showAllChips, setShowAllChips] = useState(false);
  const visibleSupported = (() => {
    const all = supported ?? [];
    if (showAllChips || all.length <= RAIL_CHIP_LIMIT) return all;
    const head = all.slice(0, RAIL_CHIP_LIMIT);
    // Always keep the disease being viewed on screen, even when it is not in the first few.
    const current = all.find((item) => item.disease_name.toLowerCase() === disease.toLowerCase());
    return current && !head.includes(current) ? [...head, current] : head;
  })();
  const live = systemInfo?.model.available ?? false;

  return (
    <aside className="rail" aria-label="Workspace">
      <div className="rail-head">
        <Contours />
        <button type="button" className="brand" onClick={() => onView("home")} aria-label="RepurposeMap home">
          <Mark />
          <span>
            <span className="brand-name">RepurposeMap</span>
            <span className="brand-sub">Drug-repurposing explorer</span>
          </span>
        </button>
      </div>

      <section className="rail-section" aria-label="Disease">
        <h2 className="rail-label">Disease</h2>
        <form className="disease-form" onSubmit={submit}>
          <input
            id="disease-input"
            type="text"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            placeholder="Search a disease or condition"
            aria-label="Disease or condition"
            autoComplete="off"
            disabled={busy}
          />
          <button type="submit" disabled={busy || draft.trim().length === 0}>
            Search
          </button>
        </form>
        <div className="chip-set" role="group" aria-label="Diseases with a precomputed ranking">
          {supported === null ? (
            <span className="rail-note">Loading diseases</span>
          ) : supportedCount === 0 ? (
            <span className="rail-note">No precomputed rankings are deployed. Any query reports ranked candidates as not available.</span>
          ) : (
            visibleSupported.map((item) => (
              <button
                key={item.disease_id}
                type="button"
                className="disease-chip"
                aria-pressed={item.disease_name.toLowerCase() === disease.toLowerCase()}
                onClick={() => onDisease(item.disease_name)}
                disabled={busy}
              >
                {item.disease_name}
              </button>
            ))
          )}
        </div>
        {supportedCount > RAIL_CHIP_LIMIT ? (
          <button type="button" className="chip-more" aria-expanded={showAllChips} onClick={() => setShowAllChips((open) => !open)}>
            {showAllChips ? "Show fewer" : `Show all ${supportedCount}`}
          </button>
        ) : null}
        {supportedCount > 0 ? <p className="rail-note">Rankings exist for these {supportedCount} only. Anything else honestly returns "not available".</p> : null}
      </section>

      <nav className="rail-section" aria-label="Views">
        <h2 className="rail-label">Workflow</h2>
        <ul className="nav">
          {NAV.map((item, index) => (
            <li key={item.id}>
              <button type="button" className="nav-item" title={item.hint} aria-current={view === item.id ? "page" : undefined} onClick={() => onView(item.id)}>
                <span className="nav-index">{index + 1}</span>
                <span className="nav-text">
                  <span className="nav-label">{item.label}</span>
                  <span className="nav-hint">{item.hint}</span>
                </span>
                {counts[item.id] ? <span className="nav-count">{counts[item.id]}</span> : null}
              </button>
            </li>
          ))}
        </ul>
      </nav>

      <section className="rail-section rail-status" aria-label="System status">
        <h2 className="rail-label">System</h2>
        <dl>
          <div>
            <dt>API</dt>
            <dd>
              <span className={`dot dot-${apiState}`} aria-hidden="true" />
              {apiText}
            </dd>
          </div>
          <div>
            <dt>Rankings</dt>
            <dd>
              <span className={`dot dot-${supported === null ? "wait" : supportedCount > 0 ? "ok" : "warn"}`} aria-hidden="true" />
              {supported === null ? "Checking" : supportedCount > 0 ? `Precomputed, ${supportedCount} diseases` : "None deployed"}
            </dd>
          </div>
          <div>
            <dt>Live inference</dt>
            <dd>
              <span className={`dot dot-${live ? "ok" : "off"}`} aria-hidden="true" />
              {live ? "On" : "Off"}
            </dd>
          </div>
        </dl>
        <details className="about">
          <summary>About the data</summary>
          <p>{systemInfo?.data_provenance?.source ?? "PrimeKG"}.</p>
          <p>Latest model stage: {systemInfo?.model_provenance?.most_recent_completed_stage ?? "not reported"}.</p>
        </details>
      </section>

      <div className="rail-foot">
        <button type="button" className="rail-link" aria-current={view === "about" ? "page" : undefined} onClick={() => onView("about")}>
          How well does it work?
        </button>
        <button type="button" className="theme-toggle" onClick={onTheme} aria-label={`Colour theme: ${theme}. Click to change.`}>
          Theme: {theme}
        </button>
        <p>Research hypotheses only. Not a treatment recommendation. Every output needs expert review.</p>
      </div>
    </aside>
  );
}
