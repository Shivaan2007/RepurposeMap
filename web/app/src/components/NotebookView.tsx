import { useState } from "react";
import type { FormEvent } from "react";

import { STATUS_LABEL, STATUS_ORDER } from "../hooks/useNotebook.js";
import type { HypothesisEntry, HypothesisStatus, Notebook } from "../hooks/useNotebook.js";
import type { View } from "../hooks/useHashView.js";
import { EmptyState, Flag, PageHead } from "./ui.js";

const FIELDS: { key: "rationale" | "notes" | "limitations" | "followUp"; label: string; placeholder: string }[] = [
  { key: "rationale", label: "Rationale", placeholder: "Why this candidate is worth a closer look." },
  { key: "notes", label: "Evidence notes", placeholder: "What you found in the papers, trials and labels." },
  { key: "limitations", label: "Limitations", placeholder: "What weakens the case." },
  { key: "followUp", label: "Follow-up questions", placeholder: "What you would check next." },
];

export function NotebookView({ notebook, workspaceDisease, onView }: { notebook: Notebook; workspaceDisease: string; onView: (view: View) => void }) {
  const [drug, setDrug] = useState("");
  const [disease, setDisease] = useState(workspaceDisease);
  const [message, setMessage] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | HypothesisStatus>("all");

  function add(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (drug.trim().length === 0 || disease.trim().length === 0) return;
    const outcome = notebook.add(drug, disease);
    setMessage(outcome === "added" ? `Saved ${drug.trim()} for ${disease.trim()}.` : "That pair is already in your notebook.");
    if (outcome === "added") setDrug("");
  }

  const shown = notebook.entries.filter((entry) => filter === "all" || entry.status === filter);

  return (
    <div className="page">
      <PageHead
        eyebrow="Notebook"
        title="Research notebook"
        lede="Track the hypotheses you are reviewing. Entries are stored only in this browser: not on a server, not shared, and lost if this browser's site data is cleared."
        actions={
          <button type="button" className="button" onClick={() => onView("brief")}>
            Open research brief
          </button>
        }
      />

      <form className="lookup-form lookup-form-wide" onSubmit={add}>
        <div className="field">
          <label htmlFor="notebook-drug-input">Drug</label>
          <input id="notebook-drug-input" type="text" value={drug} onChange={(event) => setDrug(event.target.value)} placeholder="e.g. sildenafil" autoComplete="off" />
        </div>
        <div className="field">
          <label htmlFor="notebook-disease-input">Disease or condition</label>
          <input id="notebook-disease-input" type="text" value={disease} onChange={(event) => setDisease(event.target.value)} placeholder="e.g. pulmonary arterial hypertension" autoComplete="off" />
        </div>
        <button type="submit" className="button button-primary" disabled={drug.trim().length === 0 || disease.trim().length === 0}>
          Save hypothesis
        </button>
      </form>
      <p className="form-message" aria-live="polite">
        {message}
      </p>

      {notebook.entries.length === 0 ? (
        <EmptyState title="No hypotheses saved yet">
          <p>Save a candidate from the selected-candidate panel, or add one above. Each entry has a stage and room for your rationale, evidence notes, limitations and follow-up questions.</p>
        </EmptyState>
      ) : (
        <>
          <div className="segmented" role="group" aria-label="Filter by stage">
            <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>
              All ({notebook.entries.length})
            </button>
            {STATUS_ORDER.map((status) => (
              <button key={status} type="button" aria-pressed={filter === status} onClick={() => setFilter(status)}>
                {STATUS_LABEL[status]} ({notebook.entries.filter((entry) => entry.status === status).length})
              </button>
            ))}
          </div>
          <ul className="entry-list">
            {shown.map((entry) => (
              <Entry key={entry.id} entry={entry} notebook={notebook} />
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function Entry({ entry, notebook }: { entry: HypothesisEntry; notebook: Notebook }) {
  const filled = FIELDS.filter((field) => (entry[field.key] ?? "").trim().length > 0).length;
  return (
    <li className="entry">
      <details open={filled === 0}>
        <summary>
          <span className="entry-title">
            <strong>{entry.drugName}</strong>
            <span className="entry-for"> for </span>
            {entry.diseaseName}
          </span>
          <Flag tone={entry.status === "dropped" ? "neutral" : "accent"}>{STATUS_LABEL[entry.status]}</Flag>
          <span className="meta-text">{filled}/{FIELDS.length} notes</span>
        </summary>
        <div className="entry-body">
          <div className="field">
            <label htmlFor={`stage-${entry.id}`}>Stage</label>
            <select id={`stage-${entry.id}`} value={entry.status} onChange={(event) => notebook.update(entry.id, { status: event.target.value as HypothesisStatus })}>
              {STATUS_ORDER.map((status) => (
                <option key={status} value={status}>
                  {STATUS_LABEL[status]}
                </option>
              ))}
            </select>
          </div>
          <div className="entry-fields">
            {FIELDS.map((field) => (
              <div className="field" key={field.key}>
                <label htmlFor={`${field.key}-${entry.id}`}>{field.label}</label>
                <textarea id={`${field.key}-${entry.id}`} rows={3} value={entry[field.key] ?? ""} placeholder={field.placeholder} onChange={(event) => notebook.update(entry.id, { [field.key]: event.target.value })} />
              </div>
            ))}
          </div>
          <div className="entry-foot">
            <span className="meta-text">Saved {entry.createdAt.slice(0, 10)}</span>
            <button type="button" className="text-button is-danger-text" onClick={() => notebook.remove(entry.id)}>
              Remove entry
            </button>
          </div>
        </div>
      </details>
    </li>
  );
}
