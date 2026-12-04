import { useState } from "react";
import type { FormEvent } from "react";

import { STATUS_LABEL, STATUS_ORDER } from "../hooks/useNotebook.js";
import type { HypothesisEntry, HypothesisStatus, Notebook } from "../hooks/useNotebook.js";
import { Notice, ViewHeader } from "./ui.js";

export function NotebookView({ notebook, workspaceDisease, onBrief }: { notebook: Notebook; workspaceDisease: string; onBrief: () => void }) {
  const [drug, setDrug] = useState("");
  const [disease, setDisease] = useState(workspaceDisease);
  const [message, setMessage] = useState<string | null>(null);

  function add(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (drug.trim().length === 0 || disease.trim().length === 0) return;
    const outcome = notebook.add(drug, disease);
    setMessage(outcome === "added" ? `Saved ${drug.trim()} for ${disease.trim()}.` : "That pair is already in your notebook.");
    if (outcome === "added") setDrug("");
  }

  const grouped = STATUS_ORDER.map((status) => ({ status, items: notebook.entries.filter((entry) => entry.status === status) }));

  return (
    <div className="view">
      <ViewHeader
        title="Notebook"
        lede="Keep track of hypotheses while you review them, with a stage and your own notes. Stored only in this browser. It is not on a server, it is lost if this browser's site data is cleared, and it is not shared with any other device or person."
      >
        {workspaceDisease ? (
          <button type="button" className="btn" onClick={onBrief} title="Ranking, compared candidates, your notes and provenance for the current disease, as one Markdown file">
            Download research brief
          </button>
        ) : null}
      </ViewHeader>
      <form className="inline-form two-fields" onSubmit={add}>
        <div className="field">
          <label htmlFor="notebook-drug-input">Drug</label>
          <input id="notebook-drug-input" type="text" value={drug} onChange={(event) => setDrug(event.target.value)} placeholder="e.g. sildenafil" autoComplete="off" />
        </div>
        <div className="field">
          <label htmlFor="notebook-disease-input">Disease or condition</label>
          <input id="notebook-disease-input" type="text" value={disease} onChange={(event) => setDisease(event.target.value)} placeholder="e.g. pulmonary arterial hypertension" autoComplete="off" />
        </div>
        <button type="submit" className="btn btn-primary" disabled={drug.trim().length === 0 || disease.trim().length === 0}>
          Save hypothesis
        </button>
      </form>
      <p className="form-message" aria-live="polite">
        {message}
      </p>

      {notebook.entries.length === 0 ? (
        <Notice>No hypotheses saved yet. Save one from a candidate, or add one above.</Notice>
      ) : (
        <div className="board">
          {grouped.map(({ status, items }) => (
            <section key={status} className="board-col" aria-label={STATUS_LABEL[status]}>
              <h3>
                {STATUS_LABEL[status]} <span className="tab-count">{items.length}</span>
              </h3>
              {items.length === 0 ? <p className="muted board-empty">Nothing here.</p> : null}
              <ul>
                {items.map((entry) => (
                  <Entry key={entry.id} entry={entry} notebook={notebook} />
                ))}
              </ul>
            </section>
          ))}
        </div>
      )}
    </div>
  );
}

function Entry({ entry, notebook }: { entry: HypothesisEntry; notebook: Notebook }) {
  return (
    <li className="entry">
      <p className="entry-title">
        <strong>{entry.drugName}</strong>
        <span className="entry-arrow" aria-hidden="true">
          &rarr;
        </span>
        <span className="sr-only"> for </span>
        {entry.diseaseName}
      </p>
      <div className="segmented segmented-wrap" role="group" aria-label={`Stage for ${entry.drugName}`}>
        {STATUS_ORDER.map((status: HypothesisStatus) => (
          <button key={status} type="button" aria-pressed={entry.status === status} onClick={() => notebook.update(entry.id, { status })}>
            {STATUS_LABEL[status]}
          </button>
        ))}
      </div>
      <label className="sr-only" htmlFor={`notes-${entry.id}`}>
        Notes for {entry.drugName}
      </label>
      <textarea
        id={`notes-${entry.id}`}
        value={entry.notes}
        onChange={(event) => notebook.update(entry.id, { notes: event.target.value })}
        rows={3}
        placeholder="Your own research notes. Never shown anywhere else."
      />
      <div className="entry-foot">
        <span className="muted">{entry.createdAt.slice(0, 10)}</span>
        <button type="button" className="link" onClick={() => notebook.remove(entry.id)}>
          Remove
        </button>
      </div>
    </li>
  );
}
