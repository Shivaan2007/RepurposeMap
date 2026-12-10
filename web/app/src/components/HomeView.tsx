import { useState } from "react";

import type { View } from "../hooks/useHashView.js";
import { SearchBox } from "./SearchBox.js";

export function HomeView({
  rankedNames,
  examples,
  waking,
  apiDown,
  onSearch,
  onView,
}: {
  rankedNames: string[];
  examples: string[];
  waking: boolean;
  apiDown: boolean;
  onSearch: (name: string) => void;
  onView: (view: View) => void;
}) {
  const [showAll, setShowAll] = useState(false);
  return (
    <div className="page home">
      <section className="hero">
        <p className="eyebrow">Drug-repurposing research workspace</p>
        <h1 className="hero-title">Which existing drugs might work on this disease, and why?</h1>
        <p className="lede hero-lede">
          RepurposeMap ranks existing drugs for a disease with a graph model trained on PrimeKG, shows the routes in the graph behind each ranking, and puts live literature, trial and label evidence next to it. Everything is a hypothesis for expert review.
        </p>
        <SearchBox options={rankedNames} onSearch={onSearch} large />
        {waking && (
          <p className="notice notice-caution" role="status">
            The server is waking up. It sleeps when idle, so the first search can take up to a minute.
          </p>
        )}
        {apiDown && !waking && (
          <p className="notice notice-danger" role="alert">
            Could not reach the server. Reload the page in a minute.
          </p>
        )}
        {examples.length > 0 && (
          <div className="try">
            <span className="try-label">Try an example disease</span>
            <ul className="example-row">
              {examples.map((name) => (
                <li key={name}>
                  <button type="button" className="button" onClick={() => onSearch(name)}>
                    {name}
                  </button>
                </li>
              ))}
            </ul>
            {rankedNames.length > examples.length && (
              <>
                <button type="button" className="text-button" aria-expanded={showAll} onClick={() => setShowAll((open) => !open)}>
                  {showAll ? "Hide the full list" : `Browse all ${rankedNames.length} diseases with a ranking`}
                </button>
                {showAll && (
                  <ul className="all-diseases">
                    {rankedNames.map((name) => (
                      <li key={name}>
                        <button type="button" className="text-button" onClick={() => onSearch(name)}>
                          {name}
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </>
            )}
          </div>
        )}
      </section>

      <section className="steps" aria-label="How it works">
        <ol className="step-list">
          <li>
            <h2>Choose a disease</h2>
            <p>Diseases with a precomputed ranking are marked. Any other disease still gives you its associated genes and live evidence.</p>
          </li>
          <li>
            <h2>Inspect the candidates</h2>
            <p>See the model's ranking and the graph routes that connect each drug to the disease, with their limits stated.</p>
          </li>
          <li>
            <h2>Check the evidence</h2>
            <p>Read papers, registered trials and label warnings as separate kinds of evidence, then compare candidates and save notes.</p>
          </li>
        </ol>
      </section>

      <section className="safety-note" aria-label="Important">
        <h2>Please read this</h2>
        <ul>
          <li>
            <strong>This is not medical advice.</strong> Do not start, stop or change a medicine because of anything here. Talk to a doctor or pharmacist.
          </li>
          <li>A drug appearing in a list is a research idea to be tested. It does not mean it works or is safe for that disease.</li>
          <li>Rankings exist for {rankedNames.length || "a few"} diseases and are precomputed. Where there is none, the site says so instead of guessing.</li>
        </ul>
        <button type="button" className="text-button" onClick={() => onView("about")}>
          How well does the model work? See the results and limits.
        </button>
      </section>
    </div>
  );
}
