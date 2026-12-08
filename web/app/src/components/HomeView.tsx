import { useState } from "react";
import { SearchBox } from "./SearchBox.js";
import type { View } from "../hooks/useHashView.js";

const HOME_CHIP_LIMIT = 8;

export function HomeView({
  rankedNames,
  waking,
  apiDown,
  onSearch,
  onView,
}: {
  rankedNames: string[];
  waking: boolean;
  apiDown: boolean;
  onSearch: (name: string) => void;
  onView: (view: View) => void;
}) {
  const [showAllRanked, setShowAllRanked] = useState(false);
  return (
    <div className="view home">
      <section className="hero">
        <p className="eyebrow">Drug repurposing explorer</p>
        <h2>Look up a disease. See what science knows, and which existing drugs may deserve a closer look.</h2>
        <p className="hero-lede">
          Repurposing means testing a medicine that already exists on a different disease. It can be faster and cheaper than inventing a new drug. This
          site gathers the genes, papers, trials and label warnings in one place, and shows a computer model's ranking of candidate drugs where one exists.
        </p>
        <SearchBox options={rankedNames} onSearch={onSearch} large />
        {waking && (
          <p className="notice notice-warn" role="status">
            The server is waking up. It sleeps when nobody has used it for a while, so the first search can take up to a minute. Please wait.
          </p>
        )}
        {apiDown && !waking && (
          <p className="notice notice-bad" role="status">
            Could not reach the server. Reload the page in a minute.
          </p>
        )}
        {rankedNames.length > 0 && (
          <div className="try">
            <span className="try-label">Diseases with a drug ranking:</span>
            <div className="chip-set">
              {(showAllRanked ? rankedNames : rankedNames.slice(0, HOME_CHIP_LIMIT)).map((name) => (
                <button key={name} type="button" className="disease-chip" onClick={() => onSearch(name)}>
                  {name}
                </button>
              ))}
            </div>
            {rankedNames.length > HOME_CHIP_LIMIT ? (
              <button type="button" className="chip-more" aria-expanded={showAllRanked} onClick={() => setShowAllRanked((open) => !open)}>
                {showAllRanked ? "Show fewer" : `Show all ${rankedNames.length}`}
              </button>
            ) : null}
          </div>
        )}
      </section>

      <section className="steps" aria-label="How it works">
        <div className="step">
          <span className="step-num">1</span>
          <h3>Search</h3>
          <p>Type any disease. We match it to Open Targets, a public database of disease genetics, and show the genes most tied to it.</p>
        </div>
        <div className="step">
          <span className="step-num">2</span>
          <h3>See the candidates</h3>
          <p>For diseases we have ranked, a trained model lists existing drugs worth studying. For the others, you still get the biology.</p>
        </div>
        <div className="step">
          <span className="step-num">3</span>
          <h3>Check the evidence</h3>
          <p>For any drug and disease, see live papers, registered trials and official label warnings, with links to the sources.</p>
        </div>
      </section>

      <section className="safety" aria-label="Important">
        <h3>Please read this</h3>
        <ul>
          <li>
            <strong>This is not medical advice.</strong> Never start, stop or change a medicine because of anything here. Talk to a doctor or pharmacist.
          </li>
          <li>A drug appearing in a list is a research idea to be tested. It does not mean the drug works or is safe for that disease.</li>
          <li>
            Drug rankings exist for only {rankedNames.length || "a few"} diseases so far. We would rather say "not available" than guess.
          </li>
        </ul>
        <p>
          <button type="button" className="link" onClick={() => onView("about")}>
            How well does the model work? See the results and limits.
          </button>
        </p>
      </section>
    </div>
  );
}
