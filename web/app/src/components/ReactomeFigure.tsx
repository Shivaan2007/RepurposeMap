import { useEffect, useState } from "react";

import { diagramUrl, figureFor, pathwayBrowserUrl, releaseNumber } from "../lib/reactome.js";
import type { PathwayFigure } from "../lib/reactome.js";
import { Notice } from "./ui.js";

type State =
  | { phase: "idle" }
  | { phase: "loading" }
  | { phase: "none" }
  | { phase: "error"; message: string }
  | { phase: "done"; figure: PathwayFigure };

/** Reactome's own curated diagram for a candidate, when Reactome has one.
 * Nothing here is drawn by this project, and no unrelated pathway stands in
 * for a missing one. The browser fetches it from Reactome directly. */
export function ReactomeFigure({ drugName, pathGenes }: { drugName: string; pathGenes: string[] }) {
  const [state, setState] = useState<State>({ phase: "idle" });
  const [release, setRelease] = useState<string | null>(null);
  const [imageFailed, setImageFailed] = useState(false);

  const genesKey = pathGenes.join(",");

  useEffect(() => {
    const controller = new AbortController();
    setState({ phase: "loading" });
    setImageFailed(false);
    figureFor(drugName, genesKey.length > 0 ? genesKey.split(",") : [], controller.signal)
      .then((figure) => {
        if (controller.signal.aborted) return;
        setState(figure ? { phase: "done", figure } : { phase: "none" });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setState({ phase: "error", message: error instanceof Error ? error.message : "Reactome could not be reached." });
      });
    void releaseNumber(controller.signal).then((value) => {
      if (!controller.signal.aborted) setRelease(value);
    });
    return () => controller.abort();
  }, [drugName, genesKey]);

  if (state.phase === "idle" || state.phase === "loading") {
    return <p className="muted">Looking for a curated pathway for {drugName} in Reactome.</p>;
  }

  if (state.phase === "error") {
    return (
      <Notice tone="caution" title="Reactome could not be reached">
        <p>The figure is fetched from reactome.org by your browser, so a block, an offline moment or an outage there stops it. Nothing is shown in its place.</p>
        <p className="table-note">Reported by the browser: {state.message}</p>
      </Notice>
    );
  }

  if (state.phase === "none") {
    return (
      <p className="muted">
        Reactome curates no pathway for {drugName}, and the genes on its explanation paths matched none either. No other pathway is shown in its place.
      </p>
    );
  }

  const { pathway, source } = state.figure;
  const src = diagramUrl(pathway.stId);

  return (
    <figure className="reactome-figure">
      {imageFailed ? (
        <p className="muted">
          Reactome did not return the diagram image. You can open it in{" "}
          <a href={pathwayBrowserUrl(pathway.stId)} target="_blank" rel="noreferrer">
            Reactome's Pathway Browser
          </a>
          .
        </p>
      ) : (
        <a href={pathwayBrowserUrl(pathway.stId)} target="_blank" rel="noreferrer" title="Open this diagram in Reactome, where it can be zoomed and explored">
          <img src={src} alt={`Reactome's curated diagram of ${pathway.name}`} loading="lazy" onError={() => setImageFailed(true)} />
        </a>
      )}
      <figcaption>
        <p className="figure-title">
          <a href={pathwayBrowserUrl(pathway.stId)} target="_blank" rel="noreferrer">
            {pathway.name}
          </a>{" "}
          <span className="mono muted">{pathway.stId}</span>
        </p>
        <p className="table-note">
          {source.kind === "drug" ? (
            <>
              Reactome places {drugName} in this pathway (as <span className="mono">{source.entity.stId}</span>). Pathways describing how the body absorbs, moves or breaks a drug down are skipped,
              because they do not show how it acts. Nothing in the diagram is marked for this drug: open it in Reactome to find it.
            </>
          ) : (
            <>
              Reactome curates no pathway for {drugName}, so this is the pathway most enriched for the genes on its explanation paths ({source.genes.slice(0, 5).join(", ")}
              {source.genes.length > 5 ? `, +${source.genes.length - 5} more` : ""})
              {source.pValue !== null ? `, p = ${source.pValue.toExponential(1)}` : ""}. Enrichment over a gene list is not evidence that the drug acts here, and nothing in the diagram is marked for those genes.
            </>
          )}
        </p>
        <p className="table-note">
          The diagram is shown whole and is too small to read here: open it in Reactome to zoom and follow it. Diagram: Reactome{release ? `, release ${release}` : ""}, used under{" "}
          <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">
            CC BY 4.0
          </a>
          . See Reactome's{" "}
          <a href="https://reactome.org/license" target="_blank" rel="noreferrer">
            licence terms
          </a>
          .
        </p>
      </figcaption>
    </figure>
  );
}
