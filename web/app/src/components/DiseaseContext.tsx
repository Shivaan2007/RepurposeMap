import { useState } from "react";
import type { components } from "@repurposemap/api-client";

import { categoryLabel, sharedPathways } from "../lib/diseaseContext.js";
import { freshness } from "../lib/evidenceModel.js";
import { Section } from "./ui.js";

type Module = components["schemas"]["DiseaseBiologyModule"];

const SUMMARY_LIMIT = 360;

/** What the disease is, in Open Targets' own words, with the facts a researcher
 * can check: categories, reported phenotypes and the pathways its top genes share.
 * Every item is a record Open Targets returned; absent data says so. */
export function DiseaseContext({ module }: { module: Module }) {
  const [expanded, setExpanded] = useState(false);
  const description = module.disease_description ?? "";
  const long = description.length > SUMMARY_LIMIT;
  const areas = module.therapeutic_areas ?? [];
  const phenotypes = module.phenotypes ?? [];
  const totalPhenotypes = module.total_phenotypes ?? null;
  const pathways = sharedPathways(module.targets ?? []);

  return (
    <Section title="About this disease" id="disease-context-heading" aside={<span>Source: Open Targets{freshness(module.retrieved_at) ? `. ${freshness(module.retrieved_at)}` : ""}</span>}>
      <div className="context-panel">
        <div className="context-text">
          {description ? (
            <p className="prose">
              {long && !expanded ? `${description.slice(0, SUMMARY_LIMIT)}...` : description}{" "}
              {long && (
                <button type="button" className="text-button" onClick={() => setExpanded((value) => !value)}>
                  {expanded ? "Show less" : "Show more"}
                </button>
              )}
            </p>
          ) : (
            <p className="muted">Open Targets has no description for this term.</p>
          )}
        </div>

        <dl className="context-facts">
          <div>
            <dt>Open Targets categories</dt>
            <dd>
              {areas.length > 0 ? (
                <ul className="pill-row">
                  {areas.map((area) => (
                    <li key={area} className="pill">
                      {categoryLabel(area)}
                    </li>
                  ))}
                </ul>
              ) : (
                <span className="muted">Not recorded</span>
              )}
            </dd>
          </div>

          <div>
            <dt>Reported phenotypes (HPO)</dt>
            <dd>
              {phenotypes.length > 0 ? (
                <>
                  <ul className="pill-row">
                    {phenotypes.map((phenotype) => (
                      <li key={phenotype.hpo_id} className="pill" title={phenotype.hpo_id}>
                        {phenotype.name}
                      </li>
                    ))}
                  </ul>
                  <p className="table-note">
                    Showing {phenotypes.length}
                    {totalPhenotypes !== null ? ` of ${totalPhenotypes.toLocaleString()}` : ""} recorded for this exact term.
                  </p>
                </>
              ) : (
                <span className="muted">
                  {totalPhenotypes === 0 || totalPhenotypes === null
                    ? "None recorded for this exact term. Open Targets often records phenotypes on a more specific subtype."
                    : "Not recorded"}
                </span>
              )}
            </dd>
          </div>

          <div>
            <dt>Pathways of the top genes</dt>
            <dd>
              {pathways.length > 0 ? (
                <ul className="plain-list">
                  {pathways.map((pathway) => (
                    <li key={pathway.pathwayId}>
                      <a href={pathway.url} target="_blank" rel="noreferrer">
                        {pathway.name}
                      </a>{" "}
                      <span className="muted">
                        {pathway.genes.length} of {(module.targets ?? []).length} top genes
                        <span className="visually-hidden">: {pathway.genes.join(", ")}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <span className="muted">No pathways reported for the top genes.</span>
              )}
              {pathways.length > 0 && <p className="table-note">Reactome pathways as listed by Open Targets. The link opens the curated diagram on reactome.org.</p>}
            </dd>
          </div>
        </dl>
      </div>
    </Section>
  );
}
