import type { components } from "@repurposemap/api-client";

import { categoryLabel } from "../lib/diseaseContext.js";
import { openTargetsAreaUrl, readBodySystems } from "../lib/bodySystems.js";

type Module = components["schemas"]["DiseaseBiologyModule"];

/** The body systems Open Targets files a disease under, as a strip of chips.
 * A chip is lit only where Open Targets' own therapeutic areas place the
 * disease there, and every lit chip says which area lit it and links to it. */
export function BodySystemStrip({ module }: { module: Module }) {
  const reading = readBodySystems(module.therapeutic_area_terms);

  if (reading.lit.length === 0 && reading.otherAreas.length === 0) {
    return <p className="muted">Open Targets files this term under no therapeutic area, so no body system is shown.</p>;
  }

  return (
    <div className="body-systems">
      <p className="body-systems-count">
        <span className="eyebrow">Body systems</span>{" "}
        <span className="muted">
          {reading.lit.length} of {reading.total} · Source: Open Targets therapeutic areas
        </span>
      </p>

      <ul className="system-row">
        {reading.systems.map((system) => (
          <li key={system.key} className={system.lit ? "system-chip is-lit" : "system-chip"} aria-label={system.lit ? `${system.label}: filed here by Open Targets` : `${system.label}: not filed here`}>
            {system.label}
          </li>
        ))}
      </ul>

      {reading.lit.length > 0 && (
        <ul className="plain-list system-sources">
          {reading.lit.map((system) => (
            <li key={system.key}>
              <strong>{system.label}</strong> <span className="muted">from</span>{" "}
              {system.areas.map((area, index) => (
                <span key={area.id}>
                  {index > 0 ? ", " : ""}
                  <a href={openTargetsAreaUrl(area.id)} target="_blank" rel="noreferrer">
                    {categoryLabel(area.name)}
                  </a>
                </span>
              ))}
            </li>
          ))}
        </ul>
      )}

      {reading.otherAreas.length > 0 && (
        <p className="table-note">
          Also filed under{" "}
          {reading.otherAreas.map((area, index) => (
            <span key={area.id}>
              {index > 0 ? ", " : ""}
              <a href={openTargetsAreaUrl(area.id)} target="_blank" rel="noreferrer">
                {categoryLabel(area.name)}
              </a>
            </span>
          ))}
          , which name no single organ system.
        </p>
      )}

      <p className="table-note">A system lights up only where Open Targets files the disease under it. An unlit system is not filed there, which is not evidence that it is spared.</p>
    </div>
  );
}

/** The lit systems alone, for the compact biology panel on the overview. */
export function BodySystemChips({ module }: { module: Module }) {
  const reading = readBodySystems(module.therapeutic_area_terms);
  if (reading.lit.length === 0) return null;
  return (
    <>
      <ul className="system-row">
        {reading.lit.map((system) => (
          <li key={system.key} className="system-chip is-lit">
            {system.label}
          </li>
        ))}
      </ul>
      <p className="table-note">
        {reading.lit.length} of {reading.total} body systems, from Open Targets therapeutic areas
      </p>
    </>
  );
}
