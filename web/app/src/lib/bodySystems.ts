/** Which body systems a disease is filed under, derived only from Open Targets'
 * own therapeutic areas. Nothing here infers anatomy from a disease name: a
 * system lights up only where Open Targets files the disease under an area for
 * that system, and an unlit system means "not filed there", never "not affected".
 */

export interface TherapeuticAreaTerm {
  id: string;
  name: string;
}

export interface BodySystem {
  /** Stable key, used for React keys and tests. */
  key: string;
  label: string;
  /** Open Targets therapeutic-area IDs that place a disease in this system. */
  areaIds: string[];
}

/** The 15 organ systems this strip can show, in head-to-toe-ish reading order.
 * Each one is backed by Open Targets therapeutic areas, not by an atlas. */
export const BODY_SYSTEMS: BodySystem[] = [
  { key: "nervous", label: "Nervous system", areaIds: ["MONDO_0005071"] },
  { key: "mental", label: "Mental health", areaIds: ["MONDO_0002025"] },
  { key: "eye", label: "Eye", areaIds: ["MONDO_0024458"] },
  { key: "ear", label: "Ear", areaIds: ["MONDO_0021205"] },
  { key: "cardiovascular", label: "Heart and vessels", areaIds: ["MONDO_0004995"] },
  { key: "respiratory", label: "Lungs and chest", areaIds: ["OTAR_0000010"] },
  { key: "digestive", label: "Digestive system", areaIds: ["EFO_0010282"] },
  { key: "endocrine", label: "Endocrine system", areaIds: ["MONDO_0005151"] },
  { key: "metabolism", label: "Metabolism", areaIds: ["OTAR_0000020"] },
  { key: "urinary", label: "Kidney and urinary", areaIds: ["MONDO_0002118"] },
  { key: "reproductive", label: "Reproductive and breast", areaIds: ["OTAR_0000017"] },
  { key: "skin", label: "Skin", areaIds: ["MONDO_0002051"] },
  { key: "musculoskeletal", label: "Muscles, bones and joints", areaIds: ["OTAR_0000006"] },
  { key: "immune", label: "Immune system", areaIds: ["MONDO_0005046"] },
  { key: "blood", label: "Blood", areaIds: ["MONDO_0005570"] },
];

const SYSTEM_BY_AREA_ID = new Map<string, BodySystem>();
for (const system of BODY_SYSTEMS) {
  for (const areaId of system.areaIds) SYSTEM_BY_AREA_ID.set(areaId, system);
}

/** Open Targets' own page for a therapeutic area (it is itself a disease term). */
export function openTargetsAreaUrl(areaId: string): string {
  return `https://platform.opentargets.org/disease/${encodeURIComponent(areaId)}`;
}

export interface LitSystem {
  key: string;
  label: string;
  /** The Open Targets areas that lit it, each linkable back to the source. */
  areas: TherapeuticAreaTerm[];
}

export interface BodySystemReading {
  /** Every system, in reading order, each marked lit or not. */
  systems: (BodySystem & { lit: boolean; areas: TherapeuticAreaTerm[] })[];
  /** Only the lit ones, in the same order. */
  lit: LitSystem[];
  /** Areas that name no single organ system (e.g. "phenotype", "cancer or
   * benign tumor", "genetic, familial or congenital disease"), reported as
   * themselves rather than forced onto a body part. */
  otherAreas: TherapeuticAreaTerm[];
  total: number;
}

/** Read Open Targets' therapeutic areas as body systems. Pure; no lookups. */
export function readBodySystems(areas: TherapeuticAreaTerm[] | null | undefined): BodySystemReading {
  const byKey = new Map<string, TherapeuticAreaTerm[]>();
  const otherAreas: TherapeuticAreaTerm[] = [];
  const seenOther = new Set<string>();

  for (const area of areas ?? []) {
    const system = SYSTEM_BY_AREA_ID.get(area.id);
    if (!system) {
      if (!seenOther.has(area.id)) {
        seenOther.add(area.id);
        otherAreas.push(area);
      }
      continue;
    }
    const existing = byKey.get(system.key);
    if (existing) {
      if (!existing.some((a) => a.id === area.id)) existing.push(area);
    } else {
      byKey.set(system.key, [area]);
    }
  }

  const systems = BODY_SYSTEMS.map((system) => ({ ...system, lit: byKey.has(system.key), areas: byKey.get(system.key) ?? [] }));
  const lit = systems.filter((s) => s.lit).map((s) => ({ key: s.key, label: s.label, areas: s.areas }));
  return { systems, lit, otherAreas, total: BODY_SYSTEMS.length };
}
