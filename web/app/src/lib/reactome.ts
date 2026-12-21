/** Reactome lookups for the pathway figure.
 *
 * Nothing here draws a mechanism: the figure shown is Reactome's own curated
 * diagram, fetched from Reactome's public services by the browser. Two routes
 * are tried, in this order, and neither invents a match:
 *
 * 1. The pathway Reactome's curators place the drug itself in. The drug is
 *    accepted only when a Reactome entry carries exactly that name (case
 *    aside), so a related salt or a similarly named compound is never
 *    substituted.
 * 2. Failing that, the pathway most enriched for the genes on the candidate's
 *    explanation paths, from Reactome's analysis service.
 *
 * When neither route finds a pathway, the caller says so. An unrelated
 * pathway is never shown in its place.
 *
 * Services: https://reactome.org/ContentService and
 * https://reactome.org/AnalysisService. Diagrams are CC BY 4.0, data CC0.
 */

const CONTENT = "https://reactome.org/ContentService";
const ANALYSIS = "https://reactome.org/AnalysisService";
const HUMAN_TAXON = "9606";

/** Pathways about how the body takes up, moves or breaks down a drug. They are
 * real Reactome pathways, but they do not show how the drug acts, so they are
 * not used as the figure for a candidate. */
const ADME_PATTERN =
  /\bADME\b|absorption|metabolism of|transport of|biotransformation|excretion|disposition|functionalization of compounds|biological oxidations|\bphase (i|ii)\b|conjugation of/i;

export interface ReactomeEntry {
  stId: string;
  name: string;
  /** Reactome's own type name, e.g. "Chemical Compound", "Protein", "Pathway". */
  typeName: string;
}

export interface ReactomePathway {
  stId: string;
  name: string;
  /** Whether Reactome holds a diagram for it. One without a diagram exports as
   * an empty image, so it is not used as the figure. */
  hasDiagram: boolean;
}

export type FigureSource =
  | { kind: "drug"; entity: ReactomeEntry }
  | { kind: "targets"; genes: string[]; pValue: number | null };

export interface PathwayFigure {
  pathway: ReactomePathway;
  source: FigureSource;
}

/** Reactome's page for a pathway, in its Pathway Browser. */
export function pathwayBrowserUrl(stId: string): string {
  return `https://reactome.org/PathwayBrowser/#/${encodeURIComponent(stId)}`;
}

/** Reactome's own PNG of a pathway diagram.
 *
 * No `sel` or `flg`: against the live exporter `sel` washed the whole diagram
 * in the selection colour, and `flg` changed nothing (byte-identical images),
 * so neither is asked for and nothing claims an entity is marked. */
export function diagramUrl(stId: string): string {
  return `${CONTENT}/exporter/diagram/${encodeURIComponent(stId)}.png?quality=5`;
}

/** True when a pathway describes a drug's handling by the body rather than how
 * it acts. */
export function isAdmePathway(name: string): boolean {
  return ADME_PATTERN.test(name);
}

/** The first Reactome entry whose name is exactly the drug's, case aside. A
 * near miss ("x acetate", "x hydrochloride") is rejected, not substituted. */
export function exactNameMatch(entries: ReactomeEntry[], drugName: string): ReactomeEntry | null {
  const wanted = drugName.trim().toLowerCase();
  return entries.find((entry) => entry.name.trim().toLowerCase() === wanted) ?? null;
}

/** The pathway to show for a drug: the first that Reactome has a diagram for
 * and that is not about how the body handles the drug, keeping Reactome's own
 * order. */
export function pickDrugPathway(pathways: ReactomePathway[]): ReactomePathway | null {
  return pathways.find((pathway) => pathway.hasDiagram && !isAdmePathway(pathway.name)) ?? null;
}

async function getJson(url: string, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(url, { headers: { accept: "application/json" }, signal });
  if (!response.ok) throw new Error(`Reactome returned HTTP ${response.status}`);
  return response.json();
}

/** Reactome's search marks the matched words with HTML, e.g.
 * `<span class="highlighting">meloxicam</span>`. The tags are stripped before
 * the name is compared, or no name would ever match exactly. */
export function plainName(name: string): string {
  return name.replace(/<[^>]*>/g, "").trim();
}

function asEntries(payload: unknown): ReactomeEntry[] {
  // The search service groups hits: { results: [{ entries: [...] }, ...] }.
  const groups = (payload as { results?: { entries?: unknown[] }[] } | null)?.results ?? [];
  const entries: ReactomeEntry[] = [];
  for (const group of groups) {
    for (const raw of group.entries ?? []) {
      const entry = raw as { stId?: string; id?: string; name?: string; exactType?: string; typeName?: string };
      const stId = entry.stId ?? entry.id;
      if (!stId || !entry.name) continue;
      entries.push({ stId, name: plainName(entry.name), typeName: entry.exactType ?? entry.typeName ?? "" });
    }
  }
  return entries;
}

/** Reactome's record of the drug itself, or null when it has none under that
 * exact name. */
export async function findDrug(drugName: string, signal?: AbortSignal): Promise<ReactomeEntry | null> {
  // types=Drug is what surfaces a drug's own record: without it the search
  // answers with the reactions that mention the drug instead.
  const params = new URLSearchParams({ query: drugName, species: "Homo sapiens", cluster: "true", types: "Drug" });
  let payload: unknown;
  try {
    payload = await getJson(`${CONTENT}/search/query?${params.toString()}`, signal);
  } catch (error) {
    // Reactome answers 404 when a query matches nothing, which is "no record",
    // not a failure. Anything else is a real failure and is re-thrown.
    if (error instanceof Error && error.message.includes("404")) return null;
    throw error;
  }
  return exactNameMatch(asEntries(payload), drugName);
}

/** The pathways Reactome places an entity in, in Reactome's own order. */
export async function pathwaysForEntity(stId: string, signal?: AbortSignal): Promise<ReactomePathway[]> {
  const url = `${CONTENT}/data/pathways/low/entity/${encodeURIComponent(stId)}/allForms?species=${HUMAN_TAXON}`;
  let payload: unknown;
  try {
    payload = await getJson(url, signal);
  } catch (error) {
    if (error instanceof Error && error.message.includes("404")) return [];
    throw error;
  }
  const rows = Array.isArray(payload) ? payload : [];
  return rows
    .map((raw) => raw as { stId?: string; displayName?: string; name?: string; hasDiagram?: boolean })
    .filter((row): row is { stId: string; displayName?: string; name?: string; hasDiagram?: boolean } => typeof row.stId === "string")
    .map((row) => ({ stId: row.stId, name: row.displayName ?? row.name ?? row.stId, hasDiagram: row.hasDiagram === true }));
}

export interface EnrichedPathway extends ReactomePathway {
  pValue: number | null;
}

/** The pathway Reactome's analysis service finds most enriched for a set of
 * gene symbols, or null when it reports none. */
export async function topEnrichedPathway(genes: string[], signal?: AbortSignal): Promise<EnrichedPathway | null> {
  if (genes.length === 0) return null;
  const url = `${ANALYSIS}/identifiers/projection?pageSize=1&page=1&sortBy=ENTITIES_PVALUE&order=ASC&species=Homo%20sapiens`;
  const response = await fetch(url, {
    method: "POST",
    headers: { "content-type": "text/plain", accept: "application/json" },
    body: genes.join("\n"),
    signal,
  });
  if (!response.ok) throw new Error(`Reactome analysis returned HTTP ${response.status}`);
  const payload = (await response.json()) as { pathways?: { stId?: string; name?: string; entities?: { pValue?: number } }[] };
  const first = (payload.pathways ?? [])[0];
  if (!first?.stId) return null;
  return { stId: first.stId, name: first.name ?? first.stId, hasDiagram: true, pValue: typeof first.entities?.pValue === "number" ? first.entities.pValue : null };
}

/** Reactome's current release number, for the credit line. Null when it cannot
 * be read; the credit is then given without it. */
export async function releaseNumber(signal?: AbortSignal): Promise<string | null> {
  try {
    const response = await fetch(`${CONTENT}/data/database/version`, { signal });
    if (!response.ok) return null;
    const text = (await response.text()).trim();
    return text.length > 0 && text.length < 12 ? text : null;
  } catch {
    return null;
  }
}

/** The figure for one candidate: the drug's own pathway if Reactome curates
 * one, otherwise the pathway most enriched for the genes on its explanation
 * paths, otherwise null. Throws only when Reactome itself failed. */
export async function figureFor(drugName: string, pathGenes: string[], signal?: AbortSignal): Promise<PathwayFigure | null> {
  const drug = await findDrug(drugName, signal);
  if (drug) {
    const pathway = pickDrugPathway(await pathwaysForEntity(drug.stId, signal));
    if (pathway) return { pathway, source: { kind: "drug", entity: drug } };
  }

  const enriched = await topEnrichedPathway(pathGenes, signal);
  if (!enriched) return null;
  return { pathway: { stId: enriched.stId, name: enriched.name, hasDiagram: true }, source: { kind: "targets", genes: pathGenes, pValue: enriched.pValue } };
}
