import { useEffect, useMemo, useRef, useState } from "react";
import type { components } from "@repurposemap/api-client";

import { apiClient } from "../api.js";
import { useLookup } from "../hooks/useLookup.js";
import { downloadText, slugify } from "../lib/download.js";
import { fixed } from "../lib/format.js";
import { filterGenes, genesToCsv } from "../lib/geneTable.js";
import type { GeneSort } from "../lib/geneTable.js";
import { Notice, ScoreBar, Skeleton } from "./ui.js";

type DiseaseGenesResponse = components["schemas"]["DiseaseGenesResponse"];

const PAGE_SIZE = 100;

export function AllGenes({ diseaseId, diseaseName, total, onOpenTarget }: { diseaseId: string; diseaseName: string; total: number; onOpenTarget: (gene: string) => void }) {
  const [opened, setOpened] = useState(false);
  const { state, run } = useLookup<DiseaseGenesResponse>("all-genes");

  useEffect(() => setOpened(false), [diseaseId]);

  function load() {
    setOpened(true);
    void run(
      diseaseId,
      () => apiClient.lookupDiseaseGenes({ disease_id: diseaseId }),
      () => "Could not load the full gene list. Open Targets may be busy; try again in a moment.",
    );
  }

  return (
    <section className="all-genes" aria-label={`All genes associated with ${diseaseName}`}>
      <div className="list-head">
        <h3>
          All genes <span className="muted">{total.toLocaleString()} in Open Targets</span>
        </h3>
        {!opened && (
          <button type="button" className="btn btn-primary" onClick={load}>
            Browse and search all {total.toLocaleString()} genes
          </button>
        )}
      </div>
      {opened && (
        <div aria-live="polite">
          {state.phase === "loading" && <Skeleton rows={6} label={`Loading ${total.toLocaleString()} genes from Open Targets. The first load can take up to a minute.`} />}
          {state.phase === "error" && (
            <>
              <Notice tone="bad">{state.message}</Notice>
              <button type="button" className="btn" onClick={load}>
                Try again
              </button>
            </>
          )}
          {state.phase === "done" && <GeneTable result={state.result} onOpenTarget={onOpenTarget} />}
        </div>
      )}
    </section>
  );
}

function GeneTable({ result, onOpenTarget }: { result: DiseaseGenesResponse; onOpenTarget: (gene: string) => void }) {
  const { gene_list: list } = result;
  const [query, setQuery] = useState("");
  const [minScore, setMinScore] = useState(0);
  const [geneticOnly, setGeneticOnly] = useState(false);
  const [sort, setSort] = useState<GeneSort>("rank");
  const [page, setPage] = useState(0);
  const toolsRef = useRef<HTMLDivElement>(null);
  const goToPage = (next: number) => {
    setPage(next);
    toolsRef.current?.scrollIntoView({ block: "start" });
  };

  const rows = useMemo(() => filterGenes(list.genes ?? [], { query, minScore, geneticOnly, sort }), [list.genes, query, minScore, geneticOnly, sort]);
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const safePage = Math.min(page, pages - 1);
  const visible = rows.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  useEffect(() => setPage(0), [query, minScore, geneticOnly, sort]);

  return (
    <>
      <div className="gene-tools" ref={toolsRef}>
        <label className="gene-search">
          <span>Find a gene</span>
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Symbol, name or Ensembl ID, e.g. BRCA1"
          />
        </label>
        <label>
          <span>Sort by</span>
          <select value={sort} onChange={(event) => setSort(event.target.value as GeneSort)}>
            <option value="rank">Overall rank</option>
            <option value="genetic">Genetic evidence</option>
            <option value="symbol">Symbol A to Z</option>
          </select>
        </label>
        <label>
          <span>Minimum overall score: {fixed(minScore, 2)}</span>
          <input type="range" min={0} max={1} step={0.05} value={minScore} onChange={(event) => setMinScore(Number(event.target.value))} />
        </label>
        <label className="gene-check">
          <input type="checkbox" checked={geneticOnly} onChange={(event) => setGeneticOnly(event.target.checked)} />
          <span>Only genes with genetic evidence</span>
        </label>
      </div>

      <p className="axis-note">
        Showing <strong>{rows.length.toLocaleString()}</strong> of {list.genes?.length.toLocaleString()} genes.{" "}
        <button
          type="button"
          className="link"
          disabled={rows.length === 0}
          onClick={() => downloadText(`${slugify(list.disease_name, "genes")}.csv`, genesToCsv(rows), "text/csv")}
        >
          Download these {rows.length.toLocaleString()} as CSV
        </button>
      </p>

      {rows.length === 0 ? (
        <Notice>No gene matches. Try a shorter search, or lower the minimum score.</Notice>
      ) : (
        <div className="gene-table-wrap">
          <table className="gene-table">
            <thead>
              <tr>
                <th scope="col">#</th>
                <th scope="col">Gene</th>
                <th scope="col">Name</th>
                <th scope="col">Overall score</th>
                <th scope="col">Genetic evidence</th>
              </tr>
            </thead>
            <tbody>
              {visible.map(({ gene, rank }) => (
                <tr key={gene.ensembl_id}>
                  <td className="mono muted">{rank.toLocaleString()}</td>
                  <td>
                    <button type="button" className="link gene-symbol" title={`Open target scorecard for ${gene.approved_symbol}`} onClick={() => onOpenTarget(gene.approved_symbol)}>
                      {gene.approved_symbol}
                    </button>
                  </td>
                  <td className="gene-name">{gene.approved_name}</td>
                  <td>
                    <span className="gene-bar-line">
                      <ScoreBar value={gene.overall_score} max={1} label={`${gene.approved_symbol} overall score ${fixed(gene.overall_score)}`} tone="ink" />
                      <span className="gene-val">{fixed(gene.overall_score, 2)}</span>
                    </span>
                  </td>
                  <td>
                    {gene.genetic_association_score == null ? (
                      <span className="gene-val muted">none</span>
                    ) : (
                      <span className="gene-bar-line">
                        <ScoreBar value={gene.genetic_association_score} max={1} label={`${gene.approved_symbol} genetic association ${fixed(gene.genetic_association_score)}`} />
                        <span className="gene-val">{fixed(gene.genetic_association_score, 2)}</span>
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {pages > 1 && (
        <nav className="pager" aria-label="Gene list pages">
          <button type="button" className="btn" disabled={safePage === 0} onClick={() => goToPage(safePage - 1)}>
            Previous
          </button>
          <span>
            Page {safePage + 1} of {pages.toLocaleString()}
          </span>
          <button type="button" className="btn" disabled={safePage >= pages - 1} onClick={() => goToPage(safePage + 1)}>
            Next
          </button>
        </nav>
      )}
    </>
  );
}
