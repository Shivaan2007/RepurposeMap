import { useMemo, useState } from "react";

import { track } from "../lib/analytics.js";
import { downloadMarkdown, slugify } from "../lib/download.js";
import { briefToMarkdown } from "../lib/researchBrief.js";
import type { BriefDoc } from "../lib/researchBrief.js";
import { EmptyState, PageHead } from "./ui.js";

export function BriefView({ doc, disease }: { doc: BriefDoc; disease: string }) {
  const [showSource, setShowSource] = useState(false);
  const [copied, setCopied] = useState<"idle" | "done" | "failed">("idle");
  const markdown = useMemo(() => briefToMarkdown(doc), [doc]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied("done");
    } catch {
      setCopied("failed");
    }
  }

  return (
    <div className="page">
      <PageHead
        eyebrow="Research brief"
        title="Research brief"
        lede="A one-document summary of this workspace: the disease, the selected candidate, the model ranking, graph rationale, evidence looked up, safety context, your notes, limitations and provenance. It contains only what is already on screen or in this browser."
        actions={
          <>
            <button type="button" className="button" onClick={() => void copy()} disabled={!disease}>
              {copied === "done" ? "Copied" : "Copy Markdown"}
            </button>
            <button
              type="button"
              className="button button-primary"
              disabled={!disease}
              onClick={() => {
                track("brief_downloaded");
                downloadMarkdown(`research-brief-${slugify(disease)}.md`, markdown);
              }}
            >
              Download .md
            </button>
          </>
        }
      />
      <p className="visually-hidden" aria-live="polite">
        {copied === "done" ? "Markdown copied to the clipboard" : copied === "failed" ? "Could not copy" : ""}
      </p>
      {copied === "failed" && <p className="section-note is-caution">The browser blocked copying. Use Download, or select the Markdown source below.</p>}

      {!disease ? (
        <EmptyState title="Choose a disease to build a brief">
          <p>The brief is assembled from your current workspace. Pick a disease, select a candidate and look up evidence to fill it in.</p>
        </EmptyState>
      ) : (
        <>
          <div className="segmented" role="group" aria-label="Brief view">
            <button type="button" aria-pressed={!showSource} onClick={() => setShowSource(false)}>
              Preview
            </button>
            <button type="button" aria-pressed={showSource} onClick={() => setShowSource(true)}>
              Markdown source
            </button>
          </div>
          {showSource ? (
            <pre className="brief-source" tabIndex={0}>
              {markdown}
            </pre>
          ) : (
            <article className="brief-preview">
              <h2 className="brief-title">{doc.title}</h2>
              <p className="meta-text">Generated {doc.generatedAt}</p>
              {doc.sections.map((section, index) => (
                <section key={section.title} className="brief-section">
                  <h3>
                    <span className="brief-num">{index + 1}</span> {section.title}
                  </h3>
                  {section.blocks.map((block, blockIndex) => {
                    if (block.kind === "paragraph") return <p key={blockIndex}>{block.text}</p>;
                    if (block.kind === "note") return <p key={blockIndex} className="brief-note">{block.text}</p>;
                    if (block.kind === "list")
                      return (
                        <ul key={blockIndex}>
                          {block.items.map((item, itemIndex) => (
                            <li key={itemIndex}>{item}</li>
                          ))}
                        </ul>
                      );
                    return (
                      <div className="table-wrap" key={blockIndex}>
                        <table className="data-table">
                          <thead>
                            <tr>
                              {block.header.map((cell) => (
                                <th key={cell} scope="col">
                                  {cell}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {block.rows.map((row, rowIndex) => (
                              <tr key={rowIndex}>
                                {row.map((cell, cellIndex) => (
                                  <td key={cellIndex}>{cell}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    );
                  })}
                </section>
              ))}
            </article>
          )}
        </>
      )}
    </div>
  );
}
