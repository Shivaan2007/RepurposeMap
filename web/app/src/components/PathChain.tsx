import type { components } from "@repurposemap/api-client";

import { chainFromPath } from "../lib/pathModel.js";

type ExplanationPath = components["schemas"]["ExplanationPath"];

/** One explanation path as nodes joined by named relations, in the direction it was recorded. */
export function PathChain({ path }: { path: ExplanationPath }) {
  const { nodes, edges } = chainFromPath(path);
  const lastIndex = nodes.length - 1;
  return (
    <ol className="chain">
      {nodes.map((node, index) => {
        const role = index === 0 ? "start" : index === lastIndex ? "end" : "via";
        return (
          <li key={`${node.id}-${index}`} className="chain-part">
            {index > 0 && (
              <span className="chain-edge">
                <span className="chain-relation">{edges[index - 1]?.relation}</span>
                <span className="chain-arrow" aria-hidden="true" />
              </span>
            )}
            <span className={`chain-node chain-${role}`}>
              <span className="chain-type">{node.type}</span>
              <span className="chain-name">{node.name}</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}
