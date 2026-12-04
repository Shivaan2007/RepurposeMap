function bigrams(text: string): string[] {
  const clean = ` ${text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim()} `;
  const out: string[] = [];
  for (let i = 0; i < clean.length - 1; i += 1) out.push(clean.slice(i, i + 2));
  return out;
}

function dice(a: string, b: string): number {
  const left = bigrams(a);
  const right = bigrams(b);
  if (left.length === 0 || right.length === 0) return 0;
  const counts = new Map<string, number>();
  for (const gram of left) counts.set(gram, (counts.get(gram) ?? 0) + 1);
  let shared = 0;
  for (const gram of right) {
    const n = counts.get(gram) ?? 0;
    if (n > 0) {
      shared += 1;
      counts.set(gram, n - 1);
    }
  }
  return (2 * shared) / (left.length + right.length);
}

/** Up to `limit` names from `options` that look like what was typed (typos, word order, partial names). An exact match is not a suggestion. */
export function suggest(typed: string, options: string[], limit = 3): string[] {
  const query = typed.trim().toLowerCase();
  if (query.length < 3) return [];
  return options
    .filter((option) => option.toLowerCase() !== query)
    .map((option) => {
      const name = option.toLowerCase();
      const contains = name.includes(query) || query.includes(name) ? 0.35 : 0;
      return { option, score: dice(query, name) + contains };
    })
    .filter((item) => item.score >= 0.4)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map((item) => item.option);
}
