import { useCallback, useRef, useState } from "react";

export type LookupState<T> =
  | { phase: "idle" }
  | { phase: "loading" }
  | { phase: "error"; message: string }
  | { phase: "done"; result: T };

// Results are kept for the life of the page, keyed by namespace and request, so
// switching between workspace views does not repeat a lookup that already
// answered. A reload clears it. Nothing is written to disk or sent anywhere.
const results = new Map<string, unknown>();
const lastKey = new Map<string, string>();

function restore<T>(namespace: string): { state: LookupState<T>; key: string | null } {
  const key = lastKey.get(namespace) ?? null;
  if (key !== null && results.has(`${namespace}:${key}`)) {
    return { state: { phase: "done", result: results.get(`${namespace}:${key}`) as T }, key };
  }
  return { state: { phase: "idle" }, key: null };
}

export function useLookup<T>(namespace: string) {
  const initial = useRef(restore<T>(namespace)).current;
  const [state, setState] = useState<LookupState<T>>(initial.state);
  const [key, setKey] = useState<string | null>(initial.key);
  const token = useRef(0);

  const run = useCallback(
    async (
      requestKey: string,
      fetcher: () => Promise<T>,
      describeError: (error: unknown) => string,
      // A result that is only partly good (for example a source that did not answer) is shown but never reused,
      // so asking again really asks again.
      reusable: (result: T) => boolean = () => true,
    ) => {
      const mine = ++token.current;
      setKey(requestKey);
      lastKey.set(namespace, requestKey);
      const cacheKey = `${namespace}:${requestKey}`;
      if (results.has(cacheKey)) {
        setState({ phase: "done", result: results.get(cacheKey) as T });
        return;
      }
      setState({ phase: "loading" });
      try {
        const result = await fetcher();
        if (reusable(result)) results.set(cacheKey, result);
        else results.delete(cacheKey);
        if (mine === token.current) setState({ phase: "done", result });
      } catch (error) {
        if (mine === token.current) setState({ phase: "error", message: describeError(error) });
      }
    },
    [namespace],
  );

  return { state, key, run };
}

/** A previously fetched result, if any, without triggering a request. */
export function peekLookup<T>(namespace: string, requestKey: string): T | undefined {
  return results.get(`${namespace}:${requestKey}`) as T | undefined;
}

/** Store a result fetched elsewhere so other views can reuse it. */
export function storeLookup<T>(namespace: string, requestKey: string, result: T): void {
  results.set(`${namespace}:${requestKey}`, result);
}
