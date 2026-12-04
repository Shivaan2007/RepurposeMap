import { useCallback, useEffect, useState } from "react";

export const VIEWS = ["candidates", "biology", "targets", "evidence", "compare", "notebook"] as const;
export type View = (typeof VIEWS)[number];

function fromHash(): View {
  const raw = window.location.hash.replace(/^#\/?/, "");
  return (VIEWS as readonly string[]).includes(raw) ? (raw as View) : "candidates";
}

/** Which workspace view is showing, kept in the URL hash so a view can be
 * linked to and the browser's back button works. */
export function useHashView(): [View, (view: View) => void] {
  const [view, setViewState] = useState<View>(fromHash);

  useEffect(() => {
    const onChange = () => setViewState(fromHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const setView = useCallback((next: View) => {
    if (window.location.hash !== `#/${next}`) window.location.hash = `/${next}`;
    setViewState(next);
  }, []);

  return [view, setView];
}
