/** Optional, privacy-conscious usage counts.
 *
 * Does nothing unless VITE_PLAUSIBLE_DOMAIN is set at build time. When it is, the Plausible script (no cookies, no
 * personal data, no cross-site tracking) is loaded and these named events are sent. Event properties never contain
 * what a person typed: no disease names, no drug names, no free text. */
type EventName =
  | "session_started"
  | "disease_searched"
  | "candidate_opened"
  | "evidence_opened"
  | "comparison_used"
  | "notebook_saved"
  | "brief_downloaded";

type PlausibleFn = (event: string, options?: { props?: Record<string, string> }) => void;

const domain = import.meta.env.VITE_PLAUSIBLE_DOMAIN;
let ready = false;

function setup(): void {
  if (ready || !domain || typeof document === "undefined") return;
  ready = true;
  const script = document.createElement("script");
  script.defer = true;
  script.dataset.domain = domain;
  script.src = import.meta.env.VITE_PLAUSIBLE_SRC ?? "https://plausible.io/js/script.js";
  document.head.appendChild(script);
}

export function track(event: EventName, props?: Record<string, string>): void {
  if (!domain) return;
  setup();
  try {
    const plausible = (window as unknown as { plausible?: PlausibleFn }).plausible;
    plausible?.(event, props ? { props } : undefined);
  } catch {
    // Analytics must never affect the app.
  }
}
