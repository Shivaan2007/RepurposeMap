import type { ThemeChoice } from "../../hooks/useTheme.js";
import type { View } from "../../hooks/useHashView.js";
import type { SupportedDiseaseSummary, SystemInfoResponse } from "../../lib/types.js";
import { Mark } from "../Mark.js";
import { DiseasePicker } from "./DiseasePicker.js";

const NAV: { id: View; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "candidates", label: "Candidates" },
  { id: "biology", label: "Biology" },
  { id: "targets", label: "Targets" },
  { id: "evidence", label: "Evidence" },
  { id: "compare", label: "Compare" },
  { id: "notebook", label: "Notebook" },
  { id: "brief", label: "Research brief" },
];

export type Health = "ok" | "wait" | "bad";

export function healthOf(systemInfo: SystemInfoResponse | null, error: string | null, waking: boolean): { state: Health; text: string } {
  if (error) return { state: "bad", text: "API unreachable" };
  if (systemInfo) return { state: "ok", text: "API connected" };
  return { state: "wait", text: waking ? "API waking up" : "Checking API" };
}

export function Sidebar({
  supported,
  disease,
  busy,
  recent,
  onDisease,
  view,
  onView,
  counts,
  health,
  theme,
  onTheme,
  open,
  onClose,
}: {
  supported: SupportedDiseaseSummary[] | null;
  disease: string;
  busy: boolean;
  recent: string[];
  onDisease: (name: string) => void;
  view: View;
  onView: (view: View) => void;
  counts: Partial<Record<View, number>>;
  health: { state: Health; text: string };
  theme: ThemeChoice;
  onTheme: () => void;
  open: boolean;
  onClose: () => void;
}) {
  return (
    <aside className={`sidebar${open ? " is-open" : ""}`} id="sidebar" aria-label="Workspace">
      <button type="button" className="brand" onClick={() => onView("home")} aria-label="RepurposeMap home">
        <Mark />
        <span className="brand-text">
          <span className="brand-name">RepurposeMap</span>
          <span className="brand-sub">Drug-repurposing research workspace</span>
        </span>
      </button>

      <section className="nav-group" aria-label="Workspace">
        <h2 className="nav-title">Workspace</h2>
        <DiseasePicker supported={supported} disease={disease} busy={busy} recent={recent} onSelect={(name) => { onDisease(name); onClose(); }} />
      </section>

      <nav className="nav-group" aria-label="Research">
        <h2 className="nav-title">Research</h2>
        <ul className="nav-list">
          {NAV.map((item, index) => (
            <li key={item.id}>
              <button type="button" className="nav-link" aria-current={view === item.id ? "page" : undefined} onClick={() => { onView(item.id); onClose(); }}>
                <span className="nav-step" aria-hidden="true">
                  {index + 1}
                </span>
                <span className="nav-label">{item.label}</span>
                {counts[item.id] ? <span className="nav-count">{counts[item.id]}</span> : null}
              </button>
            </li>
          ))}
        </ul>
      </nav>

      <div className="sidebar-foot">
        <button type="button" className="nav-link nav-link-quiet" aria-current={view === "system" ? "page" : undefined} onClick={() => { onView("system"); onClose(); }}>
          <span className={`status-dot is-${health.state}`} aria-hidden="true" />
          <span className="nav-label">{health.text}</span>
          <span className="nav-hint">Provenance</span>
        </button>
        <button type="button" className="nav-link nav-link-quiet" aria-current={view === "about" ? "page" : undefined} onClick={() => { onView("about"); onClose(); }}>
          <span className="nav-label">How well does it work?</span>
        </button>
        <button type="button" className="nav-link nav-link-quiet" onClick={onTheme} aria-label={`Colour theme: ${theme}. Click to change.`}>
          <span className="nav-label">Theme: {theme}</span>
        </button>
      </div>
    </aside>
  );
}
