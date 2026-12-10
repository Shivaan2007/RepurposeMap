import { useRef } from "react";
import type { KeyboardEvent, ReactNode } from "react";

/** A horizontal bar whose length is value / max, drawn from zero. The caller says what the number means; the bar never rescales to exaggerate a gap. */
export function ScoreBar({ value, max, label, tone = "accent" }: { value: number; max: number; label: string; tone?: "accent" | "ink" }) {
  const fraction = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0;
  return (
    <span className={`bar bar-${tone}`} role="img" aria-label={label}>
      <span className="bar-fill" style={{ transform: `scaleX(${fraction})` }} />
    </span>
  );
}

/** A bar centred on zero for values reported on a -1..+1 scale. */
export function DivergingBar({ value, label }: { value: number; label: string }) {
  const clamped = Math.max(-1, Math.min(1, value));
  return (
    <span className="bar bar-diverging" role="img" aria-label={label}>
      <span className="bar-axis" />
      <span className={`bar-fill ${clamped < 0 ? "bar-neg" : "bar-pos"}`} style={{ transform: `scaleX(${Math.abs(clamped)})` }} />
    </span>
  );
}

export type FlagTone = "neutral" | "ok" | "caution" | "danger" | "accent";

/** A small label. Colour is reserved for meaning: ok = confirmed or healthy, caution = incomplete or needs care, danger = real safety or error significance. */
export function Flag({ children, tone = "neutral", title }: { children: ReactNode; tone?: FlagTone; title?: string }) {
  return (
    <span className={`flag flag-${tone}`} title={title}>
      {children}
    </span>
  );
}

export interface TabSpec<Id extends string> {
  id: Id;
  label: string;
  count?: number | null;
}

export function Tabs<Id extends string>({ tabs, active, onChange, label, idPrefix }: { tabs: TabSpec<Id>[]; active: Id; onChange: (id: Id) => void; label: string; idPrefix: string }) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const last = tabs.length - 1;
    const next = event.key === "ArrowRight" ? (index === last ? 0 : index + 1) : event.key === "ArrowLeft" ? (index === 0 ? last : index - 1) : event.key === "Home" ? 0 : event.key === "End" ? last : null;
    if (next === null) return;
    event.preventDefault();
    const target = tabs[next];
    if (target) {
      onChange(target.id);
      refs.current[target.id]?.focus();
    }
  }
  return (
    <div className="tabs" role="tablist" aria-label={label}>
      {tabs.map((tab, index) => (
        <button
          key={tab.id}
          ref={(node) => {
            refs.current[tab.id] = node;
          }}
          type="button"
          role="tab"
          id={`${idPrefix}-tab-${tab.id}`}
          aria-controls={`${idPrefix}-panel-${tab.id}`}
          aria-selected={tab.id === active}
          tabIndex={tab.id === active ? 0 : -1}
          className="tab"
          onClick={() => onChange(tab.id)}
          onKeyDown={(event) => onKeyDown(event, index)}
        >
          {tab.label}
          {tab.count !== undefined && tab.count !== null ? <span className="tab-count">{tab.count}</span> : null}
        </button>
      ))}
    </div>
  );
}

/** Placeholder rows while a request is in flight: same height as real rows, so nothing jumps when data arrives. */
export function Skeleton({ rows = 5, label }: { rows?: number; label: string }) {
  return (
    <div className="skeleton" role="status" aria-label={label}>
      <span className="visually-hidden">{label}</span>
      {Array.from({ length: rows }, (_, index) => (
        <span key={index} className="skeleton-row" style={{ width: `${96 - index * 6}%` }} />
      ))}
    </div>
  );
}

export function PageHead({ eyebrow, title, lede, actions }: { eyebrow?: string; title: string; lede?: string; actions?: ReactNode }) {
  return (
    <header className="page-head">
      <div className="page-head-text">
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h1 className="page-title">{title}</h1>
        {lede ? <p className="lede">{lede}</p> : null}
      </div>
      {actions ? <div className="page-actions">{actions}</div> : null}
    </header>
  );
}

export function Notice({ tone = "neutral", title, children }: { tone?: "neutral" | "caution" | "danger"; title?: string; children: ReactNode }) {
  return (
    <div className={`notice notice-${tone}`} role={tone === "danger" ? "alert" : "status"}>
      {title ? <p className="notice-title">{title}</p> : null}
      <div className="notice-body">{children}</div>
    </div>
  );
}

/** A deliberate empty state: says what is missing and what can still be done. */
export function EmptyState({ title, children, actions }: { title: string; children?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="empty-state">
      <h2 className="empty-title">{title}</h2>
      {children ? <div className="empty-body">{children}</div> : null}
      {actions ? <div className="empty-actions">{actions}</div> : null}
    </div>
  );
}

export function Section({ title, aside, children, id }: { title: string; aside?: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section className="section" aria-labelledby={id}>
      <div className="section-head">
        <h2 className="section-title" id={id}>
          {title}
        </h2>
        {aside ? <div className="section-aside">{aside}</div> : null}
      </div>
      {children}
    </section>
  );
}

/** Explains why a lookup failed in terms a researcher can act on. */
export function describeLookupFailure(error: unknown, what: string): string {
  const message = error instanceof Error ? error.message : "";
  if (/timeout|timed out|abort/i.test(message)) return `The ${what} lookup timed out. The source may be slow; try again in a moment.`;
  if (/failed to fetch|networkerror|load failed/i.test(message)) return `The browser could not reach the RepurposeMap API for the ${what} lookup. Check your connection, or the API may be waking up; try again in a minute.`;
  return `The ${what} lookup did not complete. Try again in a moment.`;
}
