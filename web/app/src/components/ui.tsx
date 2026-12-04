import type { ReactNode } from "react";

/** A horizontal bar whose length is value / max, drawn from zero. The caller
 * says what the number means; the bar never rescales to exaggerate a gap. */
export function ScoreBar({ value, max, label, tone = "signal" }: { value: number; max: number; label: string; tone?: "signal" | "ink" }) {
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
  const side = clamped < 0 ? "neg" : "pos";
  return (
    <span className="bar bar-diverging" role="img" aria-label={label}>
      <span className="bar-axis" />
      <span className={`bar-fill bar-${side}`} style={{ transform: `scaleX(${Math.abs(clamped)})` }} />
    </span>
  );
}

export type ChipTone = "plain" | "ok" | "warn" | "bad" | "signal";

export function Chip({ children, tone = "plain", title }: { children: ReactNode; tone?: ChipTone; title?: string }) {
  return (
    <span className={`chip chip-${tone}`} title={title}>
      {children}
    </span>
  );
}

export interface TabSpec<Id extends string> {
  id: Id;
  label: string;
  count?: number;
}

export function Tabs<Id extends string>({
  tabs,
  active,
  onChange,
  label,
}: {
  tabs: TabSpec<Id>[];
  active: Id;
  onChange: (id: Id) => void;
  label: string;
}) {
  return (
    <div className="tabs" role="tablist" aria-label={label}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          aria-selected={tab.id === active}
          className="tab"
          onClick={() => onChange(tab.id)}
        >
          {tab.label}
          {tab.count !== undefined ? <span className="tab-count">{tab.count}</span> : null}
        </button>
      ))}
    </div>
  );
}

/** Placeholder rows while a request is in flight: same height as real rows, so nothing jumps when data arrives. */
export function Skeleton({ rows = 5, label }: { rows?: number; label: string }) {
  return (
    <div className="skeleton" role="status" aria-label={label}>
      {Array.from({ length: rows }, (_, index) => (
        <span key={index} className="skeleton-row" style={{ width: `${92 - index * 7}%` }} />
      ))}
    </div>
  );
}

export function ViewHeader({ title, lede, children }: { title: string; lede: string; children?: ReactNode }) {
  return (
    <header className="view-header">
      <div>
        <h2>{title}</h2>
        <p className="lede">{lede}</p>
      </div>
      {children}
    </header>
  );
}

export function Notice({ tone = "plain", children }: { tone?: "plain" | "warn" | "bad"; children: ReactNode }) {
  return <p className={`notice notice-${tone}`}>{children}</p>;
}
