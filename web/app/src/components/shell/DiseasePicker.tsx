import { useEffect, useId, useMemo, useRef, useState } from "react";

import type { SupportedDiseaseSummary } from "../../lib/types.js";
import { suggest } from "../../lib/suggest.js";

const EXAMPLE_PREFERENCE = ["breast neoplasm", "schizophrenia", "glioma", "tyrosinemia"];
const BROWSE_LIMIT = 8;

export function exampleDiseases(supported: SupportedDiseaseSummary[], count = 4): string[] {
  const names = supported.map((item) => item.disease_name);
  const preferred = EXAMPLE_PREFERENCE.flatMap((wanted) => names.filter((name) => name.toLowerCase() === wanted));
  return [...new Set([...preferred, ...names])].slice(0, count);
}

type Option = { key: string; label: string; group: string; value: string; ranked: boolean };

/** Disease combobox: type to filter, arrow keys to move, Enter to choose. Typing a name with no ranking still searches it,
 * and says plainly what that means. */
export function DiseasePicker({
  supported,
  disease,
  busy,
  recent,
  onSelect,
}: {
  supported: SupportedDiseaseSummary[] | null;
  disease: string;
  busy: boolean;
  recent: string[];
  onSelect: (name: string) => void;
}) {
  const id = useId();
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const [browseAll, setBrowseAll] = useState(false);
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const names = useMemo(() => (supported ?? []).map((item) => item.disease_name), [supported]);
  const rankedLookup = useMemo(() => new Set(names.map((name) => name.toLowerCase())), [names]);
  const current = supported?.find((item) => item.disease_name.toLowerCase() === disease.toLowerCase());

  const options: Option[] = useMemo(() => {
    const needle = text.trim().toLowerCase();
    const make = (name: string, group: string): Option => ({ key: `${group}:${name}`, label: name, group, value: name, ranked: rankedLookup.has(name.toLowerCase()) });
    if (needle.length > 0) {
      const starts = names.filter((name) => name.toLowerCase().startsWith(needle));
      const contains = names.filter((name) => !starts.includes(name) && name.toLowerCase().includes(needle));
      return [...starts, ...contains].slice(0, 12).map((name) => make(name, "Matches with a ranking"));
    }
    if (browseAll) return names.map((name) => make(name, `All ${names.length} ranked diseases`));
    const shownRecent = recent.slice(0, 4).map((name) => make(name, "Recent"));
    const examples = exampleDiseases(supported ?? []).filter((name) => !shownRecent.some((item) => item.value.toLowerCase() === name.toLowerCase()));
    return [...shownRecent, ...examples.map((name) => make(name, "Examples"))];
  }, [text, browseAll, names, recent, supported, rankedLookup]);

  const typedNeedsSearch = text.trim().length > 0 && !rankedLookup.has(text.trim().toLowerCase());
  const total = options.length + (typedNeedsSearch ? 1 : 0);

  useEffect(() => setActive(0), [text, browseAll, open]);
  useEffect(() => {
    function away(event: MouseEvent) {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, []);

  function choose(name: string) {
    const trimmed = name.trim();
    if (trimmed.length === 0) return;
    setText("");
    setOpen(false);
    setBrowseAll(false);
    onSelect(trimmed);
  }

  function onKeyDown(event: React.KeyboardEvent<HTMLInputElement>) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setOpen(true);
      setActive((index) => Math.min(index + 1, Math.max(total - 1, 0)));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive((index) => Math.max(index - 1, 0));
    } else if (event.key === "Escape") {
      setOpen(false);
    } else if (event.key === "Enter") {
      event.preventDefault();
      const option = options[active];
      if (option && (open || text.trim().length === 0)) choose(option.value);
      else if (text.trim().length > 0) choose(text);
    }
  }

  const listId = `${id}-list`;
  let lastGroup = "";
  const suggestion = typedNeedsSearch ? (suggest(text.trim(), names)[0] ?? null) : null;

  return (
    <div className="picker" ref={rootRef}>
      <div className="picker-current" aria-live="polite">
        <span className="picker-label">Disease</span>
        {disease ? (
          <>
            <span className="picker-name">{disease}</span>
            <span className={`status-text ${current ? "is-ok" : "is-caution"}`}>
              <span className="status-dot" aria-hidden="true" />
              {current ? "Ranking available" : "No ranking for this disease"}
            </span>
          </>
        ) : (
          <span className="picker-empty">None selected</span>
        )}
      </div>

      <label className="visually-hidden" htmlFor={`${id}-input`}>
        Search for a disease
      </label>
      <input
        id={`${id}-input`}
        className="picker-input"
        type="text"
        role="combobox"
        aria-expanded={open}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={open && total > 0 ? `${id}-opt-${active}` : undefined}
        value={text}
        placeholder={disease ? "Change disease" : "Search a disease"}
        autoComplete="off"
        disabled={busy}
        onFocus={() => setOpen(true)}
        onChange={(event) => {
          setText(event.target.value);
          setOpen(true);
        }}
        onKeyDown={onKeyDown}
      />

      {open && !busy && (
        <div className="picker-pop">
          <ul id={listId} role="listbox" aria-label="Diseases" className="picker-list">
            {options.map((option, index) => {
              const heading = option.group !== lastGroup ? option.group : null;
              lastGroup = option.group;
              return (
                <li key={option.key} role="presentation">
                  {heading ? <span className="picker-group">{heading}</span> : null}
                  <span
                    id={`${id}-opt-${index}`}
                    role="option"
                    aria-selected={index === active}
                    className={`picker-option${index === active ? " is-active" : ""}`}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => choose(option.value)}
                  >
                    {option.label}
                    {option.value.toLowerCase() === disease.toLowerCase() ? <span className="picker-tag">current</span> : null}
                  </span>
                </li>
              );
            })}
            {typedNeedsSearch && (
              <li role="presentation">
                <span className="picker-group">No ranking found for this text</span>
                <span id={`${id}-opt-${options.length}`} role="option" aria-selected={active === options.length} className={`picker-option${active === options.length ? " is-active" : ""}`} onMouseDown={(event) => event.preventDefault()} onClick={() => choose(text)}>
                  Search "{text.trim()}" anyway
                </span>
                <span className="picker-hint">
                  {suggestion ? (
                    <>
                      Did you mean{" "}
                      <button type="button" className="text-button" onMouseDown={(event) => event.preventDefault()} onClick={() => choose(suggestion)}>
                        {suggestion}
                      </button>
                      ?{" "}
                    </>
                  ) : null}
                  Without a ranking you still get genes, targets and evidence.
                </span>
              </li>
            )}
            {options.length === 0 && !typedNeedsSearch && <li className="picker-hint">No diseases to show.</li>}
          </ul>
          {text.trim().length === 0 && names.length > BROWSE_LIMIT && (
            <button type="button" className="picker-browse" onMouseDown={(event) => event.preventDefault()} onClick={() => setBrowseAll((value) => !value)}>
              {browseAll ? "Show fewer" : `Browse all ${names.length} ranked diseases`}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
