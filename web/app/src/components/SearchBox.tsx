import { useEffect, useId, useState } from "react";
import type { FormEvent } from "react";

/** One search box for a disease or condition. Names that already have a ranking are offered as completions. */
export function SearchBox({
  initial = "",
  options,
  busy = false,
  onSearch,
  large = false,
}: {
  initial?: string;
  options: string[];
  busy?: boolean;
  onSearch: (name: string) => void;
  large?: boolean;
}) {
  const [draft, setDraft] = useState(initial);
  const listId = useId();

  useEffect(() => {
    setDraft(initial);
  }, [initial]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = draft.trim();
    if (trimmed.length > 0) onSearch(trimmed);
  }

  return (
    <form className={`searchbox${large ? " searchbox-large" : ""}`} onSubmit={submit} role="search">
      <label htmlFor={`${listId}-input`} className="visually-hidden">
        Disease or condition
      </label>
      <input
        id={`${listId}-input`}
        type="search"
        list={listId}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        placeholder="Search a disease or condition, e.g. breast cancer"
        autoComplete="off"
        disabled={busy}
      />
      <datalist id={listId}>
        {options.map((name) => (
          <option key={name} value={name} />
        ))}
      </datalist>
      <button type="submit" className="button button-primary" disabled={busy || draft.trim().length === 0}>
        Search
      </button>
    </form>
  );
}
