"""Pre-publish check for a directory of serving bundles (``data/serving/``).

Run after ``export_model_rankings.py`` and before committing. It never edits a
file. Exit code 0 only if every check passes.

Checks, per bundle: loads and validates against the serving schema; has
exactly ``--expected-top-k`` candidates; every explanation path starts at the
ranked drug and ends at the disease; no path uses a held-out-answer relation
(indication / contraindication / off-label use) or a caution-category hop.
Across the directory: the expected number of files, unique disease IDs, and
(with ``--baseline-dir``) that any disease present in both has the same drugs
and scores, so a re-export can be shown to come from the same checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from repurposemap.scoring.relation_policy import RelationCategory, RelationPolicy
from repurposemap.serving.loader import ServingArtifactError, _load_file

ANSWER_RELATIONS = {"indication", "contraindication", "off-label use"}


def check_directory(
    directory: Path, *, expected_count: int | None, expected_top_k: int, baseline_dir: Path | None
) -> tuple[list[str], dict]:
    problems: list[str] = []
    policy = RelationPolicy()
    files = sorted(directory.glob("*.json"))
    if expected_count is not None and len(files) != expected_count:
        problems.append(f"expected {expected_count} bundle files, found {len(files)}")

    seen: set[str] = set()
    stats = {"bundles": 0, "candidates": 0, "with_paths": 0, "paths": 0}
    for path in files:
        try:
            bundle = _load_file(path)
        except ServingArtifactError as exc:
            problems.append(f"{path.name}: {exc}")
            continue
        stats["bundles"] += 1
        if bundle.disease_id in seen:
            problems.append(f"{path.name}: duplicate disease_id {bundle.disease_id}")
        seen.add(bundle.disease_id)
        if len(bundle.candidates) != expected_top_k:
            problems.append(f"{path.name}: {len(bundle.candidates)} candidates, expected {expected_top_k}")
        for cand in bundle.candidates:
            stats["candidates"] += 1
            if cand.explanation_paths:
                stats["with_paths"] += 1
            for exp in cand.explanation_paths:
                stats["paths"] += 1
                first, last = exp.steps[0], exp.steps[-1]
                if first.source_id != cand.drug_id or last.target_id != bundle.disease_id:
                    problems.append(f"{path.name}: path for {cand.drug_name} does not run drug -> disease")
                for step in exp.steps:
                    if step.relation in ANSWER_RELATIONS:
                        problems.append(f"{path.name}: {cand.drug_name} path uses answer relation {step.relation!r}")
                    category = policy.category(step.relation, step.display_relation or "")
                    if category in (RelationCategory.CAUTION, RelationCategory.EXCLUDED):
                        problems.append(
                            f"{path.name}: {cand.drug_name} path has a {category.value} hop "
                            f"({step.relation} / {step.display_relation})"
                        )

    if baseline_dir is not None:
        for path in sorted(baseline_dir.glob("*.json")):
            other = directory / path.name
            if not other.exists():
                continue
            try:
                a, b = _load_file(path), _load_file(other)
            except ServingArtifactError as exc:
                problems.append(f"baseline compare {path.name}: {exc}")
                continue
            key = lambda bundle: [(c.drug_id, round(c.score or 0.0, 4)) for c in bundle.candidates]  # noqa: E731
            if key(a) != key(b):
                problems.append(f"{path.name}: drugs or scores differ from baseline {baseline_dir}")
    return problems, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-count", type=int, default=None)
    parser.add_argument("--expected-top-k", type=int, default=10)
    parser.add_argument("--baseline-dir", type=Path, default=None, help="a trusted earlier export to compare scores against")
    args = parser.parse_args(argv)

    problems, stats = check_directory(
        args.directory, expected_count=args.expected_count, expected_top_k=args.expected_top_k, baseline_dir=args.baseline_dir
    )
    print(
        f"{stats['bundles']} bundles, {stats['candidates']} candidates, "
        f"{stats['with_paths']} with at least one path, {stats['paths']} paths"
    )
    for problem in problems:
        print("PROBLEM:", problem)
    print("OK" if not problems else f"FAILED ({len(problems)} problem(s))")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
