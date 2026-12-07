"""ml/scripts/check_serving_bundles.py on small synthetic bundles."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_serving_bundles.py"
spec = importlib.util.spec_from_file_location("check_serving_bundles", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _step(src, rel, disp, tgt):
    return {
        "source_id": src, "source_name": src, "source_type": "x", "relation": rel, "display_relation": disp,
        "target_id": tgt, "target_name": tgt, "target_type": "y",
    }


def _write(directory: Path, disease_id="9", paths=None, score=1.0, n=2):
    directory.mkdir(parents=True, exist_ok=True)
    candidates = [
        {"drug_id": f"d{i}", "drug_name": f"Drug {i}", "rank": i + 1, "score": score - i,
         "explanation_paths": (paths if i == 0 and paths is not None else [])}
        for i in range(n)
    ]
    bundle = {
        "schema_version": 1, "disease_id": disease_id, "disease_name": "Disease", "ranking_method": "rgcn",
        "provenance": {"ranking_method": "rgcn", "source_experiment_file": None, "source_commit": "abc"},
        "generated_at": "2026-01-01T00:00:00+00:00",
        "candidate_universe": {"description": "demo", "size": 5}, "candidates": candidates,
    }
    (directory / f"{disease_id}.json").write_text(json.dumps(bundle))


def _good_path():
    return {"steps": [_step("d0", "drug_protein", "target", "p"), _step("p", "disease_protein", "associated with", "9")],
            "path_score": 1.0}


def test_clean_directory_passes(tmp_path):
    _write(tmp_path, paths=[_good_path()])
    problems, stats = module.check_directory(tmp_path, expected_count=1, expected_top_k=2, baseline_dir=None)
    assert problems == [] and stats["paths"] == 1


def test_answer_relation_and_caution_hops_are_flagged(tmp_path):
    bad = {"steps": [_step("d0", "indication", "indication", "9")], "path_score": 1.0}
    side = {"steps": [_step("d0", "drug_effect", "side effect", "f"), _step("f", "disease_phenotype_positive", "phenotype present", "9")],
            "path_score": 1.0}
    _write(tmp_path, paths=[bad, side])
    problems, _ = module.check_directory(tmp_path, expected_count=1, expected_top_k=2, baseline_dir=None)
    assert any("answer relation" in p for p in problems)
    assert any("caution hop" in p for p in problems)


def test_wrong_count_and_wrong_endpoints_are_flagged(tmp_path):
    wrong_end = {"steps": [_step("d0", "drug_protein", "target", "other")], "path_score": 1.0}
    _write(tmp_path, paths=[wrong_end])
    problems, _ = module.check_directory(tmp_path, expected_count=105, expected_top_k=2, baseline_dir=None)
    assert any("expected 105" in p for p in problems)
    assert any("does not run drug -> disease" in p for p in problems)


def test_baseline_score_mismatch_is_flagged(tmp_path):
    _write(tmp_path / "new", score=1.0)
    _write(tmp_path / "old", score=2.0)
    problems, _ = module.check_directory(tmp_path / "new", expected_count=None, expected_top_k=2, baseline_dir=tmp_path / "old")
    assert any("differ from baseline" in p for p in problems)
    _write(tmp_path / "same", score=1.0)
    ok, _ = module.check_directory(tmp_path / "new", expected_count=None, expected_top_k=2, baseline_dir=tmp_path / "same")
    assert ok == []
