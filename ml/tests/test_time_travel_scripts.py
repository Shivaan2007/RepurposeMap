import importlib.util
import json
import sys
from pathlib import Path

import pytest
from repurposemap.evidence.clinicaltrials import ClinicalTrialsRequestError

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


collect = _load("time_travel_collect")
report = _load("time_travel_report")
rankings_mod = _load("time_travel_rankings")


def _rankings():
    entry = lambda d: {"drug_id": d, "drug_name": f"drug{d}"}
    return {"diseases": [{"disease_id": "9", "disease_name": "dis", "rgcn": [entry("1"), entry("2")], "popularity": [entry("2"), entry("3")], "random": [entry("4")]}]}


def test_unique_pairs_dedupes_across_rankers():
    assert [p["key"] for p in collect.unique_pairs(_rankings())] == ["1|9", "2|9", "3|9", "4|9"]


def test_collect_resumes_and_retries_errors(tmp_path):
    path, pairs, calls, state = tmp_path / "c.jsonl", collect.unique_pairs(_rankings()), [], {"fail": True}

    def query(pair):
        calls.append(pair["key"])
        if pair["key"] == "2|9" and state["fail"]:
            raise collect.PubMedError("boom")
        return {"prior_papers": 0, "later_papers": 1}

    first = collect.collect(pairs, path, "2026-11-28", query, sleep=lambda s: None, log=lambda m: None)
    assert first["2|9"]["error"] and first["1|9"]["later_papers"] == 1
    calls.clear()
    state["fail"] = False
    second = collect.collect(pairs, path, "2026-11-28", query, sleep=lambda s: None, log=lambda m: None)
    assert calls == ["2|9"] and "error" not in second["2|9"]


def test_collect_refuses_other_as_of(tmp_path):
    path = tmp_path / "c.jsonl"
    collect.collect([], path, "2026-11-28", lambda p: {}, log=lambda m: None)
    with pytest.raises(SystemExit):
        collect.collect([], path, "2027-01-01", lambda p: {}, log=lambda m: None)


def test_report_classifies_and_verdict():
    r = _rankings()
    pubmed = {f"{d}|9": {"key": f"{d}|9", "prior_papers": 0, "later_papers": 1 if d in "12" else 0} for d in "1234"}
    pubmed["3|9"]["prior_papers"] = 5
    trials = {f"{d}|9": {"key": f"{d}|9", "prior_trials": 0, "later_trials": 0} for d in "1234"}
    s = report.analyse(r, pubmed, trials)
    assert s["methods"]["rgcn"]["new"] == 2 and s["methods"]["rgcn"]["hits"] == 2
    assert s["methods"]["popularity"]["prior"] == 1 and s["methods"]["popularity"]["hits"] == 1
    assert "No evidence" in report.verdict("rgcn", "popularity", s["comparisons"]["rgcn_minus_popularity"])
    assert "R-GCN" in report.render(s, "2026-11-28")


def test_missing_collection_is_error():
    assert report.pair_evidence({}, {}, "x").error


def test_popularity_degrees_counts_head_or_tail():
    class Idx:
        id_to_index = {"a": 0, "b": 1}

    out = rankings_mod.popularity_degrees([(0, 0, 5), (5, 0, 0), (1, 0, 5)], Idx, ["a", "b"])
    assert out == {"a": 2, "b": 1}


def test_trial_names_are_sent_as_quoted_phrases():
    assert collect.quoted("N-[(2S)-x]") == '"N-[(2S)-x]"'
    assert collect.quoted('a "b" c') == '"a  b  c"'


def test_restrict_splits_original_and_added_diseases():
    rankings = {"n_diseases": 3, "diseases": [{"disease_id": "1"}, {"disease_id": "2"}, {"disease_id": "3"}]}
    assert [d["disease_id"] for d in report.restrict(rankings, include={"1", "2"})["diseases"]] == ["1", "2"]
    assert [d["disease_id"] for d in report.restrict(rankings, exclude={"1", "2"})["diseases"]] == ["3"]
    assert report.restrict(rankings, exclude={"1"})["n_diseases"] == 2


def test_extension_report_has_the_three_analyses_and_the_exploratory_warning():
    r = _rankings()
    pubmed = {f"{d}|9": {"key": f"{d}|9", "prior_papers": 0, "later_papers": 1} for d in "1234"}
    trials = {f"{d}|9": {"key": f"{d}|9", "prior_trials": 0, "later_trials": 0} for d in "1234"}
    summary = report.analyse(r, pubmed, trials)
    text = report.render_extension({"original": summary, "added": summary, "all": summary}, "2026-11-28")
    assert "Original 50 diseases" in text and "50 added diseases" in text and "All 100 diseases" in text
    assert "exploratory" in text and "Amendment 2" in text


def test_a_rejected_query_is_not_retried_but_a_rate_limit_is():
    sleeps, calls = [], []

    def rejected():
        calls.append(1)
        raise ClinicalTrialsRequestError("bad name", status=400)

    assert "error" in collect._with_retries(rejected, sleeps.append) and len(calls) == 1 and sleeps == []

    calls.clear()

    def limited():
        calls.append(1)
        raise ClinicalTrialsRequestError("slow down", status=429, retry_after="1")

    assert "error" in collect._with_retries(limited, sleeps.append) and len(calls) == collect.RETRIES + 1
