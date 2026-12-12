"""Pipeline wiring (issue #11): build_plan, hooks, run(), CLI, store caching."""

import csv
import json
import re

import pytest

import campaign_agent.data.store as store_module
from campaign_agent import cli
from campaign_agent.data import DataStore, load_requests
from campaign_agent.io.output import validate_output
from campaign_agent.paths import SAMPLE_REQUESTS_PATH
from campaign_agent.pipeline import PipelineHooks, build_plan, ref_for_source_id, run


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def samples():
    return {r.case_id: r for r in load_requests(SAMPLE_REQUESTS_PATH)}


NO_TESTS = PipelineHooks(proposed_tests_fn=None)


def test_build_plan_shape(store, samples):
    res = build_plan(store, samples["case_01"], NO_TESTS, strict=True)
    row = res.row
    assert row.case_id == "case_01"
    assert sorted((a["ad_variant_id"], a["allocation_usd"]) for a in row.allocations) == [("ad_12", 55), ("ad_13", 110)]
    assert row.unallocated_budget_usd == 15
    assert len(row.decision_metrics) == len(res.pairs) == 4
    assert [c["status"] for c in row.comparisons] == ["analyzed"]
    assert row.comparisons[0]["comparison_id"] == "ab-test_01"
    assert res.ref_problems == []
    ids = [r["source_id"] for r in row.evidence_refs]
    assert ids[0] == "case_01" and len(ids) == len(set(ids))
    assert "ab-test_01" in ids
    assert set(res.timings) >= {"constraints", "plan", "evidence", "rationale"}


def test_counts_only_when_asked(store, samples):
    asks = next(r for r in samples.values() if build_plan(store, r, NO_TESTS).constraints.asks_for_counts)
    res = build_plan(store, asks, NO_TESTS)
    assert all("numerator" in m["secondary"] for m in res.row.decision_metrics)
    plain = build_plan(store, samples["case_02"], NO_TESTS)
    assert not plain.constraints.asks_for_counts
    assert all("numerator" not in m["secondary"] for m in plain.row.decision_metrics)


def test_proposed_tests_hook_contract(store, samples):
    entry = {
        "status": "proposed", "comparison_id": None, "arms": ["current", "variant"], "varied": ["opening"],
        "held_fixed": ["audience"], "decision_rule": "Switch if cheaper.", "estimated_cost_usd": 50,
        "available_for_test_usd": 60, "fits_budget": True, "source_ids": ["ad_12", "video-segment_02"],
    }
    seen = {}

    def fn(st, request, constraints, plan, pairs):
        seen["args"] = (request.case_id, constraints is not None, plan is not None, len(pairs))
        return [dict(entry)]

    res = build_plan(store, samples["case_01"], PipelineHooks(proposed_tests_fn=fn), strict=True)
    assert seen["args"] == ("case_01", True, True, 4)
    prop = [c for c in res.row.comparisons if c["status"] == "proposed"]
    assert len(prop) == 1 and "source_ids" not in prop[0]
    assert prop[0]["estimated_cost_usd"] == 50
    ids = {r["source_id"] for r in res.row.evidence_refs}
    assert {"ad_12", "video-segment_02"} <= ids
    assert "proposed test" in res.row.rationale  # priced test is reflected in the rationale


def test_failing_designer_cannot_break_run(store, samples):
    def boom(*a):
        raise RuntimeError("designer down")

    res = build_plan(store, samples["case_01"], PipelineHooks(proposed_tests_fn=boom))
    assert [c["status"] for c in res.row.comparisons] == ["analyzed"]
    assert any("proposed tests unavailable" in n for n in res.notes)


def test_missing_designer_module_returns_empty(store, samples, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "campaign_agent.engine.test_design":
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    res = build_plan(store, samples["case_30"])
    assert not [c for c in res.row.comparisons if c["status"] == "proposed"]


def test_creative_and_rationale_hooks_do_not_touch_numbers(store, samples):
    base = build_plan(store, samples["case_01"], NO_TESTS)
    hooks = PipelineHooks(
        proposed_tests_fn=None,
        creative_fn=lambda r: [{"ad_variant_id": "ad_13", "element": "video opening", "reference": "00:03–00:04",
                                "proposed_change": "Open with the phone shot.", "source_ids": ["video-segment_02"]}],
        rationale_fn=lambda r: "Custom prose.",
    )
    res = build_plan(store, samples["case_01"], hooks, strict=True)
    assert res.row.rationale == "Custom prose."
    assert res.row.creative_recommendations[0]["element"] == "video opening"
    assert "source_ids" not in res.row.creative_recommendations[0]
    assert "video-segment_02" in {r["source_id"] for r in res.row.evidence_refs}
    assert res.row.allocations == base.row.allocations
    assert res.row.decision_metrics == base.row.decision_metrics
    assert res.row.unallocated_budget_usd == base.row.unallocated_budget_usd


def test_ref_for_source_id_kinds(store, samples):
    req = samples["case_01"]
    for sid in ("case_01", "scope_110", "ad_12", "delivery_01", "video-segment_02", "ab-test_01", "ad-limit_01",
                "outcome-report_02", "secondary-report_01"):
        refs = ref_for_source_id(store, req, sid)
        assert refs and refs[0].source_id == sid and refs[0].detail, sid
    assert ref_for_source_id(store, req, "delivery_999999") == []


def test_rationales_are_concise_and_have_no_placeholders(store, samples):
    for req in samples.values():
        text = build_plan(store, req, NO_TESTS).row.rationale
        assert text.strip(), req.case_id
        assert not re.search(r"\{|\}|None|nan\b|TODO|placeholder|\?\?", text), (req.case_id, text)
        assert len(re.findall(r"[.!?](?:\s|$)", text)) <= 6, (req.case_id, text)
        if req.budget_usd > 0:
            assert f"${req.budget_usd:,.0f}" in text, (req.case_id, text)


def test_rationale_mentions_limit_and_pending_date(store, samples):
    text = build_plan(store, samples["case_01"], NO_TESTS).row.rationale
    assert "$180" in text and "at or below 10%" in text
    assert "Jun 8" in text and "Jun 7 decision deadline" in text


def test_run_subset_validates_only_listed_ids(tmp_path):
    out = tmp_path / "sub.csv"
    summary = run(SAMPLE_REQUESTS_PATH, out, case_ids=["case_02", "case_01"], strict_refs=True)
    assert summary.ok and summary.cases == 2
    with out.open(newline="", encoding="utf-8") as f:
        assert [r["case_id"] for r in csv.DictReader(f)] == ["case_01", "case_02"]  # request-file order
    # coverage is relaxed only when the ids are passed explicitly
    assert any("missing case_id" in p for p in validate_output(out, SAMPLE_REQUESTS_PATH))
    assert validate_output(out, SAMPLE_REQUESTS_PATH, case_ids=["case_01", "case_02"]) == []
    assert any("missing case_id case_03" in p
               for p in validate_output(out, SAMPLE_REQUESTS_PATH, case_ids=["case_01", "case_03"]))


def test_run_unknown_case_raises(tmp_path):
    with pytest.raises(KeyError):
        run(SAMPLE_REQUESTS_PATH, tmp_path / "x.csv", case_ids=["case_does_not_exist"])


def test_use_llm_without_provider_warns_and_continues(tmp_path, capsys):
    summary = run(SAMPLE_REQUESTS_PATH, tmp_path / "o.csv", case_ids=["case_01"], use_llm=True)
    assert summary.ok
    assert "no LLM provider is configured" in capsys.readouterr().err


def test_cli_main_writes_valid_file(tmp_path, capsys):
    out = tmp_path / "o.csv"
    code = cli.main(["--no-llm", "--no-traces", "--requests", str(SAMPLE_REQUESTS_PATH), "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 0, captured
    assert "cases=37" in captured.out and "output validation: OK" in captured.out
    assert validate_output(out, SAMPLE_REQUESTS_PATH) == []
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 37 and all(json.loads(r["allocations_json"]) is not None for r in rows)


def test_cli_nonzero_when_output_invalid(tmp_path, monkeypatch, capsys):
    from campaign_agent import pipeline

    def bad_rationale(*a, **k):
        return ""  # an empty rationale is invalid output

    monkeypatch.setattr(pipeline, "build_rationale", bad_rationale)
    code = cli.main(["--no-llm", "--no-traces", "--requests", str(SAMPLE_REQUESTS_PATH), "--out", str(tmp_path / "o.csv"),
                     "--cases", "case_01"])
    assert code == 1
    assert "rationale is empty" in capsys.readouterr().err


def test_cli_unknown_case_exit_2(tmp_path, capsys):
    code = cli.main(["--no-llm", "--no-traces", "--requests", str(SAMPLE_REQUESTS_PATH), "--out", str(tmp_path / "o.csv"),
                     "--cases", "case_nope"])
    assert code == 2


def test_case_bundle_is_cached(monkeypatch):
    calls = []
    real = store_module.load_all_requests

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(store_module, "load_all_requests", counting)
    with DataStore() as s:
        a = s.case_bundle("case_01")
        b = s.case_bundle("case_01")
        s.case_bundle("case_02")
        assert s.get_record("case_01") is not None
    assert a is b
    assert len(calls) == 1  # request CSVs parsed once per store
