"""Evaluator deterministic checks (#30) and evaluation.md generator (#33)."""

import copy
import csv
import json

import pytest

from campaign_agent.data import DataStore, load_requests
from campaign_agent.io.output import HEADER
from campaign_agent.paths import DATASET_DIR, SAMPLE_REQUESTS_PATH
from evaluation import main as eval_main
from evaluation.checks import (
    CaseContext,
    CheckResult,
    evaluate_case,
    register_provider,
    verdict_for,
)
from evaluation import checks as checks_mod
from evaluation.report import render_markdown, run_evaluation
from evaluation.rows import OutputRow, load_output

SAMPLE_OUT = DATASET_DIR / "sample_output.csv"


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def requests():
    return {q.case_id: q for q in load_requests(SAMPLE_REQUESTS_PATH)}


@pytest.fixture(scope="module")
def sample_rows():
    rows, problems = load_output(SAMPLE_OUT)
    assert not problems
    return {k: v[0] for k, v in rows.items()}


def mutate(row: OutputRow, **cols) -> OutputRow:
    """Copy of ``row`` with raw cells replaced; callables receive the parsed JSON / raw string."""
    raw = dict(row.raw)
    for col, v in cols.items():
        if callable(v):
            cur = json.loads(raw[col]) if col.endswith("_json") else raw[col]
            v = v(copy.deepcopy(cur))
        raw[col] = json.dumps(v, separators=(",", ":")) if col.endswith("_json") else str(v)
    return OutputRow.from_raw(raw)


def run(store, requests, case_id, row, **kw):
    return evaluate_case(CaseContext(requests[case_id], row, store, **kw))


def status_of(verdict, name):
    return {r.name: r for r in verdict.results}[name].status


def test_all_samples_pass(store, requests, sample_rows):
    assert len(requests) == 37
    bad = {}
    for cid, q in requests.items():
        v = run(store, requests, cid, sample_rows[cid])
        if v.verdict != "pass":
            bad[cid] = [(r.name, r.status, r.detail) for r in v.results if r.status in ("fail", "warn")]
    assert not bad


def test_ineligible_scope_allocation(store, requests, sample_rows):
    def edit(a):
        a[0]["scope"]["scope_id"] = "scope_35"  # ineligible Chicago audience
        return a

    v = run(store, requests, "case_02", mutate(sample_rows["case_02"], allocations_json=edit))
    assert v.verdict == "fail"
    assert status_of(v, "allocation_eligible_scope") == "fail"


def test_over_cap_allocation(store, requests, sample_rows):
    def edit(a):
        a[0]["allocation_usd"] = 90  # scope_54 cap is 77
        return a

    v = run(store, requests, "case_02", mutate(sample_rows["case_02"], allocations_json=edit, unallocated_budget_usd="4"))
    assert v.verdict == "fail"
    assert status_of(v, "allocation_within_caps") == "fail"
    assert status_of(v, "unallocated_reconciles") == "pass"


def test_pending_secondary_funded(store, requests, sample_rows):
    def edit(a):
        a[1]["ad_variant_id"] = "ad_12"  # scope_29: ad_12's uninstall report is still pending
        return a

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], allocations_json=edit))
    assert v.verdict == "fail"
    assert status_of(v, "funded_secondary_limit") == "fail"


def test_failing_secondary_funded(store, requests, sample_rows):
    def edit(a):
        a[0]["ad_variant_id"] = "ad_13"  # Boston video: 12% uninstalls > 10%
        return a

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], allocations_json=edit))
    assert status_of(v, "funded_secondary_limit") == "fail"


def test_unallocated_mismatch(store, requests, sample_rows):
    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], unallocated_budget_usd="40"))
    assert v.verdict == "fail"
    assert status_of(v, "unallocated_reconciles") == "fail"


def test_post_cutoff_citation(store, requests, sample_rows):
    def edit(refs):
        refs.append({"source_id": "secondary-report_05", "detail": "Seattle text had 0 uninstalls of 28."})
        return refs

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], evidence_refs_json=edit))
    assert v.verdict == "fail"
    r = {x.name: x for x in v.results}["citations_before_cutoff"]
    assert r.status == "fail" and "secondary-report_05" in r.source_ids


def test_post_cutoff_id_in_free_text(store, requests, sample_rows):
    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], rationale="Text passes (see secondary-report_05)."))
    assert v.verdict == "fail"
    assert status_of(v, "free_text_before_cutoff") == "fail"


def test_wrong_metric_value(store, requests, sample_rows):
    def edit(m):
        m[0]["primary"]["value"] = 7.5
        return m

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], decision_metrics_json=edit))
    assert v.verdict == "partial"
    assert status_of(v, "metric_values") == "fail"


def test_wrong_meets_limit_and_status(store, requests, sample_rows):
    def edit(m):
        m[3]["secondary"].update(status="confirmed", value=2.0, meets_limit=True)  # really pending
        return m

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], decision_metrics_json=edit))
    assert status_of(v, "metric_status") == "fail"
    assert status_of(v, "metric_limit_check") == "fail"


def test_peer_ad_funded(store, requests, sample_rows):
    def edit(a):
        a[0]["ad_variant_id"] = "ad_17"  # peer ad benchmarking campaign_03
        return a

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], allocations_json=edit))
    assert v.verdict == "fail"
    assert status_of(v, "allocation_campaign_ad") == "fail"


def test_missing_evidence_and_unknown_source(store, requests, sample_rows):
    def edit(refs):
        refs = [r for r in refs if r["source_id"] not in ("outcome-report_02", "case_01")]
        refs.append({"source_id": "outcome-report_99999", "detail": "made up"})
        return refs

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], evidence_refs_json=edit))
    assert status_of(v, "evidence_refs_valid") == "fail"
    assert status_of(v, "request_cited") == "fail"
    assert v.verdict == "partial"


def test_foreign_case_scope_cited(store, requests, sample_rows):
    def edit(refs):
        refs.append({"source_id": "scope_35", "detail": "belongs to case_02"})
        return refs

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], evidence_refs_json=edit))
    assert status_of(v, "evidence_refs_valid") == "fail"


def test_unknown_comparison_and_priced_test_fields(store, requests, sample_rows):
    def bad_cmp(c):
        c[0]["comparison_id"] = "ab-test_99"
        return c

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], comparisons_json=bad_cmp))
    assert status_of(v, "comparison_records") == "fail"

    def bad_fit(c):
        c[0]["fits_budget"] = True  # estimated 50 vs available 30
        return c

    v = run(store, requests, "case_637", mutate(sample_rows["case_637"], comparisons_json=bad_fit))
    assert status_of(v, "test_feasibility") == "fail"

    def drop_fields(c):
        for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
            c[0].pop(k)
        return c

    v = run(store, requests, "case_636", mutate(sample_rows["case_636"], comparisons_json=drop_fields))
    assert status_of(v, "test_feasibility") == "fail"


def test_placeholder_rationale(store, requests, sample_rows):
    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], rationale="TODO write the budget rationale <fill in>"))
    assert status_of(v, "no_placeholder_text") == "fail"


def test_contract_violation_is_fatal(store, requests, sample_rows):
    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], allocations_json="not json"))
    assert v.verdict == "fail"
    assert status_of(v, "contract_row") == "fail"


def test_missing_row_fails(store, requests):
    v = run(store, requests, "case_01", None)
    assert v.verdict == "fail" and status_of(v, "row_present") == "fail"


def test_zero_budget_and_ranking_warning(store, requests, sample_rows):
    # funding only a worse placement while a better passing one has room -> ranking warning
    def edit(a):
        return [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}]

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], allocations_json=edit, unallocated_budget_usd="125"))
    assert status_of(v, "objective_ranking") == "warn"
    assert v.verdict == "partial"


def test_verdict_rule():
    ok = CheckResult("a", "decision", "pass")
    assert verdict_for([ok])[0] == "pass"
    assert verdict_for([ok, CheckResult("b", "reasoning", "warn", "x")])[0] == "partial"
    assert verdict_for([ok, CheckResult("b", "evidence", "fail", "x")])[0] == "partial"
    assert verdict_for([ok, CheckResult("b", "decision", "fail", "x")])[0] == "fail"
    assert verdict_for([ok, CheckResult("citations_before_cutoff", "evidence", "fail", "x")])[0] == "fail"
    assert verdict_for([CheckResult("t", "evidence", "skip")])[0] == "pass"


def test_trace_check(store, requests, sample_rows, tmp_path):
    from evaluation.traces import load_trace

    good = tmp_path / "case_01.jsonl"
    good.write_text('{"tool":"get_brief","args":{"campaign_id":"campaign_03"}}\n'
                    '{"tool":"get_case_scopes","args":{"case_id":"case_01"}}\n')
    v = run(store, requests, "case_01", sample_rows["case_01"], trace=load_trace(good), trace_dir_given=True)
    assert status_of(v, "trace_retrieval") == "pass"
    thin = tmp_path / "case_02.json"
    thin.write_text('[{"tool":"query_performance"}]')
    v = run(store, requests, "case_02", sample_rows["case_02"], trace=load_trace(thin), trace_dir_given=True)
    assert status_of(v, "trace_retrieval") == "fail"
    assert v.verdict == "partial"
    assert status_of(run(store, requests, "case_01", sample_rows["case_01"]), "trace_retrieval") == "skip"


def test_extra_provider_extension_point(store, requests, sample_rows):
    seen = []

    def judge(ctx):
        seen.append(ctx.request.case_id)
        return [CheckResult("llm_judge", "reasoning", "warn", "stub")]

    v = evaluate_case(CaseContext(requests["case_01"], sample_rows["case_01"], store), extra_providers=[judge])
    assert seen == ["case_01"] and v.verdict == "partial"
    n = len(checks_mod._EXTRA_PROVIDERS)
    register_provider(judge)
    assert len(checks_mod._EXTRA_PROVIDERS) == n + 1
    checks_mod._EXTRA_PROVIDERS.pop()


def test_report_one_verdict_per_request(store, tmp_path):
    run_ = run_evaluation(SAMPLE_OUT, SAMPLE_REQUESTS_PATH, store=store)
    md = render_markdown(run_)
    ids = [q.case_id for q in load_requests(SAMPLE_REQUESTS_PATH)]
    sections = [ln for ln in md.splitlines() if ln.startswith("### ")]
    assert [s.split()[1] for s in sections] == ids
    assert all(s.endswith(("PASS", "PARTIAL", "FAIL")) for s in sections)
    assert "37 pass, 0 partial, 0 fail" in md
    assert "## Summary by archetype" in md and "## Summary by check" in md


def test_report_on_500_cases_all_unallocated(tmp_path, capsys):
    """Smoke run: a minimal synthetic output (everything unallocated) over the 500 scored requests."""
    reqs = load_requests(DATASET_DIR / "marketing_requests.csv")
    assert len(reqs) == 500
    out = tmp_path / "output.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for q in reqs:
            b = f"{q.budget_usd:g}"
            w.writerow([q.case_id, "[]", b, "[]", "[]", "[]",
                        json.dumps([{"source_id": q.case_id, "detail": "request"}]),
                        f"No placement is supported at the cutoff, so the {b} budget stays unallocated."])
    md_path, js = tmp_path / "evaluation.md", tmp_path / "evaluation.json"
    rc = eval_main.main(["--output", str(out), "--md", str(md_path), "--json", str(js)])
    assert rc == 0
    md = md_path.read_text(encoding="utf-8")
    sections = [ln for ln in md.splitlines() if ln.startswith("### ")]
    assert [s.split()[1] for s in sections] == [q.case_id for q in reqs]
    assert len(json.loads(js.read_text())["cases"]) == 500
    assert "500 cases" in capsys.readouterr().out
    # no allocations anywhere: no decision failure possible
    assert " — FAIL" not in md


def test_campaign_id_citation_allowed_but_foreign_campaign_flagged(store, requests, sample_rows):
    def own(refs):
        return refs + [{"source_id": "campaign_03", "detail": "Starbucks brief"}]

    assert run(store, requests, "case_01", mutate(sample_rows["case_01"], evidence_refs_json=own)).verdict == "pass"

    def foreign(refs):
        return refs + [{"source_id": "campaign_04", "detail": "other brief"}]

    v = run(store, requests, "case_01", mutate(sample_rows["case_01"], evidence_refs_json=foreign))
    assert status_of(v, "evidence_refs_valid") == "fail"
