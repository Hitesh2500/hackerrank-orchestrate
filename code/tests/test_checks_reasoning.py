"""Evaluator reasoning checks (#31): isolation, proposed tests, creative claims, cited reports."""

import copy
import json

import pytest

from campaign_agent.data import DataStore, load_requests
from campaign_agent.paths import DATASET_DIR, SAMPLE_REQUESTS_PATH
from evaluation import isolation
from evaluation.checks import CaseContext, evaluate_case
from evaluation.facts import CaseFacts
from evaluation.rows import OutputRow, load_output


ROOT = DATASET_DIR.parent
REQUESTS_PATH = DATASET_DIR / "marketing_requests.csv"


def mutate(row, **cols):
    raw = dict(row.raw)
    for col, v in cols.items():
        if callable(v):
            cur = json.loads(raw[col]) if col.endswith("_json") else raw[col]
            v = v(copy.deepcopy(cur))
        raw[col] = json.dumps(v, separators=(",", ":")) if col.endswith("_json") else str(v)
    return OutputRow.from_raw(raw)

SAMPLE_OUT = DATASET_DIR / "sample_output.csv"


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def requests():
    return {q.case_id: q for q in load_requests(SAMPLE_REQUESTS_PATH)}


@pytest.fixture(scope="module")
def rows():
    r, problems = load_output(SAMPLE_OUT)
    assert not problems
    return {k: v[0] for k, v in r.items()}


def run(store, requests, cid, row):
    return evaluate_case(CaseContext(requests[cid], row, store))


def res(v, name):
    return {r.name: r for r in v.results}.get(name)


def edit_cmp(status, fn):
    def _e(cs):
        for c in cs:
            if c["status"] == status:
                fn(c)
        return cs
    return _e


# ------------------------------------------------------------- isolation
def test_isolation_classifier(store):
    assert isolation.classify(store, "ab-test_01").isolated          # attachment video -> text only
    assert not isolation.classify(store, "ab-test_32").isolated      # cup composition and flavor
    assert isolation.classify(store, "ab-test_127").declared == {"cta", "media"}
    c161 = isolation.classify(store, "ab-test_161")
    assert c161.isolated and c161.element == "copy"                  # a restated return count is not contamination
    assert not isolation.classify(store, "ab-test_52").assignment_clean
    assert not isolation.classify(store, "ab-test_52").isolated


def test_non_isolated_comparison_credited_to_one_element(store, requests, rows):
    ok = run(store, requests, "case_32", rows["case_32"])
    assert res(ok, "comparison_isolation").status == "pass"

    def credit(c):
        c["finding"] = "Oolong had 18 fulfilled pickups at $2 each and won because of the cup count. The cup count drove the lift."
    v = run(store, requests, "case_32", mutate(rows["case_32"], comparisons_json=edit_cmp("analyzed", credit)))
    assert res(v, "comparison_isolation").status == "fail"
    assert v.verdict == "partial"


def test_isolated_comparison_may_credit(store, requests, rows):
    v = run(store, requests, "case_01", rows["case_01"])
    assert res(v, "comparison_isolation").status == "pass"


@pytest.mark.skipif(not (ROOT / "output.csv").exists(), reason="no scored output.csv")
def test_unpooled_arm_false_positives_fixed(store):
    reqs = {q.case_id: q for q in load_requests(REQUESTS_PATH)}
    out, _ = load_output(ROOT / "output.csv")
    for cid in ("case_52", "case_219", "case_541", "case_596"):
        if cid not in out:
            pytest.skip("case missing")
        v = evaluate_case(CaseContext(reqs[cid], out[cid][0], store))
        assert res(v, "comparison_finding_numbers").status == "pass", (cid, res(v, "comparison_finding_numbers").detail)
        assert v.verdict == "pass"


# ------------------------------------------------------------ proposed tests
def test_wrong_fits_budget(store, requests, rows):
    def flip(c):
        c["fits_budget"] = not c["fits_budget"]
    v = run(store, requests, "case_636", mutate(rows["case_636"], comparisons_json=edit_cmp("proposed", flip)))
    assert res(v, "test_feasibility").status == "fail"


def test_available_differs_from_unallocated(store, requests, rows):
    def bump(c):
        c["available_for_test_usd"] = c["available_for_test_usd"] + 5
    v = run(store, requests, "case_636", mutate(rows["case_636"], comparisons_json=edit_cmp("proposed", bump)))
    r = res(v, "test_feasibility")
    assert r.status == "fail" and "unallocated" in r.detail


def test_decision_rule_missing_secondary_limit(store, requests, rows):
    def rule(c):
        c["decision_rule"] = "Switch if the edit lowers cost per fulfilled first order after both arms settle."
    v = run(store, requests, "case_01", mutate(rows["case_01"], comparisons_json=edit_cmp("proposed", rule)))
    r = res(v, "proposed_test_decision_rule")
    assert r.status == "fail" and "secondary" in r.detail


def test_decision_rule_missing_primary(store, requests, rows):
    def rule(c):
        c["decision_rule"] = "Switch if seven-day uninstalls stay at or below 10%."
        c["decision_rule"] = "Switch when the edit is ready; uninstalls at or below 10%."
    v = run(store, requests, "case_01", mutate(rows["case_01"], comparisons_json=edit_cmp("proposed", rule)))
    assert res(v, "proposed_test_decision_rule").status == "fail"


def test_proposed_test_shape(store, requests, rows):
    def bad(c):
        c["arms"] = ["only one arm"]
        c["held_fixed"] = []
    v = run(store, requests, "case_01", mutate(rows["case_01"], comparisons_json=edit_cmp("proposed", bad)))
    assert res(v, "proposed_test_shape").status == "fail"


def test_awaiting_approval_allocations_not_reduced(store):
    reqs = {q.case_id: q for q in load_requests(REQUESTS_PATH)}
    path = ROOT / "output.csv"
    if not path.exists():
        pytest.skip("no scored output.csv")
    out, _ = load_output(path)
    cid = next((c for c, q in reqs.items() if "test is awaiting approval" in q.question and c in out
                and any(a.amount > 0 for a in out[c][0].allocations)), None)
    if cid is None:
        pytest.skip("no awaiting-approval case with allocations")
    row = out[cid][0]
    ok = evaluate_case(CaseContext(reqs[cid], row, store))
    r = res(ok, "test_awaiting_approval_allocations")
    if r is None:
        pytest.skip("case has no proposed test")
    assert r.status == "pass"

    def shrink(a):
        a[0]["allocation_usd"] = round(a[0]["allocation_usd"] - 20, 2)
        return a
    cur = row.unallocated
    bad = mutate(row, allocations_json=shrink, unallocated_budget_usd=round(cur + 20, 2))
    v = evaluate_case(CaseContext(reqs[cid], bad, store))
    assert res(v, "test_awaiting_approval_allocations").status == "fail" or res(v, "objective_ranking").status != "pass"


# ------------------------------------------------------------ creative claims
def with_creative(row, recs, refs=()):
    def ev(e):
        return e + [{"source_id": s, "detail": "segment"} for s in refs]
    return mutate(row, creative_recommendations_json=lambda _: recs, evidence_refs_json=ev)


def test_sample_timestamp_matches_segment(store, requests, rows):
    v = run(store, requests, "case_01", rows["case_01"])
    assert res(v, "creative_timestamps").status == "pass"


def test_wrong_timestamp_bounds(store, requests, rows):
    rec = json.loads(rows["case_01"].raw["creative_recommendations_json"])
    rec[0]["reference"] = "00:30\u201300:34"
    v = run(store, requests, "case_01", mutate(rows["case_01"], creative_recommendations_json=lambda _: rec))
    r = res(v, "creative_timestamps")
    assert r.status == "fail" and "video-segment_02" in r.detail


def test_timestamp_segment_of_other_campaign(store, requests, rows):
    rec = json.loads(rows["case_01"].raw["creative_recommendations_json"])
    rec[0]["source_id"] = "video-segment_03"  # delivery_45 belongs to another campaign
    rec[0]["reference"] = "00:00\u201303:10"
    v = run(store, requests, "case_01", mutate(rows["case_01"], creative_recommendations_json=lambda _: rec))
    assert res(v, "creative_timestamps").status == "fail"


def test_copy_quote(store, requests, rows):
    ad = store.ad("ad_137")
    first = ad.ad_copy.split(".")[0]
    good = [{"ad_variant_id": "ad_137", "element": "primary copy", "proposed_change": "Shorten it.",
             "reference": f"The copy opens with \u201c{first}.\u201d"}]
    v = run(store, requests, "case_30", mutate(rows["case_30"], creative_recommendations_json=lambda _: good))
    assert res(v, "creative_copy_quotes").status == "pass"
    bad = [{**good[0], "reference": "The copy opens with \u201cFree shipping on every single order today\u201d"}]
    v = run(store, requests, "case_30", mutate(rows["case_30"], creative_recommendations_json=lambda _: bad))
    assert res(v, "creative_copy_quotes").status == "fail"


def test_image_claim_is_skipped(store, requests, rows):
    v = run(store, requests, "case_32", rows["case_32"])
    assert res(v, "creative_image_claims").status == "skip"


# ------------------------------------------------------- cited report selection
def test_superseded_report_cited(store, requests, rows):
    q = requests["case_13"]
    f = CaseFacts(store, q)
    stale = store.get_record("secondary-report_236")
    selected = next(i for p in f.pairs.values() for i in p.secondary_report_ids
                    if store.get_record(i).delivery_id == stale.delivery_id)

    def swap(e):
        for x in e:
            if x.get("source_id") == selected:
                x["source_id"] = "secondary-report_236"
        return e
    v = run(store, requests, "case_13", mutate(rows["case_13"], evidence_refs_json=swap))
    r = res(v, "cited_reports_selected")
    assert r.status == "fail" and "secondary-report_236" in r.detail

    def add(e):
        return e + [{"source_id": "secondary-report_236", "detail": "older read"}]
    v = run(store, requests, "case_13", mutate(rows["case_13"], evidence_refs_json=add))
    assert res(v, "cited_reports_selected").status == "warn"
