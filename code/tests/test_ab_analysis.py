"""Completed A/B analyzer (issue #14)."""

import csv
import json
import re
from dataclasses import replace

import pytest

from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.data.models import Ad
from campaign_agent.engine.ab_analysis import (
    AUDITED_ROSTER,
    CONTAMINATED,
    INCONCLUSIVE_PENDING,
    RANDOMIZED,
    SUPPORTS_ARM,
    UNRELIABLE_ASSIGNMENT,
    UNVERIFIED,
    analyze_case_comparisons,
    case_comparison_ids,
    classify_assignment,
    comparison_visible,
    comparisons_to_json,
    detect_changes,
    parse_held_fixed,
)
from campaign_agent.paths import DATASET_DIR


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


@pytest.fixture(scope="module")
def everything(store, reqs):
    return {cid: analyze_case_comparisons(store, r) for cid, r in reqs.items()}


@pytest.fixture(scope="module")
def sample_rows():
    with (DATASET_DIR / "sample_output.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def one(everything, case_id):
    res = everything[case_id]
    assert len(res) == 1
    return res[0]


# ---- sample parity --------------------------------------------------------------
def test_case_01_matches_sample(everything):
    r = one(everything, "case_01")
    assert r.to_json() == {
        "status": "analyzed",
        "comparison_id": "ab-test_01",
        "arms": ["arm_01", "arm_02"],
        "varied": ["video attached versus text only"],
        "held_fixed": ["copy", "CTA", "offer", "audience", "placement", "spend"],
        "finding": r.finding,
    }
    # sample finding: video $6 / 12% fails 10%; text $9 / 4% passes
    a1, a2 = r.arm("arm_01"), r.arm("arm_02")
    assert (a1.primary_value, a1.secondary_value, a1.meets_limit) == (6.0, 12.0, False)
    assert (a2.primary_value, a2.secondary_value, a2.meets_limit) == (9.0, 4.0, True)
    for frag in ("$6 each", "12% seven day uninstall rate", "missed the 10% limit", "$9 each", "4% seven day", "met the 10% limit"):
        assert frag in r.finding
    assert r.isolated and r.assignment == RANDOMIZED
    assert (r.winner_arm_id, r.decision_impact, r.winner_basis) == ("arm_02", SUPPORTS_ARM, "only_limit_passer")
    assert r.directional_winner_arm_id == "arm_02"
    # provenance
    assert r.delivery_ids == ("delivery_01", "delivery_02") and r.comparison_id in r.source_ids
    assert all(i in r.source_ids for i in a1.metrics.outcome_report_ids + a1.metrics.secondary_report_ids)


def test_case_32_non_isolated_matches_sample(everything):
    r = one(everything, "case_32")
    assert r.varied == ("flavor", "composition")
    assert r.held_fixed == ("audience", "placement", "caption", "spend")
    assert r.arm_ids == ("arm_01", "arm_02") and r.comparison_id == "ab-test_32"
    assert not r.isolated and "several_elements_changed" in r.flags
    assert "Not isolated" in r.finding and "no single element earns credit" in r.finding
    # sample: $36 per arm, 18 at $2 / 2% vs 12 at $3 / 3%, 50% lift
    for frag in ("$36 per arm", "18 qualifying outcomes at $2 each", "2% paid pickup cancellation", "12 qualifying outcomes at $3 each", "3% paid pickup", "50% lift"):
        assert frag in r.finding
    assert r.winner_arm_id == "arm_01"  # full-ad winner (both meet 8%, cheaper)


def test_every_sample_comparison_matches(everything, sample_rows):
    expected = {}
    for row in sample_rows:
        for e in json.loads(row["comparisons_json"] or "[]"):
            if e.get("status") == "analyzed":
                expected[row["case_id"]] = e
    assert set(expected) == {c for c, v in everything.items() if v and everything[c][0].case_id in expected} == {"case_01", "case_32"}
    sample_ids = {r["case_id"] for r in sample_rows}
    assert {c for c in sample_ids if everything[c]} == set(expected)  # no unexpected analyzed comparison in sample cases
    for cid, e in expected.items():
        got = one(everything, cid).to_json()
        assert got["comparison_id"] == e["comparison_id"]
        assert got["arms"] == e["arms"]
        assert got["varied"] == e["varied"]
        assert got["held_fixed"] == e["held_fixed"]
        assert set(got) == set(e)  # exact key set
        # every number in the sample finding appears in ours (primary / secondary / spend / lift)
        nums = set(re.findall(r"\$?\d+(?:\.\d+)?%?", e["finding"]))
        for n in nums:
            assert n in got["finding"], (cid, n)


# ---- pooling --------------------------------------------------------------------
def test_pooled_two_delivery_arm_verified_by_hand(everything):
    r = one(everything, "case_107")
    t = r.arm("arm_02")
    assert t.pooled and t.pooling_supported and t.delivery_ids == ("delivery_574", "delivery_575")
    # outcome-report_1204 = 40, _1206 = 128; spend 349.44 + 233.04; sec 48/600 + 32/336 = 80/936
    assert t.spend_usd == 582.48 and t.metrics.qualifying_outcomes == 168
    assert t.primary_value == round(582.48 / 168, 2) == 3.47
    assert (t.metrics.secondary.numerator, t.metrics.secondary.denominator) == (80, 936)
    assert t.secondary_value == round(100 * 80 / 936, 2) == 8.55 and t.meets_limit is True
    c = r.arm("arm_01")  # control: single delivery, 80 outcomes
    assert c.delivery_ids == ("delivery_573",) and c.primary_value == 7.28 and c.secondary_value == 8.7
    assert {"outcome-report_1204", "outcome-report_1206"} <= set(t.metrics.outcome_report_ids)
    assert "Pooled from 2 deliveries (delivery_574, delivery_575)" in r.finding
    assert r.isolated and r.assignment == AUDITED_ROSTER and r.varied == ("added opening line",)
    assert r.winner_arm_id == "arm_02" and r.winner_basis == "better_primary_among_limit_passers"


def test_unpoolable_arm_is_not_pooled_and_never_decides(everything):
    r = one(everything, "case_52")  # supplemental QR list, repeat shoppers, different scopes
    t = r.arm("arm_02")
    assert not t.pooling_supported and not t.pooled and len(t.per_delivery) == 2
    assert r.assignment == CONTAMINATED and not r.isolated
    assert r.winner_arm_id is None and r.decision_impact == UNRELIABLE_ASSIGNMENT
    assert "not pooled" in r.finding and "delivery_622" in r.finding and "delivery_623" in r.finding


def test_pooling_matrix(everything):
    pooled, unpooled = set(), set()
    for res in everything.values():
        for r in res:
            for a in r.arms:
                if len(a.delivery_ids) > 1:
                    (pooled if a.pooling_supported else unpooled).add(r.comparison_id)
    assert pooled == {f"ab-test_{n}" for n in (107, 161, 355, 412, 449, 457, 565, 638, 639)}
    assert unpooled == {f"ab-test_{n}" for n in (52, 58, 219, 541, 596)}


# ---- pending / cutoff ------------------------------------------------------------
def test_pending_arm_is_inconclusive(everything):
    r = one(everything, "case_85")
    t = r.arm("arm_02")
    assert t.pending and t.metrics.secondary.status == "pending" and t.meets_limit is None
    assert r.has_pending_arm and r.winner_arm_id is None and r.decision_impact == INCONCLUSIVE_PENDING
    assert "pending for arm_02" in r.finding


def test_comparison_after_as_of_is_excluded(store, reqs):
    req = reqs["case_107"]  # comparison reported 2026-03-27 == as_of -> usable
    assert [r.comparison_id for r in analyze_case_comparisons(store, req)] == ["ab-test_107"]
    early = replace(req, as_of="2026-03-26")
    assert case_comparison_ids(store, early) == ["ab-test_107"]  # candidate exists...
    assert analyze_case_comparisons(store, early) == []  # ...but is not yet reported
    rows = store.ab_test("ab-test_107")
    assert comparison_visible(rows, "2026-03-27") and not comparison_visible(rows, "2026-03-26")
    assert not comparison_visible([], "2099-01-01")


def test_data_has_no_comparison_after_as_of(store, reqs, everything):
    for cid, r in reqs.items():
        ids = case_comparison_ids(store, r)
        assert [x.comparison_id for x in everything[cid]] == ids  # nothing dropped by the cutoff
        for x in everything[cid]:
            assert x.reported_on <= r.as_of


# ---- classification helpers -------------------------------------------------------
def test_classify_assignment():
    assert classify_assignment(["Arm A drew its control group at random from “x”. S ran this ad in B on 2026-01-01."]) == RANDOMIZED
    assert classify_assignment(["Owner-signed pilot audit. Eligibility was established before randomization. Subjects ..."]) == AUDITED_ROSTER
    assert classify_assignment(["The supplemental store-code batch was invited from the open countertop QR list"]) == CONTAMINATED
    assert classify_assignment(["Arm A drew its control group at random from “x”.", "something unknown"]) == UNVERIFIED
    assert classify_assignment(["Arm A drew its control group at random.", "unlinked roster of returning workspaces"]) == CONTAMINATED


def test_parse_held_fixed_vocabulary():
    assert parse_held_fixed("Both arms shared copy, CTA label, offer, audience, placement, delivery dates, and total arm spend. The Starbucks control ran on Facebook feed in Boston on 2026-05-26.") == [
        "copy", "CTA", "offer", "audience", "placement", "spend"]
    assert parse_held_fixed("Same eligible randomized audience, placement, delivery dates and qualifying cohort. Offer and destination held fixed.") == [
        "audience", "placement", "offer", "destination"]
    assert parse_held_fixed("Design controls and observed settings: offer and CTA, same media and original body copy, same market, channel and delivery dates, mutually exclusive assignment roster and matched audit window.") == [
        "offer", "CTA", "media", "copy", "market", "channel"]


def _ad(i, copy="c", cta="Go", media="m/a.mp4"):
    return Ad(i, "camp", copy, cta, media, "campaign", "B")


def test_detect_changes_elements():
    base = _ad("a")
    assert detect_changes([], base, _ad("b", cta="Buy"), [], [])[0].element == "cta"
    assert [c.element for c in detect_changes([], base, _ad("b", copy="Hello c"), [], [])] == ["opening_line"]
    both = detect_changes([], base, _ad("b", copy="Hello c", cta="Buy"), [], [])
    assert [c.element for c in both] == ["cta", "opening_line"]
    assert detect_changes([], base, _ad("b", media=""), [], [])[0].phrase == "video attached versus text only"
    assert detect_changes([], base, _ad("b"), [], []) == []


# ---- whole-dataset survey -----------------------------------------------------------
def test_all_cases_run_and_cover_all_comparisons(store, reqs, everything):
    assert len(everything) == len(reqs) == 537
    results = [r for v in everything.values() for r in v]
    ids = [r.comparison_id for r in results]
    assert len(ids) == len(set(ids)) == 98  # every comparison analyzed exactly once
    assert {r.comparison_id for r in results} == {row[0] for row in store._conn.execute("select distinct comparison_id from ab_tests.ab_tests")}
    for r in results:
        j = r.to_json()
        assert list(j) == ["status", "comparison_id", "arms", "varied", "held_fixed", "finding"]
        assert j["status"] == "analyzed" and len(j["arms"]) == 2
        assert j["varied"] and all(isinstance(x, str) for x in j["varied"] + j["held_fixed"])
        assert r.finding.endswith(".") and "None" not in r.finding and "nan" not in r.finding
        assert r.isolated == (r.assignment in (RANDOMIZED, AUDITED_ROSTER) and len(r.changes) == 1)
        if not r.isolated:
            assert r.winner_arm_id is None or len(r.changes) > 1  # multi-element results may still pick a full ad
            assert "no single element earns credit" in r.finding.lower()
        assert r.comparison_id in r.source_ids
        json.dumps(r.to_json(extended=True))
    assert len(comparisons_to_json(results)) == 98


def test_survey_stats(everything):
    results = [r for v in everything.values() for r in v]
    assert sum(r.isolated for r in results) == 66
    assert sum(r.has_pooled_arm for r in results) == 9
    assert sum(r.has_pending_arm for r in results) == 12
    assert sum(r.assignment == CONTAMINATED for r in results) == 5
    assert sum(len(a.delivery_ids) > 1 for r in results for a in r.arms) == 14

