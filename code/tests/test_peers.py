"""Peer benchmark comparability check (issue #19)."""

from dataclasses import asdict, replace

import pytest

from campaign_agent.constraints import extract_constraints
from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine import peers as P


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


def _assess(store, reqs, case_id):
    r = reqs[case_id]
    k = extract_constraints(r.question, asdict(r))
    return P.assess_peer_delivery(store, r, k.reference_delivery_id)


# ---- three real cases: one comparable, two rejected -------------------------------------------------
def test_comparable_peer_case_331(store, reqs):
    """Meesho delivery_2187: same first-order event, same Hyderabad audience/channel, same 7-day paid-click window."""
    a = _assess(store, reqs, "case_331")
    assert a.is_peer and a.comparable and a.reasons == []
    assert [c.name for c in a.checks] == ["goal", "audience", "window"]
    assert a.matched_client_scope == "scope_1243"
    b = a.benchmark  # computed exactly like a client pair (spend / confirmed outcomes at as_of)
    assert (b["spend_usd"], b["qualifying_outcomes"]) == (438.52, 44)
    assert b["primary"] == {"name": "cost_per_outcome", "value": 9.97, "unit": "USD", "status": "confirmed"}


def test_same_peer_other_extract_rejected_on_window_only(store, reqs):
    """case_72 delivery_1984: same goal and audience, but 14 days of all interactions vs the client's 7-day paid clicks."""
    a = _assess(store, reqs, "case_72")
    assert [c.ok for c in a.checks] == [True, True, False]
    assert a.reason_codes == [P.WINDOW_METRIC]
    assert "14 days" in a.reasons[0] and "outbound click over 7 days" in a.reasons[0]
    assert a.benchmark is None
    assert a.own_metrics.primary.value == 9.01  # still computed (1387.82 / 154) but flagged unusable


def test_client_past_campaign_extract_rejected_on_goal_and_placement(store, reqs):
    """case_46 delivery_1963: the client's own archive extract in an ineligible scope with clicks only."""
    a = _assess(store, reqs, "case_46")
    assert not a.is_peer and not a.comparable
    assert set(a.reason_codes) == {P.GOAL_FUNNEL_ONLY, P.AUDIENCE_INELIGIBLE}
    assert a.own_metrics is None and a.request_metrics is None  # no qualifying outcome to compute
    assert "no qualifying outcome" in a.verdict_sentence()


def test_peer_with_different_goal_is_rejected(store, reqs):
    a = _assess(store, reqs, "case_68")  # New Balance in-store footwear sale vs Air Monarch IV retained orders
    assert P.GOAL_DIFFERENT_EVENT in a.reason_codes and not a.comparable
    assert a.own_event == "verified_in_store_footwear_sale"
    assert a.own_metrics.qualifying_outcomes == 72 and a.request_metrics is None


# ---- partial exports and survey ---------------------------------------------------------------------
def test_partial_export_window_is_rejected(store, reqs):
    a = _assess(store, reqs, "case_99")  # dashboard whose final day is a partial export
    assert P.WINDOW_PARTIAL in a.reason_codes and not a.comparable


def test_survey_of_all_reference_extracts(store, reqs):
    verdicts = {}
    for cid, r in reqs.items():
        if r.is_sample:
            continue
        k = extract_constraints(r.question, asdict(r))
        if k.reference_delivery_id:
            verdicts[cid] = P.assess_peer_delivery(store, r, k.reference_delivery_id)
    assert len(verdicts) == 57
    assert sorted(c for c, a in verdicts.items() if a.comparable) == ["case_331", "case_601"]
    assert sum(1 for a in verdicts.values() if a.is_peer) == 17
    # every rejection says why, and every peer ad is flagged peer (never fundable)
    assert all(a.reasons and a.reason_codes for a in verdicts.values() if not a.comparable)


# ---- cutoff, windows, no-reference mode ----------------------------------------------------------------
def test_reports_after_as_of_are_not_used(store, reqs):
    r = replace(reqs["case_331"], as_of="2026-11-12")  # the peer outcome is reported on 2026-11-13
    a = P.assess_peer_delivery(store, r, "delivery_2187")
    assert not a.comparable and P.GOAL_FUNNEL_ONLY in a.reason_codes


def test_case_33_closest_peer_delivery_fails_only_on_secondary_window(store, reqs):
    """The sample 'Meesho ad' case: delivery_736 matches goal and audience, but the review window is 3 vs 4 days."""
    r = reqs["case_33"]
    k = extract_constraints(r.question, asdict(r))
    verdicts = P.assess_case_peers(store, r, k)  # no reference named -> all visible peer deliveries
    best = P.best_assessment_for_ad(verdicts, "ad_91")
    assert best.delivery_id == "delivery_736" and best.reason_codes == [P.WINDOW_SECONDARY]
    assert [c.ok for c in best.checks] == [True, True, False]


# ---- creative ideas ---------------------------------------------------------------------------------
def test_peer_creative_idea_cites_the_peer_ad_line(store, reqs):
    r = reqs["case_33"]
    ideas = P.peer_ideas_for_case(store, r, extract_constraints(r.question, asdict(r)))
    free_delivery = next(i for i in ideas if i.peer_ad_id == "ad_91")
    assert free_delivery.element == "delivery copy" and "Free Delivery" in free_delivery.detail
    refs = P.best_assessment_for_ad(P.assess_case_peers(store, r), "ad_91").refs(store)
    assert all(ref.peer for ref in refs) and {ref.source_id for ref in refs} == {"delivery_736", "ad_91"}
