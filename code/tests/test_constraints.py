"""Snapshot-style tests for archetype classification and constraint extraction."""

from __future__ import annotations

import csv
import json
from collections import Counter

import pytest

from campaign_agent.constraints import extract as extract_mod
from campaign_agent.constraints.extract import (
    classify_archetypes,
    extract_constraints,
    parse_dates,
    parse_money,
)
from campaign_agent.constraints.models import RequestConstraints
from campaign_agent.paths import DEFAULT_REQUESTS_PATH, SAMPLE_REQUESTS_PATH


def _load(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


SCORED = _load(DEFAULT_REQUESTS_PATH)
SAMPLES = _load(SAMPLE_REQUESTS_PATH)
ALL_ROWS = SCORED + SAMPLES
BY_ID = {r["case_id"]: r for r in ALL_ROWS}
EXTRACTED = {r["case_id"]: extract_constraints(r["question"], r) for r in ALL_ROWS}


def c(case_id: str) -> RequestConstraints:
    return EXTRACTED[case_id]


# ---------------------------------------------------------------- snapshot


def test_row_counts():
    assert len(SCORED) == 500
    assert len(SAMPLES) == 37
    assert len(ALL_ROWS) == 537  # case ids are disjoint between the two files


def test_every_question_has_an_archetype():
    for row in ALL_ROWS:
        got = EXTRACTED[row["case_id"]].archetypes
        assert got, row["case_id"]
        assert got == classify_archetypes(row["question"])
        assert all(a == a.lower() and " " not in a for a in got)


def test_archetype_count_snapshot_scored():
    """Exact counts for the templated families (a regression net for the regexes)."""
    counts = Counter(a for r in SCORED for a in EXTRACTED[r["case_id"]].archetypes)
    expected = {
        "breakdown_dimension": 44,
        "min_confirmed_outcomes": 40,
        "next_creative_under_cap": 36,
        "account_note_available_room": 34,
        "additional_spend_headroom": 34,
        "creative_edit_credit_claim": 30,
        "completed_ab_followup_test": 30,
        "conditional_followup_test": 20,
        "placement_approval_creative": 20,
        "apply_proposed_edit": 18,
        "shared_cap_with_history": 18,
        "market_split": 16,
        "rollout_then_test_slot": 14,
        "funnel_vs_final_disagreement": 12,
        "full_budget_net_value_reservation": 10,
        "audited_rate_floor": 10,
        "value_terms_in_question": 6,
        "fixed_option_bundle": 2,
        "worst_case_audit": 2,
    }
    for arche, n in expected.items():
        assert counts[arche] == n, (arche, counts[arche])
    # peer benchmark family (report + creative idea) is ~57 questions with a reference delivery
    peer = sum(1 for r in SCORED if EXTRACTED[r["case_id"]].reference_delivery_id)
    assert peer == 57


def test_structured_columns_agree_with_restated_numbers():
    """Whenever the question restates the budget / secondary limit it must match the CSV columns."""
    for row in ALL_ROWS:
        cc = EXTRACTED[row["case_id"]]
        if cc.stated_budget_usd is not None:
            assert cc.stated_budget_usd == float(row["budget_usd"]), row["case_id"]
        if cc.restated_secondary_limit_pct is not None:
            assert cc.restated_secondary_limit_pct == float(row["secondary_limit_pct"]), row["case_id"]
        if cc.audited_rate_floor_pct is not None:
            assert cc.audited_rate_floor_pct == float(row["secondary_limit_pct"]), row["case_id"]
            assert row["secondary_operator"] == ">="


def test_to_dict_is_json_serialisable_and_extraction_is_deterministic():
    for row in ALL_ROWS[::17]:
        a = extract_constraints(row["question"], row)
        b = extract_constraints(row["question"], row)
        assert a == b
        assert json.loads(json.dumps(a.to_dict())) == a.to_dict()


def test_unparsed_is_rare():
    with_unparsed = [cid for cid, cc in EXTRACTED.items() if cc.unparsed]
    assert len(with_unparsed) <= 10, with_unparsed


# ---------------------------------------------------------------- hand-verified extractions


def test_value_terms_case_36():
    cc = c("case_36")
    assert cc.archetypes == ["value_terms_in_question"]
    assert cc.value_terms == {"ad_09": 22.0, "ad_11": 25.0}
    assert cc.value_terms_effective_on == "2026-12-15"
    assert cc.value_terms_include_returns_and_credits is True
    assert cc.stated_budget_usd == 125.0


def test_min_confirmed_outcomes():
    assert c("case_43").min_confirmed_outcomes == 9
    assert c("case_81").min_confirmed_outcomes == 10
    assert "min_confirmed_outcomes" in c("case_43").archetypes
    assert c("case_43").stated_budget_usd == 160.0


def test_priced_test_per_arm_cost_fee_and_deadline():
    # per-arm media only ($25 for each arm)
    cc = c("case_636")
    assert cc.per_arm_media_usd == 25.0 and cc.test_arms == 2 and cc.setup_fee_usd is None
    assert "priced_test" in cc.archetypes
    assert c("case_637").per_arm_media_usd == 25.0
    # per-arm media + one-time setup fee
    cc = c("case_121")
    assert (cc.per_arm_media_usd, cc.setup_fee_usd) == (27.0, 6.0)
    assert "rollout_then_test_slot" in cc.archetypes and cc.fund_up_to_caps
    # explicit result deadline (price itself comes from the signed quote in the data)
    cc = c("case_50")
    assert cc.result_deadline == "2026-01-31" and cc.price_from_signed_quote
    assert c("case_138").result_deadline == "2026-12-13"
    assert c("case_459").result_deadline == "2026-02-25"
    assert c("case_426").result_deadline == "2026-12-13" and c("case_426").review_date == "2026-12-13"


def test_fixed_block_booking():
    cc = c("case_54")
    assert "fixed_block_booking" in cc.archetypes
    assert cc.max_blocks == 1 and cc.blocks_indivisible and cc.eligibility_by_settled_secondary
    assert cc.projection_rule == "floor(block_price / historical_ad_spend * historical_qualifying_outcomes)"
    cc = c("case_59")
    assert cc.reservations_full_budget and cc.leave_unallocated_if_nonpositive and cc.net_value_rule


def test_inline_fixed_options_case_293():
    cc = c("case_293")
    assert [o["label"] for o in cc.block_options] == ["Seattle video", "Boston text", "Two-market bundle"]
    seattle, boston, bundle = cc.block_options
    assert seattle["components"] == [
        {"ad_id": "ad_13", "market": "Seattle", "spend_usd": 60.0, "qualifying_outcomes": 12,
         "installs": 20, "expected_secondary_events": 3}
    ]
    assert boston["total_usd"] == 60.0 and boston["components"][0]["qualifying_outcomes"] == 8
    assert bundle["total_usd"] == 100.0
    assert [(x["market"], x["qualifying_outcomes"], x["installs"], x["expected_secondary_events"])
            for x in bundle["components"]] == [("Seattle", 10, 12, 1), ("Boston", 7, 18, 1)]
    assert cc.option_overlap == ["Two-market bundle"] and cc.blocks_indivisible
    assert cc.rollout_secondary_limit_pct == 10.0
    assert c("case_442").per_market_secondary_cap_pct == 12.0


def test_shared_cap_with_superseded_history():
    cc = c("case_82")  # as_of 2026-10-06
    assert cc.shared_cap_ads == ["ad_135", "ad_136"]
    assert cc.shared_cap_usd == 110.0 and cc.shared_cap_effective_on == "2026-10-05"
    assert [(h["effective_on"], h["cap_usd"], h["status"]) for h in cc.shared_cap_history] == [
        ("2026-09-29", 133.0, "superseded"), ("2026-10-05", 110.0, "in_force"),
    ]
    assert cc.stated_budget_usd == 125.0
    assert cc.draft_test_status == "awaiting_approval" and cc.draft_test_question
    assert c("case_165").shared_cap_usd == 125.0


def test_language_comparison_and_worst_case():
    cc = c("case_642")
    assert cc.asks_for_language_comparison and cc.named_languages == ["English", "Spanish"]
    assert cc.worst_case and cc.worst_case_requested
    assert cc.worst_case_audit == {
        "cohort_size": 100, "adjudicated": 98, "unresolved": 2, "max_events_per_unresolved": 1,
        "denominator_fixed": True, "observed_events_adjudicated": 0, "limit_pct": 2.0,
        "require_worst_case_within_limit": True, "assume_no_new_reports": True,
    }
    assert c("case_643").worst_case_audit["observed_events_adjudicated"] == 1
    assert c("case_640").named_languages == ["Telugu"] and "language_comparison" in c("case_640").archetypes


def test_peer_benchmark_and_notes():
    cc = c("case_46")
    assert cc.peer_benchmark and cc.reference_delivery_id == "delivery_1963"
    assert "peer_benchmark_report" in cc.archetypes
    cc = c("case_72")
    assert cc.peer_brand == "Meesho" and "peer_creative_idea" in cc.archetypes
    cc = c("case_55")
    assert cc.conditional_followup == {"ad_id": "ad_46", "only_if": "settled_count_zero"}
    assert cc.notes and cc.notes[0].startswith("Account note:")
    assert c("case_37").use_available_room


def test_sample_cases():
    assert c("case_04").closed_markets == ["Boston"]
    assert c("case_19").closed_markets == ["Chicago"]
    assert c("case_35").closed_markets == ["West Midlands"]
    assert c("case_01").asks_for_timestamp and c("case_34").asks_for_timestamp
    assert c("case_08").asks_for_stress_test
    assert c("case_32").stated_budget_usd == 40.0
    assert c("case_49").asks_for_breakdown


def test_audit_rules():
    cc = c("case_189")
    assert cc.audited_rate_floor_pct == 82.0 and cc.audited_rate_definition.startswith("Divide audited")
    assert cc.use_latest_published_audit_snapshot and cc.defer_ad_with_pending_audit
    assert c("case_164").latest_signed_snapshot_supersedes


# ---------------------------------------------------------------- parsing helpers


def test_money_parsing():
    assert parse_money("book $125 now") == 125.0
    assert parse_money("up to $1,250 total") == 1250.0
    assert parse_money("cap of 125 USD") == 125.0
    assert parse_money("fee $12.50") == 12.5
    assert parse_money("no money here") is None


def test_date_parsing_resolves_year_from_as_of():
    from datetime import date

    d = date(2026, 12, 12)
    assert parse_dates("effective on 2026-12-15", d) == ["2026-12-15"]
    assert parse_dates("review on Dec 15 and Jan 3", d) == ["2026-12-15", "2027-01-03"]
    assert parse_dates("review on Dec 15", d) == ["2026-12-15"]
    assert parse_dates("by January 31", date(2026, 1, 20)) == ["2026-01-31"]
    assert parse_dates("by January 31", None) == []  # no as_of -> no guessing


def test_synthetic_constraints():
    q = ("Which creative earns the next $1,250? Require at least 7 confirmed outcomes before funding an unproven "
         "option. A useful comparison requires at least $30 of media per arm plus a one-time $8 setup fee. "
         "Results must settle by Dec 15.")
    cc = extract_constraints(q, {"as_of": "2026-12-12"})
    assert cc.stated_budget_usd == 1250.0 and cc.min_confirmed_outcomes == 7
    assert (cc.per_arm_media_usd, cc.setup_fee_usd) == (30.0, 8.0)
    assert cc.result_deadline == "2026-12-15"
    assert extract_constraints("Spend at most $17 per flight.").unparsed == ["Spend at most $17 per flight."]


# ---------------------------------------------------------------- LLM hook


def test_llm_fallback_never_called_when_none_and_only_for_unparsed():
    calls: list[tuple[str, list[str]]] = []

    def fake(question, fragments):
        calls.append((question, fragments))
        return {"max_flight_usd": 17}

    extract_mod._LLM_CACHE.clear()
    q = "Spend at most $17 per flight."
    assert extract_constraints(q).llm_extras == {}
    assert extract_constraints(q, llm_fallback=None).llm_extras == {}
    assert calls == []
    assert extract_constraints(q, llm_fallback=fake).llm_extras == {"max_flight_usd": 17}
    assert extract_constraints(q, llm_fallback=fake).llm_extras == {"max_flight_usd": 17}
    assert len(calls) == 1  # cached by question hash
    assert calls[0][1] == [q]
    # nothing unparsed -> hook not invoked
    extract_constraints("Can we commit the last $160 today?", llm_fallback=fake)
    assert len(calls) == 1
    extract_mod._LLM_CACHE.clear()
