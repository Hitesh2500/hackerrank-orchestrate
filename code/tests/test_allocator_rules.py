"""Issues #16 (indivisible blocks), #17 (minimum confirmed outcomes) and #18 (shared caps with
superseded history): explicit numbers on real case ids plus invariant sweeps over every scored row.

Verified expectations are written from the data (see the comments); two statements in the issue text
differ from it and are called out where they occur (case_59's runner-up net, case_515's history).
"""

import math
from dataclasses import asdict, replace
from fractions import Fraction

import pytest

import campaign_agent.data.store as store_module
from campaign_agent.constraints import extract_constraints
from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine import allocator as al
from campaign_agent.engine import test_design as td
from campaign_agent.engine.evidence import refs_for_case
from campaign_agent.engine.limits import build_capacity, parse_limit_row
from campaign_agent.engine.rationale import build_rationale


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


@pytest.fixture(scope="module")
def store(reqs):
    mp = pytest.MonkeyPatch()
    mp.setattr(store_module, "load_all_requests", lambda: reqs)
    with DataStore() as s:
        yield s
    mp.undo()


@pytest.fixture(scope="module")
def scored(reqs):
    out = [r for r in reqs.values() if not r.is_sample]
    assert len(out) == 500
    return out


_memo: dict[str, tuple] = {}


def planned(store, reqs, cid):
    """(request, constraints, plan, pairs), memoised."""
    if cid not in _memo:
        r = reqs[cid]
        c = extract_constraints(r.question, asdict(r))
        plan, pairs = al.plan_case(store, r, c)
        _memo[cid] = (r, c, plan, pairs)
    return _memo[cid]


def alloc(plan):
    return sorted((a.ad_id, a.scope_id, a.amount_usd) for a in plan.allocations)


def block_rec(plan, ad_id):
    (rec,) = [b for b in plan.blocks if b["ad_id"] == ad_id]
    return rec


# =========================================================================================
# #16  indivisible block booking
# =========================================================================================
def test_case_54_books_ad41_150_with_11_vs_7(store, reqs):
    r, c, plan, _ = planned(store, reqs, "case_54")
    assert plan.mode == "block" and c.max_blocks == 1
    assert alloc(plan) == [("ad_41", "scope_336", 150)]
    assert plan.unallocated_budget_usd == 10
    assert block_rec(plan, "ad_41")["projected_outcomes"] == 11 and block_rec(plan, "ad_41")["booked"]
    assert block_rec(plan, "ad_42")["projected_outcomes"] == 7 and not block_rec(plan, "ad_42")["booked"]
    assert block_rec(plan, "ad_42")["price_usd"] == 71


def test_case_59_picks_ad101_net_46_65(store, reqs):
    """Contribution comes from the signed ad-limit reason ($9.20 / $6.30), incentive $0.55, not outcome_value.

    ad_101: 21 * (9.20 - 0.55) - 135 = 46.65.  ad_102: 28 * (6.30 - 0.55) - 135 = 26.00.
    The issue text quotes 31.75 for the runner-up; the data gives 26.00 (the winner is unchanged).
    """
    r, c, plan, _ = planned(store, reqs, "case_59")
    assert alloc(plan) == [("ad_101", "scope_340", 135)] and plan.unallocated_budget_usd == 0
    assert r.outcome_value_usd is None
    a, b = block_rec(plan, "ad_101"), block_rec(plan, "ad_102")
    assert (a["projected_outcomes"], a["net_usd"]) == (21, 46.65)
    assert (b["projected_outcomes"], b["net_usd"]) == (28, 26.0)
    assert a["booked"] and not b["booked"]


def test_case_470_no_positive_net_block_leaves_everything_unallocated(store, reqs):
    r, c, plan, pairs = planned(store, reqs, "case_470")
    assert plan.allocations == [] and plan.unallocated_budget_usd == 135
    assert c.leave_unallocated_if_nonpositive
    assert {b["ad_id"]: b["net_usd"] for b in plan.blocks} == {"ad_101": -35.25, "ad_102": -44.0}
    assert not any(b["booked"] for b in plan.blocks)


@pytest.mark.parametrize("cid", ["case_63", "case_197", "case_247", "case_307", "case_308", "case_440",
                                 "case_477", "case_520", "case_586"])
def test_max_outcomes_blocks_pick_most_projected_and_leave_remainder(store, reqs, cid):
    r, c, plan, _ = planned(store, reqs, cid)
    (a,) = plan.allocations
    rec = block_rec(plan, a.ad_id)
    assert rec["booked"] and rec["projected_outcomes"] == max(b["projected_outcomes"] for b in plan.blocks)
    assert plan.unallocated_budget_usd == r.budget_usd - a.amount_usd


def test_case_197_leaves_remainder_when_best_block_is_cheaper_than_budget(store, reqs):
    r, c, plan, _ = planned(store, reqs, "case_197")
    assert alloc(plan) == [("ad_76", "scope_417", 142)] and plan.unallocated_budget_usd == 13


def test_option_menus_case_293_and_442(store, reqs):
    # 293: standalone Seattle video + Boston text (12 + 8 = 20 outcomes) beat the 17-outcome bundle
    _, _, p293, _ = planned(store, reqs, "case_293")
    assert p293.mode == "options"
    assert alloc(p293) == [("ad_12", "scope_292", 60), ("ad_13", "scope_291", 60)]
    # 442: the bundle ($42 + $58) is the best feasible subset; $20 stays unallocated
    _, _, p442, _ = planned(store, reqs, "case_442")
    assert alloc(p442) == [("ad_12", "scope_294", 58), ("ad_13", "scope_293", 42)]
    assert p442.unallocated_budget_usd == 20


def _is_one_more_block_phrase(r):
    return "one more $" in r.question and " block for " in r.question


def test_28_block_rows_are_22_booking_cases_plus_6_one_more_block_value_cases(store, reqs, scored):
    booking = [r.case_id for r in scored if extract_constraints(r.question, asdict(r)).blocks_indivisible]
    one_more = [r.case_id for r in scored if _is_one_more_block_phrase(r)]
    assert len(booking) == 22 and sorted(one_more) == ["case_158", "case_296", "case_36", "case_44", "case_532", "case_569"]
    assert len(booking) + len(one_more) == 28


def test_one_more_block_rows_are_plain_budgets_with_question_value_terms(store, reqs):
    """"one more $N block" is just the budget; the value terms in the question rank the products."""
    for cid in ("case_36", "case_296"):
        r, c, plan, _ = planned(store, reqs, cid)
        assert plan.mode == "greedy" and c.value_terms and plan.allocated_usd <= r.budget_usd
        assert plan.allocations, cid


def test_block_sweep_invariants(store, reqs, scored):
    """block mode => exactly one whole block price or nothing, never above budget / capacity, best by objective;
    projected outcomes follow floor(price / hist spend * hist outcomes) recomputed independently."""
    n_block = n_booked = n_none = 0
    for r in scored:
        c = extract_constraints(r.question, asdict(r))
        if not c.blocks_indivisible:
            continue
        _, _, plan, pairs = planned(store, reqs, r.case_id)
        by_key = {p.key: p for p in pairs}
        cap = build_capacity(store, r, c)
        if plan.mode == "options":  # fixed menus: every allocation is a menu component; total fits the budget
            assert plan.allocated_usd <= r.budget_usd
            continue
        n_block += 1
        assert plan.mode == "block" and len(plan.allocations) <= (c.max_blocks or 1), r.case_id
        for rec in plan.blocks:  # independent projection
            p = by_key[(rec["ad_id"], rec["scope_id"])]
            row = cap.effective_limit(rec["scope_id"], rec["ad_id"])
            price = Fraction(str(parse_limit_row(row).get("block_price_usd") or parse_limit_row(row)["booking_usd"]))
            assert rec["price_usd"] == price
            assert rec["projected_outcomes"] == math.floor(price / Fraction(str(p.spend_usd)) * p.qualifying_outcomes), r.case_id
        if plan.allocations:
            n_booked += 1
            (a,) = plan.allocations
            rec = block_rec(plan, a.ad_id)
            assert a.amount_usd == rec["price_usd"] <= r.budget_usd, r.case_id  # a whole block, no partial
            assert plan.unallocated_budget_usd == r.budget_usd - a.amount_usd
            if r.objective == "net_value":
                assert rec["net_usd"] > 0 and rec["net_usd"] == max(b["net_usd"] for b in plan.blocks), r.case_id
            else:
                assert rec["projected_outcomes"] == max(b["projected_outcomes"] for b in plan.blocks), r.case_id
        else:
            n_none += 1
            assert plan.unallocated_budget_usd == r.budget_usd
            assert all(b["net_usd"] is None or b["net_usd"] <= 0 for b in plan.blocks), r.case_id
    assert (n_block, n_booked, n_none) == (20, 19, 1)


def test_block_rationale_compares_blocks(store, reqs):
    r, _, plan, pairs = planned(store, reqs, "case_59")
    text = build_rationale(store, r, plan, pairs)
    assert "net $46.65" in text and "net $26" in text and "cannot be split" in text
    r, _, plan, pairs = planned(store, reqs, "case_54")
    text = build_rationale(store, r, plan, pairs)
    assert "11 projected outcomes" in text and "7 projected outcomes" in text
    r, _, plan, pairs = planned(store, reqs, "case_470")
    text = build_rationale(store, r, plan, pairs)
    assert "no whole block offers positive net value" in text and "-$35.25" in text


# =========================================================================================
# #17  minimum confirmed outcomes ("unproven option") and conditional follow-ups
# =========================================================================================
def _with_min(store, reqs, cid, n):
    r = reqs[cid]
    c = extract_constraints(r.question, asdict(r))
    c.min_confirmed_outcomes = n
    plan, pairs = al.plan_case(store, r, c)
    return r, c, plan, pairs


def test_below_minimum_is_excluded_with_numbers_case_43(store, reqs):
    """case_43: N=9; ad_41 has 20 and ad_42 has 11 confirmed outcomes.  Raise N to 12 / 21 to exercise the rule."""
    r, c, plan, _ = planned(store, reqs, "case_43")
    assert c.min_confirmed_outcomes == 9 and alloc(plan) == [("ad_41", "scope_333", 160)]
    r, c, plan, pairs = _with_min(store, reqs, "case_43", 12)
    assert alloc(plan) == [("ad_41", "scope_333", 160)]
    (ex,) = [e for e in plan.excluded if e.ad_id == "ad_42"]
    assert ex.reason_code == al.BELOW_MIN_OUTCOMES and ex.extra == {"outcomes": 11, "minimum": 12}
    text = build_rationale(store, r, plan, pairs)
    assert "ad_42 in California has only 11 confirmed outcomes, below the required minimum of 12" in text
    r, c, plan, _ = _with_min(store, reqs, "case_43", 21)  # nothing proven -> nothing funded
    assert plan.allocations == [] and plan.unallocated_budget_usd == 160
    assert {e.reason_code for e in plan.excluded if e.ad_id} == {al.BELOW_MIN_OUTCOMES}


def test_pending_outcomes_do_not_count_case_87(store, reqs):
    """case_87: N=11; ad_13's outcome report is pending so it can never meet the minimum."""
    r, c, plan, pairs = planned(store, reqs, "case_87")
    assert c.min_confirmed_outcomes == 11 and alloc(plan) == [("ad_12", "scope_360", 65)]
    (ex,) = [e for e in plan.excluded if e.ad_id == "ad_13"]
    assert ex.reason_code == al.PRIMARY_NOT_CONFIRMED and ex.extra == {"minimum": 11}
    assert "required minimum of 11" in ex.detail
    text = build_rationale(store, r, plan, pairs)
    assert "pending outcomes do not count toward the required 11 confirmed" in text
    case_ref = refs_for_case(store, r, pairs)[0]
    assert case_ref.source_id == "case_87" and "at least 11 confirmed outcomes" in case_ref.detail


def test_min_outcomes_sweep_no_funded_ad_below_n(store, reqs, scored):
    """40 scored rows: every funded placement has >= N confirmed outcomes; pending ads are never funded.

    In the scored data the rule never has to drop a *confirmed* ad (every confirmed count is >= N); the
    unproven options are exactly the ads whose outcome report is still pending (20 of the 40 rows)."""
    rows = pending_rows = 0
    for r in scored:
        c = extract_constraints(r.question, asdict(r))
        n = c.min_confirmed_outcomes
        if n is None:
            continue
        rows += 1
        _, _, plan, pairs = planned(store, reqs, r.case_id)
        by_key = {p.key: p for p in pairs}
        for a in plan.allocations:
            p = by_key[(a.ad_id, a.scope_id)]
            assert p.primary.status == "confirmed" and (p.qualifying_outcomes or 0) >= n, r.case_id
        for p in pairs:
            if p.primary.status != "confirmed" or (p.qualifying_outcomes or 0) < n:
                assert (p.ad_id, p.scope_id) not in {(a.ad_id, a.scope_id) for a in plan.allocations}
                assert any(e.ad_id == p.ad_id and e.scope_id == p.scope_id and e.extra.get("minimum") == n
                           for e in plan.excluded), r.case_id
                pending_rows += 1
    assert rows == 40 and pending_rows == 20


def test_conditional_followup_rows_follow_the_settled_count(store, reqs, scored):
    """20 rows: follow-up proposed iff the named ad's confirmed count is exactly zero (pending != zero)."""
    rows = proposed = 0
    for r in scored:
        c = extract_constraints(r.question, asdict(r))
        if not c.conditional_followup:
            continue
        rows += 1
        ad = c.conditional_followup["ad_id"]
        _, _, plan, pairs = planned(store, reqs, r.case_id)
        counts = [p.qualifying_outcomes for p in pairs if p.ad_id == ad]
        expect = bool(counts) and all(n == 0 for n in counts)
        got = td.propose_tests(store, r, c, plan, pairs)
        assert bool(got) == expect, (r.case_id, counts)
        proposed += bool(got)
    assert rows == 20 and 0 < proposed < 20
    r, c, plan, pairs = planned(store, reqs, "case_232")  # ad_102's count is pending -> not zero -> no follow-up
    assert td.propose_tests(store, r, c, plan, pairs) == []


# =========================================================================================
# #18  shared cap stated in the question, with superseded history
# =========================================================================================
def named_total(plan, info):
    return sum(a.amount_usd for a in plan.allocations if a.ad_id in set(info["ads"]))


def test_case_515_shared_cap_150_supersedes_158(store, reqs):
    """History in the question: $158 effective May 12 (superseded), $150 effective May 18 (in force; as_of May 19).
    (The issue's "97 -> 85 -> 150-future" are per-ad limit rows, not shared caps.)"""
    r, c, plan, pairs = planned(store, reqs, "case_515")
    info = plan.shared_cap
    assert (info["cap_usd"], info["effective_on"], info["ads"]) == (150.0, "2026-05-18", ["ad_72", "ad_71"])
    assert info["superseded"] == [{"effective_on": "2026-05-12", "cap_usd": 158.0}] and info["future"] == []
    assert alloc(plan) == [("ad_71", "scope_1438", 65), ("ad_72", "scope_1437", 85)]
    assert named_total(plan, info) == 150 == info["allocated_usd"] and not info["binding"]  # cap == budget
    text = build_rationale(store, r, plan, pairs)
    assert "shared cap of $150" in text and "superseding $158 of May 12" in text
    case_ref = refs_for_case(store, r, pairs)[0]
    assert case_ref.source_id == "case_515"
    assert "$150 across ad_72 and ad_71 together, effective May 18" in case_ref.detail
    assert "$158 cap effective May 12 is superseded" in case_ref.detail


def test_case_82_cap_binds_and_old_cap_would_over_fund(store, reqs):
    """Budget $125, controlling cap $110 (Oct 5) -> $15 unallocated; the superseded $133 would not bind."""
    r, c, plan, pairs = planned(store, reqs, "case_82")
    assert alloc(plan) == [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)]
    assert plan.unallocated_budget_usd == 15 and plan.shared_cap["binding"]
    assert "binds: ad_135 and ad_136 together get $110" in build_rationale(store, r, plan, pairs)
    c_old = replace(c, shared_cap_usd=133.0, shared_cap_effective_on="2026-09-29",
                    shared_cap_history=[h for h in c.shared_cap_history if h["effective_on"] == "2026-09-29"])
    old, _ = al.plan_case(store, r, c_old)
    assert old.allocated_usd == 125 > plan.allocated_usd


@pytest.mark.parametrize("cid,cap,budget,total", [("case_207", 105, 120, 105), ("case_392", 125, 140, 125),
                                                  ("case_333", 135, 150, 135)])
def test_other_shared_cap_cases_stay_within_binding_cap(store, reqs, cid, cap, budget, total):
    r, c, plan, pairs = planned(store, reqs, cid)
    info = plan.shared_cap
    assert info["cap_usd"] == cap and r.budget_usd == budget and info["superseded"]
    assert named_total(plan, info) == total <= cap and plan.unallocated_budget_usd == budget - total
    assert info["binding"]
    assert f"shared cap of ${cap}" in build_rationale(store, r, plan, pairs)


def test_shared_cap_sweep_18_rows(store, reqs, scored):
    rows = binding = 0
    for r in scored:
        c = extract_constraints(r.question, asdict(r))
        if not c.shared_cap_ads:
            continue
        rows += 1
        _, _, plan, pairs = planned(store, reqs, r.case_id)
        info = plan.shared_cap
        hist = sorted(c.shared_cap_history, key=lambda h: h["effective_on"])
        in_force = [h for h in hist if h["effective_on"] <= r.as_of][-1]  # latest effective <= as_of
        assert info["cap_usd"] == in_force["cap_usd"] and info["effective_on"] == in_force["effective_on"]
        assert [h["cap_usd"] for h in info["superseded"]] == [h["cap_usd"] for h in hist if h is not in_force
                                                              and h["effective_on"] <= r.as_of]
        assert named_total(plan, info) <= info["cap_usd"], r.case_id
        assert plan.allocated_usd <= r.budget_usd
        # per-ad limits and scope caps still apply on top of the shared cap
        cap = build_capacity(store, r, c)
        for a in plan.allocations:
            room = cap.cap_for(a.scope_id, a.ad_id)
            assert room is None or a.amount_usd <= room + 1e-9, r.case_id
        # the shared-cap pool is the only thing keeping named ads from the whole budget => budget < cap or binding
        if info["binding"]:
            binding += 1
            assert named_total(plan, info) == info["cap_usd"] < r.budget_usd
        refs = refs_for_case(store, r, pairs)
        assert f"{info['cap_usd']:g}" in refs[0].detail.replace("$", "") and "superseded" in refs[0].detail
        assert refs[0].source_id == r.case_id
    assert rows == 18 and binding >= 5
