import csv
import json
from dataclasses import asdict, replace
from fractions import Fraction

import pytest

import campaign_agent.data.store as store_module
from campaign_agent.constraints import extract_constraints
from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine import allocator as al
from campaign_agent.engine.limits import build_capacity
from campaign_agent.paths import DATASET_DIR


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


@pytest.fixture(scope="module")
def store(reqs):
    # case_bundle() re-parses both request CSVs on every call; memoise it for speed.
    mp = pytest.MonkeyPatch()
    mp.setattr(store_module, "load_all_requests", lambda: reqs)
    with DataStore() as s:
        yield s
    mp.undo()


@pytest.fixture(scope="module")
def samples():
    with open(DATASET_DIR / "sample_output.csv", newline="", encoding="utf-8") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def cons(r, **over):
    c = extract_constraints(r.question, asdict(r))
    for k, v in over.items():
        setattr(c, k, v)
    return c


def triples(plan):
    return sorted((a.ad_id, a.scope_id, a.amount_usd) for a in plan.allocations)


def expected(row):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
                  for a in json.loads(row["allocations_json"]))


# ---- all 37 worked samples ---------------------------------------------------


def test_all_37_samples_match(store, reqs, samples):
    assert len(samples) == 37
    bad = []
    for cid, row in samples.items():
        plan, _ = al.plan_case(store, reqs[cid])
        if triples(plan) != expected(row) or plan.unallocated_budget_usd != float(row["unallocated_budget_usd"]):
            bad.append(cid)
        # to_json shape == sample shape (int amounts)
        assert plan.to_json() == [
            {"ad_variant_id": a, "scope": {"scope_id": s}, "allocation_usd": x}
            for a, s, x in [(a.ad_id, a.scope_id, a.amount_usd) for a in plan.allocations]
        ]
        assert all(isinstance(a["allocation_usd"], int) for a in plan.to_json())
    assert bad == []


def test_case_01(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_01"])
    assert triples(plan) == [("ad_12", "scope_110", 55), ("ad_13", "scope_29", 110)]
    assert plan.unallocated_budget_usd == 15
    # scope_110/ad_12 is capped by its ad-limit row, not the budget
    first = next(a for a in plan.allocations if a.ad_id == "ad_12")
    assert first.limited_by == "cap" and any(s.kind == "ad_limit" for s in first.cap_sources)


def test_case_13_nothing_qualifies(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_13"])
    assert plan.to_json() == [] and plan.unallocated_budget_usd == 200
    assert plan.excluded and all(e.reason_code for e in plan.excluded)


def test_case_34_zero_budget(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_34"])
    assert plan.to_json() == [] and plan.unallocated_budget_usd == 0
    assert any("zero budget" in n for n in plan.notes)


def test_case_16_shared_scope_cap(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_16"])
    assert triples(plan) == [("ad_69", "scope_93", 30), ("ad_70", "scope_121", 89), ("ad_70", "scope_93", 45)]
    assert plan.unallocated_budget_usd == 36
    # scope_93 cap 75 shared by ad_69 (30) + ad_70 (45)
    assert sum(a.amount_usd for a in plan.allocations if a.scope_id == "scope_93") == 75
    codes = {(e.ad_id, e.scope_id): e.reason_code for e in plan.excluded}
    assert codes[("ad_68", "scope_121")] == al.NO_CAPACITY
    assert codes[("ad_67", "scope_93")] == al.SECONDARY_NOT_SETTLED
    assert codes[("ad_68", "scope_93")] == al.SECONDARY_FAILS_LIMIT


def test_case_26_budget_limits_last_placement(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_26"])
    assert triples(plan) == [("ad_117", "scope_70", 50), ("ad_120", "scope_113", 87), ("ad_120", "scope_70", 25)]
    assert plan.unallocated_budget_usd == 0
    last = next(a for a in plan.allocations if a.ad_id == "ad_117")
    assert last.limited_by == "budget" and last.cap_sources == ()


def test_case_35_ad_limit_closed_dealer(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_35"])
    assert triples(plan) == [("ad_76", "scope_126", 50)]
    assert plan.unallocated_budget_usd == 20
    ex = {(e.ad_id, e.scope_id): e for e in plan.excluded}
    assert ex[("ad_75", "scope_126")].reason_code == al.NO_CAPACITY


# ---- question-driven rules -------------------------------------------------


def test_case_82_question_shared_cap(store, reqs):
    r = reqs["case_82"]
    plan, _ = al.plan_case(store, r)
    # ad_135 limit 72 first (cheaper), ad_136 limit 53 but shared cap $110 leaves 38
    assert triples(plan) == [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)]
    assert plan.unallocated_budget_usd == 15
    last = next(a for a in plan.allocations if a.ad_id == "ad_136")
    assert [s.kind for s in last.cap_sources] == ["question_shared_cap"]
    # without the shared cap the ad limits alone would spend the full budget
    c = cons(r, shared_cap_usd=None, shared_cap_ads=[], shared_cap_history=[])
    plan2, _ = al.plan_case(store, r, c)
    assert triples(plan2) == [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 53)]


def test_case_87_pending_ad_never_funded(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_87"])
    assert triples(plan) == [("ad_12", "scope_360", 65)]
    assert plan.unallocated_budget_usd == 65
    ex = {e.ad_id: e for e in plan.excluded}
    assert ex["ad_13"].reason_code == al.PRIMARY_NOT_CONFIRMED and ex["ad_13"].source_ids


def test_min_confirmed_outcomes_rule(store, reqs):
    r = reqs["case_43"]  # "Require at least 9 confirmed outcomes"; ad_41=20, ad_42=11
    assert cons(r).min_confirmed_outcomes == 9
    plan, _ = al.plan_case(store, r)
    assert triples(plan) == [("ad_41", "scope_333", 160)]
    assert not any(e.reason_code == al.BELOW_MIN_OUTCOMES for e in plan.excluded)
    # raise the bar to 12: ad_42 (11 outcomes) is excluded with a reason, ad_41 still funded
    plan2, _ = al.plan_case(store, r, cons(r, min_confirmed_outcomes=12))
    assert triples(plan2) == [("ad_41", "scope_333", 160)]
    assert {e.ad_id: e.reason_code for e in plan2.excluded}["ad_42"] == al.BELOW_MIN_OUTCOMES
    # at 21 nobody qualifies -> everything stays unallocated
    plan3, _ = al.plan_case(store, r, cons(r, min_confirmed_outcomes=21))
    assert plan3.allocations == [] and plan3.unallocated_budget_usd == 160


def test_rule_functions_are_standalone(store, reqs):
    r = reqs["case_43"]
    _, pairs = al.plan_case(store, r)
    ctx = al.Context(r, cons(r, min_confirmed_outcomes=12), build_capacity(store, r))
    by_ad = {p.ad_id: al.Candidate(p) for p in pairs}
    assert al.rule_min_confirmed_outcomes(by_ad["ad_41"], ctx) is None
    ex = al.rule_min_confirmed_outcomes(by_ad["ad_42"], ctx)
    assert ex.reason_code == al.BELOW_MIN_OUTCOMES and "11" in ex.detail
    assert al.rule_primary_confirmed(by_ad["ad_41"], ctx) is None
    assert al.rule_secondary_ok(by_ad["ad_41"], ctx) is None


def test_case_36_value_terms(store, reqs):
    r = reqs["case_36"]  # blank outcome_value; $22 for ad_09, $25 for ad_11
    assert r.outcome_value_usd is None and cons(r).value_terms == {"ad_09": 22.0, "ad_11": 25.0}
    plan, pairs = al.plan_case(store, r)
    # ad_09: 280*22-1340.64 = 4819.36 ; ad_11: 224*25-1340.64 = 4259.36 -> ad_09 leads
    assert triples(plan) == [("ad_09", "scope_1379", 125)] and plan.unallocated_budget_usd == 0
    nets = {p.ad_id: p.primary.value for p in pairs}
    assert nets == {"ad_09": 4819.36, "ad_11": 4259.36}
    assert all(p.primary.status == "confirmed" for p in pairs)
    # swapping the terms flips the leader (case_296 has $18/$25 and goes to ad_124)
    plan2, _ = al.plan_case(store, reqs["case_296"])
    assert triples(plan2) == [("ad_124", "scope_1402", 155)]
    # no value basis at all -> nothing is funded
    plan3, pairs3 = al.plan_case(store, r, cons(r, value_terms={}))
    assert plan3.allocations == [] and plan3.unallocated_budget_usd == 125
    assert {e.reason_code for e in plan3.excluded if e.ad_id} == {al.NO_VALUE_BASIS}
    assert all(p.primary.value is None for p in pairs3)


def test_incentive_is_subtracted_from_value(store, reqs):
    r = replace(reqs["case_36"], incentive_cost_usd=2.0)
    _, pairs = al.plan_case(store, r)
    nets = {p.ad_id: p.primary.value for p in pairs}
    assert nets == {"ad_09": round(280 * 20 - 1340.64, 2), "ad_11": round(224 * 23 - 1340.64, 2)}


def test_value_terms_not_yet_effective_are_ignored(store, reqs):
    r = reqs["case_36"]
    c = cons(r, value_terms_effective_on="2026-12-17")  # as_of is 2026-12-16
    ctx = al.Context(r, c, build_capacity(store, r))
    assert al.resolve_unit_value(ctx, "scope_1379", "ad_09") == (None, "")


def test_nonpositive_net_rule(store, reqs):
    r = reqs["case_36"]
    c = cons(r, value_terms={"ad_09": 1.0, "ad_11": 25.0})  # ad_09: 280*1 - 1340.64 < 0
    plan, _ = al.plan_case(store, r, c)
    assert triples(plan) == [("ad_11", "scope_1379", 125)]
    assert {e.ad_id: e.reason_code for e in plan.excluded}["ad_09"] == al.NONPOSITIVE_NET


# ---- indivisible blocks ------------------------------------------------------


def test_block_max_outcomes_case_54(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_54"])
    # ad_41 $150 -> floor(150/1453.08*108)=11 ; ad_42 $71 -> floor(71/1453.08*156)=7 ; one block only
    assert plan.mode == "block"
    assert triples(plan) == [("ad_41", "scope_336", 150)] and plan.unallocated_budget_usd == 10
    assert {e.ad_id: e.reason_code for e in plan.excluded if e.ad_id}["ad_42"] == al.BLOCK_NOT_SELECTED
    assert al.project_outcomes(Fraction(150), 1453.08, 108) == 11
    assert al.project_outcomes(Fraction(71), 1453.08, 156) == 7


def test_block_larger_block_wins_case_197(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_197"])
    # ad_75 $69 -> 20 ; ad_76 $142 -> 32
    assert triples(plan) == [("ad_76", "scope_417", 142)] and plan.unallocated_budget_usd == 13


def test_block_net_value_case_59(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_59"])
    # ad_101: 21*(9.20-0.55)-135 = 46.65 ; ad_102: 28*(6.30-0.55)-135 = 26.00
    assert triples(plan) == [("ad_101", "scope_340", 135)] and plan.unallocated_budget_usd == 0
    assert "net 46.65" in plan.allocations[0].detail


def test_block_nonpositive_net_leaves_budget_case_470(store, reqs):
    plan, _ = al.plan_case(store, reqs["case_470"])
    assert plan.allocations == [] and plan.unallocated_budget_usd == 135
    assert {e.reason_code for e in plan.excluded if e.ad_id} == {al.NONPOSITIVE_NET}
    assert any("unallocated" in n for n in plan.notes)


def test_block_never_partial(store, reqs):
    # shrink the budget below every block price -> nothing booked, no partial placement
    r = replace(reqs["case_54"], budget_usd=70.0)
    plan, _ = al.plan_case(store, r)
    assert plan.allocations == [] and plan.unallocated_budget_usd == 70
    assert {e.ad_id: e.reason_code for e in plan.excluded if e.ad_id} == {
        "ad_41": al.BLOCK_EXCEEDS_BUDGET, "ad_42": al.BLOCK_EXCEEDS_BUDGET}


def test_fixed_option_menu_cases_293_442(store, reqs):
    p293, _ = al.plan_case(store, reqs["case_293"])
    # Seattle $60 + Boston $60: combined 4/40 = 10% <= 10% (inclusive) beats the $100 bundle (17 vs 20)
    assert p293.mode == "options"
    assert triples(p293) == [("ad_12", "scope_292", 60), ("ad_13", "scope_291", 60)]
    assert p293.unallocated_budget_usd == 0
    p442, _ = al.plan_case(store, reqs["case_442"])
    # per-market 12% cap kills the Seattle video (15%) -> bundle (Seattle 8.3%, Boston 5.6%)
    assert triples(p442) == [("ad_12", "scope_294", 58), ("ad_13", "scope_293", 42)]
    assert p442.unallocated_budget_usd == 20


# ---- all scored requests -------------------------------------------------------


def test_all_scored_cases_respect_budget_and_capacity(store, reqs):
    scored = [r for r in reqs.values() if not r.is_sample]
    assert len(scored) == 500
    kinds = {"full": 0, "partial": 0, "nothing": 0}
    for r in scored:
        c = extract_constraints(r.question, asdict(r))
        plan, pairs = al.plan_case(store, r, c)
        total = sum(a.amount_usd for a in plan.allocations)
        assert all(isinstance(a.amount_usd, int) and a.amount_usd > 0 for a in plan.allocations), r.case_id
        assert total <= r.budget_usd, r.case_id
        assert plan.unallocated_budget_usd == r.budget_usd - total, r.case_id
        # replay on a fresh capacity model: no pool (scope cap, ad limit, shared cap) is overdrawn
        cap = build_capacity(store, r, c)
        for a in plan.allocations:
            cap.consume(a.scope_id, a.ad_id, a.amount_usd)  # raises ValueError on overdraw
        assert len({(a.ad_id, a.scope_id) for a in plan.allocations}) == len(plan.allocations), r.case_id
        # funded placements are confirmed and within the secondary limit (option menus use projected counts)
        by_key = {p.key: p for p in pairs}
        if plan.mode != "options":
            for a in plan.allocations:
                p = by_key[(a.ad_id, a.scope_id)]
                assert p.secondary.status == "confirmed" and p.secondary.meets_limit is True, r.case_id
                assert p.qualifying_outcomes and p.primary.status == "confirmed", r.case_id
        kinds["nothing" if not plan.allocations else "full" if plan.unallocated_budget_usd == 0 else "partial"] += 1
    assert sum(kinds.values()) == 500 and kinds["nothing"] <= 5
