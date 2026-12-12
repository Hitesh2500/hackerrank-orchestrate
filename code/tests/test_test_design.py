import csv
import json
from dataclasses import asdict

import pytest

import campaign_agent.data.store as store_module
from campaign_agent.constraints import extract_constraints
from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine import test_design as td
from campaign_agent.engine.allocator import plan_case
from campaign_agent.paths import DATASET_DIR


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
def samples():
    with open(DATASET_DIR / "sample_output.csv", newline="", encoding="utf-8") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


_cache: dict[str, tuple] = {}


def run(store, reqs, cid):
    """(request, constraints, plan, pairs, proposals) memoised across tests."""
    if cid not in _cache:
        r = reqs[cid]
        c = extract_constraints(r.question, asdict(r))
        plan, pairs = plan_case(store, r, c)
        _cache[cid] = (r, c, plan, pairs, td.propose_tests_detailed(store, r, c, plan, pairs))
    return _cache[cid]


def one(store, reqs, cid):
    props = run(store, reqs, cid)[4]
    assert len(props) == 1, cid
    return props[0].entry


# ---- arithmetic ---------------------------------------------------------------


def test_arithmetic():
    assert td.delivery_days(15, 18) == 1 and td.delivery_days(24, 12) == 2 and td.delivery_days(25, 12) == 3
    assert td.result_ready_on("2026-01-28", 1, 2) == "2026-01-31"
    assert td.result_ready_on("2026-02-27", 1, 2) == "2026-03-02"  # month rollover
    assert td.estimate_test_cost(2, 22, 6) == 50 and td.estimate_test_cost(2, 25) == 50
    assert isinstance(td.estimate_test_cost(2, 12.5), int) and td.estimate_test_cost(2, 12.25) == 24.5


# ---- worked samples -----------------------------------------------------------

SAMPLE_PROPOSED = {"case_01", "case_30", "case_32", "case_33", "case_34", "case_636", "case_637"}


def test_samples_proposed_exactly_where_sample_has_one(store, reqs, samples):
    got = {cid for cid in samples if run(store, reqs, cid)[4]}
    expected = {cid for cid, row in samples.items()
                if any(c["status"] == "proposed" for c in json.loads(row["comparisons_json"]))}
    assert expected == SAMPLE_PROPOSED
    assert got == expected


@pytest.mark.parametrize("cid", sorted(SAMPLE_PROPOSED))
def test_sample_shape(store, reqs, samples, cid):
    e = one(store, reqs, cid)
    want = next(c for c in json.loads(samples[cid]["comparisons_json"]) if c["status"] == "proposed")
    assert e["status"] == "proposed" and e["comparison_id"] is None
    assert len(e["arms"]) == 2 and e["varied"] and e["held_fixed"]
    assert all(isinstance(x, str) for k in ("arms", "varied", "held_fixed") for x in e[k])
    assert e["decision_rule"].startswith(("Switch", "Awaiting", "Run only"))
    assert "stays at or below" in e["decision_rule"]  # operator/limit of the request, as in the samples
    # unpriced samples carry no feasibility fields; priced ones match the sample numbers
    for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
        assert (k in e) == (k in want), (cid, k)
        if k in want:
            assert e[k] == want[k] and type(e[k]) is type(want[k])
    assert "fits_deadline" not in e  # no result date stated in the samples


def test_case_636_fits_budget(store, reqs):
    e = one(store, reqs, "case_636")
    assert (e["estimated_cost_usd"], e["available_for_test_usd"], e["fits_budget"]) == (50, 60, True)
    r, c, plan, _, _ = run(store, reqs, "case_636")
    assert e["available_for_test_usd"] == plan.unallocated_budget_usd == 60
    assert "ad_139" in e["arms"][0]


def test_case_637_does_not_fit(store, reqs):
    e = one(store, reqs, "case_637")
    assert (e["estimated_cost_usd"], e["available_for_test_usd"], e["fits_budget"]) == (50, 30, False)


# ---- deadlines ----------------------------------------------------------------


def test_ikea_deadline_by_hand(store, reqs):
    # ad-limit_10: test slot Jan 28 (day zero), 15 recipients/arm at 18/day -> 1 delivery day, +2 review days
    e = one(store, reqs, "case_50")
    assert e["start_date"] == "2026-01-28" and e["delivery_days"] == 1 and e["review_days"] == 2
    assert e["result_ready_on"] == "2026-01-31" and e["result_deadline"] == "2026-01-31"
    assert e["fits_deadline"] is True  # inclusive deadline
    assert e["estimated_cost_usd"] == 2 * 22 + 6 == 50
    assert e["available_for_test_usd"] == 51 and e["fits_budget"] is True
    r, c, plan, pairs, _ = run(store, reqs, "case_50")
    assert "ad-limit_10" in td.propose_tests(store, r, c, plan, pairs)[0]["source_ids"]
    # case_88: same quote, but the balance after the rollout is only 17
    e88 = one(store, reqs, "case_88")
    assert (e88["estimated_cost_usd"], e88["available_for_test_usd"], e88["fits_budget"]) == (50, 17, False)
    assert e88["fits_deadline"] is True


def test_deadline_boundary_is_inclusive_and_one_day_later_fails(store, reqs):
    ok, late = one(store, reqs, "case_138"), one(store, reqs, "case_426")
    assert ok["result_ready_on"] == "2026-12-13" == ok["result_deadline"] and ok["fits_deadline"] is True
    assert ok["estimated_cost_usd"] == 46 and ok["available_for_test_usd"] == 46 and ok["fits_budget"] is True
    assert late["result_ready_on"] == "2026-12-14" and late["fits_deadline"] is False
    assert late["fits_budget"] is True  # a budget fit does not rescue a missed deadline


def test_unstated_deadline_gives_no_fits_deadline(store, reqs):
    e = one(store, reqs, "case_121")  # priced in the question only ($27/arm + $6 setup), no result date
    assert e["estimated_cost_usd"] == 60 and e["fits_budget"] is True and e["available_for_test_usd"] == 62
    assert "fits_deadline" not in e and "result_ready_on" not in e


# ---- standard vs accelerated --------------------------------------------------


def test_standard_vs_accelerated_picks_option_that_meets_deadline(store, reqs):
    r, *_ = run(store, reqs, "case_433")
    q = td.find_test_quote(store, r, run(store, reqs, "case_433")[1])
    assert q.limit_id == "ad-limit_698"  # not the provisional 697 or the future roster 699
    assert [o.name for o in q.options] == ["standard", "accelerated"] and q.mutually_exclusive
    e = one(store, reqs, "case_433")
    # standard: Feb 22 + ceil(24/12)=2 + 2 = Feb 26 (misses Feb 25); accelerated: + ceil(16/16)=1 + 2 = Feb 25
    assert e["option"] == "accelerated" and e["estimated_cost_usd"] == 22
    assert e["result_ready_on"] == "2026-02-25" and e["fits_deadline"] is True and e["fits_budget"] is True
    assert "2026-02-26" in e["feasibility_note"] and "misses" in e["feasibility_note"]


def test_no_option_fits(store, reqs):
    # case_459: accelerated has only 13 approved recipients per arm for the 16 needed; standard lands Feb 26
    e = one(store, reqs, "case_459")
    assert e["option"] == "standard" and e["result_ready_on"] == "2026-02-26"
    assert e["fits_deadline"] is False and e["fits_budget"] is True and e["estimated_cost_usd"] == 28
    assert "13 approved recipients" in e["feasibility_note"]


def test_option_choice_cheapest_that_fits():
    quote = td.TestQuote(2, None, 0.0, [td.SlotOption("standard", 28, 24, 30, 12), td.SlotOption("accelerated", 22, 16, 17, 16)],
                         2, "2026-02-22", "ad_limit", mutually_exclusive=True)
    assert td.evaluate_options(quote, 30, "2026-02-27").chosen.option == "accelerated"  # both fit -> cheapest
    assert td.evaluate_options(quote, 30, "2026-02-27", prefer_larger_sample=True).chosen.option == "standard"
    assert td.evaluate_options(quote, 25, "2026-02-27").chosen.option == "accelerated"  # standard too dear
    assert td.evaluate_options(quote, 21, "2026-02-27").chosen.fits_budget is False
    # no deadline given -> fits_deadline stays unknown
    assert td.evaluate_options(quote, 30, None).chosen.fits_deadline is None


# ---- when to propose ----------------------------------------------------------


def test_conditional_followup_only_when_settled_count_is_zero(store, reqs):
    zero = run(store, reqs, "case_55")  # ad_46 settled at zero
    pending = run(store, reqs, "case_232")  # ad_102 count still pending
    assert len(zero[4]) == 1 and pending[4] == []
    e = zero[4][0].entry
    assert "does not change today's allocation" in e["decision_rule"] and "ad_46" in e["arms"][0]
    assert zero[2].allocations and zero[2].unallocated_budget_usd == 60  # untouched by the follow-up


def test_draft_test_awaiting_approval_is_noted_and_spend_unchanged(store, reqs):
    r, c, plan, pairs, props = run(store, reqs, "case_82")
    before = (plan.unallocated_budget_usd, [a.amount_usd for a in plan.allocations])
    e = props[0].entry
    assert e["decision_rule"].startswith("Awaiting approval") and "should the ad show a passing test result" in e["varied"][0]
    td.propose_tests(store, r, c, plan, pairs)
    assert (plan.unallocated_budget_usd, [a.amount_usd for a in plan.allocations]) == before


def test_pending_secondary_alone_does_not_trigger(store, reqs):
    for cid in ("case_04", "case_13", "case_19", "case_103"):  # pending evidence / a "follow-up" slot, no test asked
        assert run(store, reqs, cid)[4] == [], cid


def test_internal_keys_strip(store, reqs):
    r, c, plan, pairs, _ = run(store, reqs, "case_50")
    out = td.propose_tests(store, r, c, plan, pairs)[0]
    assert "source_ids" in out and "source_ids" not in td.strip_internal(out)
    props = td.propose_tests_detailed(store, r, c, plan, pairs)
    assert "source_ids" not in props[0].to_json(internal=False)


# ---- all scored requests ------------------------------------------------------


def test_all_500_scored(store, reqs):
    scored = [r for r in reqs.values() if not r.is_sample]
    assert len(scored) == 500
    n = priced = fb_true = fb_false = fd_true = fd_false = 0
    for r in scored:
        _, c, plan, pairs, props = run(store, reqs, r.case_id)
        assert len(props) <= 1
        for p in props:
            e = p.entry
            n += 1
            assert e["status"] == "proposed" and e["comparison_id"] is None
            assert len(e["arms"]) == 2 and e["varied"] and e["held_fixed"] and e["decision_rule"]
            if "estimated_cost_usd" in e:
                priced += 1
                assert e["available_for_test_usd"] == plan.unallocated_budget_usd
                assert e["fits_budget"] is (e["estimated_cost_usd"] <= e["available_for_test_usd"])
                fb_true += e["fits_budget"]
                fb_false += not e["fits_budget"]
                if "fits_deadline" in e:
                    assert isinstance(e["fits_deadline"], bool)
                    assert e["fits_deadline"] is (e["result_ready_on"] <= e["result_deadline"])
                    fd_true += e["fits_deadline"]
                    fd_false += not e["fits_deadline"]
            else:
                assert not any(k in e for k in ("fits_budget", "fits_deadline", "available_for_test_usd"))
    assert n >= 100 and priced == 20 and (fb_true, fb_false) == (12, 8) and (fd_true, fd_false) == (4, 2)
