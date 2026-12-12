"""Metrics calculator (issue #8): sample parity + unit tests."""

import csv
import json

import pytest

from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.data.models import Delivery, Request
from campaign_agent.data.models import OutcomeReport as OR
from campaign_agent.data.models import SecondaryReport as SR
from campaign_agent.engine.metrics import compute_case_metrics, compute_pair, metrics_to_json
from campaign_agent.engine.snapshots import select_case_snapshots
from campaign_agent.paths import DATASET_DIR

SAMPLE_OUT = DATASET_DIR / "sample_output.csv"


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


@pytest.fixture(scope="module")
def sample_rows():
    with SAMPLE_OUT.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _close(a, b):
    return a == b if a is None or b is None else abs(a - b) <= 0.005 + 1e-9


def test_sample_parity(store, reqs, sample_rows):
    """Every sample decision_metrics_json entry reproduced (pairs, values, statuses, meets_limit)."""
    assert len(sample_rows) == 37
    total = matched = 0
    bad: list[str] = []
    for row in sample_rows:
        req = reqs[row["case_id"]]
        expected = {(e["ad_variant_id"], e["scope"]["scope_id"]): e for e in json.loads(row["decision_metrics_json"])}
        got = {p.key: p.to_json() for p in compute_case_metrics(store, req)}
        if set(got) != set(expected):
            bad.append(f"{req.case_id}: pairs differ {set(got) ^ set(expected)}")
        for key, e in expected.items():
            total += 1
            g = got.get(key)
            if g is None:
                continue
            ok = (
                _close(e["primary"]["value"], g["primary"]["value"])
                and e["primary"]["status"] == g["primary"]["status"]
                and e["primary"]["name"] == g["primary"]["name"]
                and e["primary"]["unit"] == g["primary"]["unit"]
                and _close(e["secondary"]["value"], g["secondary"]["value"])
                and e["secondary"]["status"] == g["secondary"]["status"]
                and e["secondary"]["meets_limit"] == g["secondary"]["meets_limit"]
                and e["secondary"]["operator"] == g["secondary"]["operator"]
                and e["secondary"]["limit"] == g["secondary"]["limit"]
                and e["secondary"]["name"] == g["secondary"]["name"]
                and e.get("spend_usd", g["spend_usd"]) == g["spend_usd"]
                and e.get("qualifying_outcomes", g["qualifying_outcomes"]) == g["qualifying_outcomes"]
            )
            if ok:
                matched += 1
            else:
                bad.append(f"{req.case_id} {key}: expected {e} got {g}")
    assert not bad, "\n".join(bad[:10])
    assert matched == total == 270


def test_json_shape_matches_contract(store, reqs):
    p = compute_case_metrics(store, reqs["case_01"])[0].to_json()
    assert list(p) == ["ad_variant_id", "scope", "spend_usd", "qualifying_outcomes", "primary", "secondary"]
    assert list(p["scope"]) == ["scope_id"]
    assert list(p["primary"]) == ["name", "value", "unit", "status"]
    assert list(p["secondary"]) == ["name", "value", "unit", "status", "limit", "operator", "meets_limit"]
    json.dumps(p)


def test_include_counts_flag(store, reqs):
    plain = compute_case_metrics(store, reqs["case_01"])[0]
    counted = compute_case_metrics(store, reqs["case_01"], include_counts=True)[0]
    assert "numerator" not in plain.to_json()["secondary"]
    s = counted.to_json()["secondary"]
    assert s["numerator"] is not None and s["denominator"]
    assert plain.to_json(include_counts=True)["secondary"]["denominator"] == s["denominator"]


def test_case_01_pending_secondary_and_provenance(store, reqs):
    pairs = {p.key: p for p in compute_case_metrics(store, reqs["case_01"])}
    p = pairs[("ad_12", "scope_29")]
    assert p.secondary.status == "pending" and p.secondary.value is None and p.secondary.meets_limit is None
    assert "delivery_04" in p.delivery_ids and "secondary-report_04" in p.secondary_report_ids
    assert "secondary-report_05" not in p.source_ids  # post-cutoff report never cited
    assert all(i.startswith(("delivery_", "outcome-report_", "secondary-report_")) for i in p.source_ids)


def test_pooled_pairs_use_all_deliveries(store, reqs):
    """Scored cases (not in the samples) with two deliveries for one (scope, ad)."""
    p = {q.key: q for q in compute_case_metrics(store, reqs["case_107"], include_counts=True)}[("ad_156", "scope_160")]
    assert p.delivery_ids == ("delivery_574", "delivery_575") and "pooled_deliveries" in p.flags
    assert len(p.outcome_report_ids) == len(p.secondary_report_ids) == 2
    assert p.spend_usd == round(sum(store.delivery(d).spend_usd for d in p.delivery_ids), 2) == 582.48
    assert p.qualifying_outcomes == 168 and p.primary.value == round(582.48 / 168, 2)
    assert (p.secondary.numerator, p.secondary.denominator) == (80, 936)


def test_case_58_pending_primary_at_cutoff(store, reqs):
    """Both outcome rows pending at as_of (final report dated 2026-09-01 is after the cutoff)."""
    p = {q.key: q for q in compute_case_metrics(store, reqs["case_58"])}[("ad_184", "scope_241")]
    assert (p.primary.status, p.primary.value, p.qualifying_outcomes) == ("pending", None, None)
    assert "outcome-report_5214" not in p.source_ids


def test_case_161_restated_count_used(store, reqs):
    """delivery_649: 90 retained orders restated to 83 by a signed return reconciliation (both <= as_of)."""
    p = {q.key: q for q in compute_case_metrics(store, reqs["case_161"])}[("ad_173", "scope_208")]
    assert "outcome-report_5217" in p.outcome_report_ids and "outcome-report_1354" not in p.outcome_report_ids


def test_ineligible_and_peer_scopes_excluded(store, reqs, sample_rows):
    for row in sample_rows:
        scopes = {s.scope_id: s for s in store.scopes(row["case_id"])}
        for p in compute_case_metrics(store, reqs[row["case_id"]]):
            assert scopes[p.scope_id].eligible is True


# ---- synthetic unit tests ---------------------------------------------------------------
def make_req(**kw):
    base = dict(case_id="c", campaign_id="k", question="", as_of="2026-01-10", decision_deadline=None,
                budget_usd=100.0, objective="cost_per_outcome", success_event="e", outcome_value_usd=None,
                incentive_cost_usd=None, secondary_metric="m", secondary_operator="<=", secondary_limit_pct=10.0)
    base.update(kw)
    return Request(**base)


def pair(req, dels, outs, secs):
    ds = [Delivery(f"d{i}", "s", "2026-01-01", 1, 1, None, None, sp, "ad") for i, sp in enumerate(dels)]
    orows = [OR(f"o{i}", f"d{i}", "e", "outcome", c, "2026-01-05", None if c is not None else "2026-01-12", None)
             for i, c in enumerate(outs)]
    srows = [SR(f"s{i}", f"d{i}", "m", n, den, 7, "2026-01-05", None if n is not None else "2026-01-12")
             for i, (n, den) in enumerate(secs)]
    snaps = select_case_snapshots(req, ds, orows, srows)
    return compute_pair(req, "ad", "s", ds, snaps)


def test_cost_per_outcome_pooled_and_equal_limit_passes():
    p = pair(make_req(), [30.0, 20.0], [4, 1], [(1, 10), (1, 10)])  # 50/5 = 10 ; 10% == limit
    assert (p.primary.value, p.primary.status, p.spend_usd, p.qualifying_outcomes) == (10.0, "confirmed", 50.0, 5)
    assert (p.secondary.value, p.secondary.meets_limit) == (10.0, True)


def test_ge_operator_and_fail():
    p = pair(make_req(secondary_operator=">=", secondary_limit_pct=80.0), [10.0], [2], [(79, 100)])
    assert p.secondary.value == 79.0 and p.secondary.meets_limit is False


def test_zero_outcomes_unavailable_cpo_but_confirmed_for_max_outcomes():
    p = pair(make_req(), [10.0], [0], [(0, 10)])
    assert (p.primary.value, p.primary.status) == (None, "unavailable")
    assert (p.secondary.value, p.secondary.meets_limit) == (0.0, True)  # measured 0 stays 0
    q = pair(make_req(objective="max_confirmed_outcomes"), [10.0], [0], [(0, 10)])
    assert (q.primary.value, q.primary.status, q.primary.unit) == (0, "confirmed", "count")


def test_net_value_and_incentive():
    p = pair(make_req(objective="net_value", outcome_value_usd=26.0), [58.0], [19], [(1, 10)])
    assert p.primary.value == 436.0 and p.primary.unit == "USD"
    q = pair(make_req(objective="net_value", outcome_value_usd=26.0, incentive_cost_usd=1.0), [58.0], [19], [(1, 10)])
    assert q.primary.value == 417.0
    r = pair(make_req(objective="net_value"), [58.0], [19], [(1, 10)])
    assert (r.primary.value, r.primary.status) == (None, "unavailable")


def test_any_pending_pooled_delivery_makes_pair_pending():
    p = pair(make_req(), [30.0, 20.0], [4, None], [(1, 10), (None, 10)])
    assert (p.primary.status, p.primary.value, p.qualifying_outcomes) == ("pending", None, None)
    assert (p.secondary.status, p.secondary.value, p.secondary.meets_limit) == ("pending", None, None)


def test_zero_denominator_unavailable():
    p = pair(make_req(), [10.0], [1], [(0, 0)])
    assert (p.secondary.status, p.secondary.value, p.secondary.meets_limit) == ("unavailable", None, None)


def test_missing_secondary_report_unavailable():
    p = pair(make_req(), [10.0], [1], [])
    assert p.secondary.status == "unavailable" and p.secondary.meets_limit is None


def test_metrics_to_json_roundtrip(store, reqs):
    pairs = compute_case_metrics(store, reqs["case_03"])
    arr = metrics_to_json(pairs)
    assert arr == [p.to_json() for p in pairs] and arr[0]["primary"]["name"] == "max_confirmed_outcomes"
