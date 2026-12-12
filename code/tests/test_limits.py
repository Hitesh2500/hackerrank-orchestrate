import csv
import json
from dataclasses import asdict

import pytest

from campaign_agent.constraints import extract_constraints
from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine.limits import (
    EPS,
    CapacityModel,
    build_capacity,
    classify_reason,
    parse_limit_reason,
    parse_limit_row,
    resolve_effective_limits,
    row_cap_usd,
)
from campaign_agent.paths import DATASET_DIR


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


def _rows(store, case_id):
    return store.ad_limits([s.scope_id for s in store.scopes(case_id)])


def _cons(r):
    return extract_constraints(r.question, asdict(r))


# ---- effective row resolution ---------------------------------------------


def test_scope_1017_ad_50_zero_then_future_release(store, reqs):
    rows = _rows(store, "case_557")
    assert reqs["case_557"].as_of == "2026-12-17"
    # as_of 12-17: updated approval (0, effective 12-16) wins; next release (reported 12-17, effective 12-21) not yet.
    eff = resolve_effective_limits(rows, "2026-12-17")[("scope_1017", "ad_50")]
    assert eff.limit_id == "ad-limit_429" and row_cap_usd(eff) == 0.0
    # before the update: provisional 125; after the release: 125 again
    assert row_cap_usd(resolve_effective_limits(rows, "2026-12-12")[("scope_1017", "ad_50")]) == 125.0
    assert resolve_effective_limits(rows, "2026-12-21")[("scope_1017", "ad_50")].limit_id == "ad-limit_430"
    # before the provisional row nothing is effective
    assert ("scope_1017", "ad_50") not in resolve_effective_limits(rows, "2026-12-10")
    cap = build_capacity(store, reqs["case_557"])
    assert cap.cap_for("scope_1017", "ad_50") == 0.0
    assert not cap.fundable("scope_1017", "ad_50")
    assert any(s.source_id == "ad-limit_429" for s in cap.sources("scope_1017", "ad_50"))


def test_remaining_capacity_zero_overrides_positive_max(store):
    from campaign_agent.data import AdLimit

    row = AdLimit("x", "s", "a", 55.0, 0, "2026-01-01", "2026-01-01", "r")
    assert row_cap_usd(row) == 0.0
    # positive remaining_capacity is a unit count: dollars stay max_spend_usd
    assert row_cap_usd(AdLimit("x", "s", "a", 55.0, 12, "2026-01-01", "2026-01-01", "r")) == 55.0
    assert row_cap_usd(AdLimit("x", "s", "a", None, 7, "2026-01-01", "2026-01-01", "r")) is None


def test_scope_1006_ad_117_ignores_next_release(store, reqs):
    assert reqs["case_544"].as_of == "2026-07-15"
    cap = build_capacity(store, reqs["case_544"])
    assert cap.effective_limit("scope_1006", "ad_117").limit_id == "ad-limit_419"
    assert cap.cap_for("scope_1006", "ad_117") == 150.0  # next release (07-19) ignored


def test_updated_zero_beats_future_release_case_370(store, reqs):
    cap = build_capacity(store, reqs["case_370"])  # as_of 2026-03-25
    assert cap.effective_limit("scope_883", "ad_41").limit_id == "ad-limit_309"
    assert cap.cap_for("scope_883", "ad_41") == 0.0
    cap2 = build_capacity(store, reqs["case_499"])
    assert cap2.cap_for("scope_970", "ad_41") == 160.0  # same texts, positive update


def test_every_pair_has_effective_row_at_as_of(store, reqs):
    for cid, r in reqs.items():
        rows = _rows(store, cid)
        eff = resolve_effective_limits(rows, r.as_of)
        assert {(x.scope_id, x.ad_id) for x in rows} == set(eff), cid


def test_no_limit_row_means_scope_cap_only(store, reqs):
    cap = build_capacity(store, reqs["case_02"])
    assert cap.effective_limit("scope_54", "ad_05") is None
    assert cap.cap_for("scope_54", "ad_05") == 77.0
    assert [s.kind for s in cap.sources("scope_54", "ad_05")] == ["scope"]


# ---- scope cap sharing ------------------------------------------------------


def test_case_16_shared_london_scope_cap(store, reqs):
    cap = build_capacity(store, reqs["case_16"], _cons(reqs["case_16"]))
    assert cap.cap_for("scope_93", "ad_69") == 30.0  # ad-limit_05 binds
    assert cap.cap_for("scope_93", "ad_70") == 75.0  # scope cap only
    assert cap.cap_for("scope_121", "ad_70") == 89.0
    assert {s.source_id for s in cap.sources("scope_93", "ad_69")} == {"scope_93", "ad-limit_05"}
    cap.consume("scope_93", "ad_69", 30)
    assert cap.available("scope_93", "ad_70") == 45.0  # shared pool
    cap.consume("scope_93", "ad_70", 45)
    assert cap.available("scope_93", "ad_70") == 0.0
    assert cap.available("scope_93", "ad_69") == 0.0
    cap.consume("scope_121", "ad_70", 89)
    with pytest.raises(ValueError):
        cap.consume("scope_121", "ad_70", 0.5)


def test_consume_clone_isolated(store, reqs):
    cap = build_capacity(store, reqs["case_16"])
    c2 = cap.clone()
    c2.consume("scope_93", "ad_70", 40)
    assert cap.available("scope_93", "ad_70") == 75.0 and c2.available("scope_93", "ad_70") == 35.0


def test_null_scope_cap_and_ad_cap_only(store, reqs):
    cap = build_capacity(store, reqs["case_63"])  # eligible scope_345 with NULL scope cap
    assert cap.cap_for("scope_345", "ad_28") == 131.0  # block price from the ad limit only
    assert cap.cap_for("scope_345", "ad_999") is None  # unconstrained
    assert cap.available("scope_345", "ad_999") is None
    assert cap.sources("scope_345", "ad_28")[0].source_id.startswith("ad-limit_")


def test_ineligible_scope_is_zero(store, reqs):
    cap = build_capacity(store, reqs["case_04"], _cons(reqs["case_04"]))
    assert cap.cap_for("scope_04", "ad_16") == 0.0
    assert any(s.kind == "scope_ineligible" for s in cap.sources("scope_04", "ad_16"))
    assert cap.cap_for("scope_69", "ad_16") == 81.0


def test_closed_market_pool(store, reqs):
    r = reqs["case_04"]
    cap = build_capacity(store, r, _cons(r))  # Boston closed: already 0 in the data, only recorded
    assert cap.closed_market_scopes == {"Boston": ["scope_04", "scope_103"]}
    assert cap.cap_for("scope_103", "ad_16") == 0.0
    cap = build_capacity(store, r, _cons(r), apply_closed_markets=True)
    assert "closed_market" in {s.kind for s in cap.sources("scope_103", "ad_16")}
    assert cap.sources("scope_69", "ad_16")[0].source_id == "scope_69"
    # case_35: "dealer stopped taking appointments" is NOT a market closure (ad_76 still funded in the sample)
    r35 = reqs["case_35"]
    assert build_capacity(store, r35, _cons(r35)).cap_for("scope_126", "ad_76") == 50.0
    assert build_capacity(store, r35, _cons(r35)).cap_for("scope_126", "ad_75") == 0.0


def test_question_shared_cap_pool(store, reqs):
    r = reqs["case_82"]  # shared cap 110 on ad_135+ad_136 across both scopes, in force 2026-10-05
    cap = build_capacity(store, r, _cons(r))
    pool = next(p for p in cap.pools if p.source.kind == "question_shared_cap")
    assert pool.amount == 110.0 and pool.source.source_id == "case_82"
    a135 = cap.cap_for("scope_1381", "ad_135")
    a136 = cap.cap_for("scope_1382", "ad_136")
    assert a135 <= 72.0 and a136 <= 110.0  # ad limits tighter than / bounded by the shared pool
    cap.consume("scope_1381", "ad_135", 72.0)
    assert cap.available("scope_1382", "ad_136") <= 110.0 - 72.0 + EPS
    assert any(s.kind == "question_shared_cap" for s in cap.sources("scope_1382", "ad_136"))


def test_question_shared_cap_uses_cap_in_force_at_as_of(store, reqs):
    r = reqs["case_82"]
    c = _cons(r)
    cap = build_capacity(store, r, c)
    assert next(p for p in cap.pools if p.source.kind == "question_shared_cap").amount == 110.0
    old = build_capacity(store, r, c, as_of="2026-10-01")  # 133 effective 09-29 is in force, 110 not yet
    assert next(p for p in old.pools if p.source.kind == "question_shared_cap").amount == 133.0
    early = build_capacity(store, r, c, as_of="2026-09-01")
    assert not any(p.source.kind == "question_shared_cap" for p in early.pools)


# ---- reason parsing ---------------------------------------------------------


def test_template_coverage_no_other(store):
    from collections import Counter

    c = Counter(classify_reason(r.reason) for cid in ("case_01",) for r in _rows(store, cid))
    assert "other" not in c
    import sqlite3

    con = sqlite3.connect(f"file:{DATASET_DIR / 'ad_limits.sqlite'}?mode=ro", uri=True)
    allc = Counter(classify_reason(r) for (r,) in con.execute("select reason from ad_limits"))
    assert sum(allc.values()) == 792 and "other" not in allc
    assert allc["indivisible_block"] == 20 and allc["finance_terms"] == 20 and allc["finance_revision_next_cycle"] == 10
    assert allc["test_slot_clearance"] == 4 and allc["test_slot_options"] == 2 and allc["additional_spend_cap"] == 4


def test_parse_test_clearance(store):
    p = parse_limit_row(store.get_record("ad-limit_10"))  # IKEA / New York: start + 1 delivery day + 2 review days
    assert p["template"] == "test_slot_clearance"
    assert (p["media_per_arm_usd"], p["setup_fee_usd"], p["min_per_arm"], p["available_per_arm"],
            p["per_day_per_arm"], p["review_days"]) == (22.0, 6.0, 15, 34, 18, 2)
    assert p["start_date"] == "2026-01-28" and p["raw"].startswith("Signed placement clearance")
    q = parse_limit_row(store.get_record("ad-limit_22"))
    assert (q["media_per_arm_usd"], q["setup_fee_usd"], q["min_per_arm"], q["available_per_arm"],
            q["per_day_per_arm"], q["review_days"], q["start_date"]) == (23.0, 0.0, 19, 24, 21, 2, "2026-12-10")


def test_parse_slot_options(store):
    p = parse_limit_row(store.get_record("ad-limit_698"))
    assert p["start_date"] == "2026-02-22" and p["review_days"] == 2 and p["mutually_exclusive"]
    assert p["options"]["standard"] == {"total_usd": 28.0, "min_per_arm": 24, "available_per_arm": 30, "per_day_per_arm": 12}
    assert p["options"]["accelerated"] == {"total_usd": 22.0, "min_per_arm": 16, "per_day_per_arm": 16,
                                           "available_per_arm": 17}
    assert parse_limit_row(store.get_record("ad-limit_701"))["options"]["accelerated"]["available_per_arm"] == 13
    prov = parse_limit_row(store.get_record("ad-limit_697"))
    assert prov["superseded"] and prov["options"]["accelerated"] == {"total_usd": 19.0, "available_per_arm": 28}


def test_parse_blocks_and_finance(store):
    b = parse_limit_row(store.get_record("ad-limit_707"))
    assert b["block_price_usd"] == 131.0 and b["indivisible"] is True
    f = parse_limit_row(store.get_record("ad-limit_737"))
    assert f["booking_usd"] == 135.0 and f["contribution_per_order_usd"] == 9.2
    n = parse_limit_row(store.get_record("ad-limit_738"))
    assert n["contribution_per_order_usd"] == 11.45 and n["approved_for_current"] is False
    assert parse_limit_reason("Boston operations cleared up to $55 of additional spend for this placement and variant.")[
        "additional_spend_usd"] == 55.0
    assert parse_limit_reason("x")["raw"] == "x"
    v = parse_limit_row(store.get_record("ad-limit_773"))
    assert v["max_video_seconds"] == 4 and parse_limit_row(store.get_record("ad-limit_703"))["crop_top_pct"] == 76


def test_unapproved_next_cycle_row_is_skipped(store):
    rows = store.ad_limits(["scope_340"])
    eff = resolve_effective_limits(rows, "2026-07-30")  # past both dates
    assert eff[("scope_340", "ad_101")].limit_id == "ad-limit_737"


# ---- all 37 samples ---------------------------------------------------------


def test_sample_allocations_respect_model(store, reqs):
    n = 0
    funded = with_row = 0
    with open(DATASET_DIR / "sample_output.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 37
    for row in rows:
        r = reqs[row["case_id"]]
        cap: CapacityModel = build_capacity(store, r, _cons(r))
        allocs = json.loads(row["allocations_json"])
        per_scope: dict[str, float] = {}
        for a in allocs:
            sid, ad, amt = a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"]
            av = cap.available(sid, ad)
            assert av is None or amt <= av + EPS, (r.case_id, sid, ad, amt, av)
            cap.consume(sid, ad, amt)  # raises when any shared pool would be overdrawn
            per_scope[sid] = per_scope.get(sid, 0) + amt
            funded += 1
            with_row += cap.effective_limit(sid, ad) is not None
            n += 1
        for s in store.scopes(r.case_id):
            if s.max_spend_usd is not None:
                assert per_scope.get(s.scope_id, 0) <= s.max_spend_usd + EPS
    assert n == funded and funded > 50 and with_row == 6  # 6 funded placements carry an ad-limit row
