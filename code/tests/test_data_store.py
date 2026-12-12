import os
import sqlite3
import tempfile
from pathlib import Path

import pytest

from campaign_agent.data import DataStore, load_all_requests, load_requests
from campaign_agent.data.models import ABTestRow, Ad, AdLimit, Delivery, OutcomeReport, Scope, SecondaryReport, VideoSegment
from campaign_agent.paths import DATASET_DIR


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


def test_case_01_scopes(store):
    assert {s.scope_id for s in store.scopes("case_01")} == {"scope_110", "scope_29"}
    assert all(isinstance(s.eligible, bool) for s in store.scopes("case_01"))
    assert all(s.eligible is None for s in store.peer_scopes())


def test_all_cases_resolve(store):
    reqs = load_all_requests()
    assert len(reqs) == 537
    assert sum(r.is_sample for r in reqs.values()) == 37
    for r in reqs.values():
        assert store.scopes(r.case_id), r.case_id
        assert store.brief_path(r.campaign_id).exists()
        assert store.ads(r.campaign_id, include_peer=False), r.campaign_id


def test_budget_normalization():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.csv"
        hdr = ("case_id,campaign_id,question,as_of,decision_deadline,budget_usd,objective,success_event,"
               "outcome_value_usd,incentive_cost_usd,secondary_metric,secondary_operator,secondary_limit_pct\n")
        p.write_text(hdr + "a,campaign_01,q,2026-01-01,,125.0,o,e,,,m,<=,6\nb,campaign_01,q,2026-01-01,2026-01-05,125,o,e,22,1.5,m,<=,6\n")
        a, b = load_requests(p)
    assert a.budget_usd == b.budget_usd == 125.0
    assert a.decision_deadline is None and a.outcome_value_usd is None and a.incentive_cost_usd is None
    assert b.outcome_value_usd == 22.0 and b.incentive_cost_usd == 1.5


def test_read_only(store):
    files = sorted(DATASET_DIR.glob("*.sqlite"))
    before = [os.stat(f).st_mtime_ns for f in files]
    for sql in ("INSERT INTO case_scopes(scope_id,country,audience,platform,channel) VALUES('x','x','x','x','x')",
                "CREATE TABLE t(a)", "DELETE FROM ads.ads", "CREATE TABLE ads.t(a)"):
        with pytest.raises(sqlite3.OperationalError):
            store._conn.execute(sql)
    assert before == [os.stat(f).st_mtime_ns for f in files]


def test_get_record_kinds(store):
    ids = {
        "scope_110": Scope, "ad_12": Ad, "delivery_01": Delivery, "outcome-report_01": OutcomeReport,
        "secondary-report_01": SecondaryReport, "ad-limit_01": AdLimit, "video-segment_01": VideoSegment,
    }
    for i, cls in ids.items():
        rec = store.get_record(i)
        assert isinstance(rec, cls), i
    ab = store.get_record("ab-test_01")
    assert ab and all(isinstance(x, ABTestRow) for x in ab)
    assert store.get_record("case_01").case_id == "case_01"
    assert store.get_record("nope_1") is None and store.get_record("delivery_99999") is None


def test_peers_and_bundle(store):
    peers = store.peer_deliveries()
    assert len(peers) == 45
    assert all(store.ad(d.ad_id).ad_source == "peer" for d in peers)
    assert store.peer_deliveries("campaign_02")
    b = store.case_bundle("case_01")
    assert b.deliveries and b.request.case_id == "case_01"
    assert store.media_path(store.ads("campaign_06")[0]).exists()
