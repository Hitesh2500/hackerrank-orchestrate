"""Evidence refs builder + validator (issue #10)."""

import csv
import json

import pytest

from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine.evidence import (
    EvidenceCollector,
    fmt_date,
    fmt_usd,
    refs_for_case,
    refs_for_delivery,
    refs_for_request,
    validate_refs,
)
from campaign_agent.engine.limits import build_capacity
from campaign_agent.engine.metrics import compute_case_metrics
from campaign_agent.paths import DATASET_DIR


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


@pytest.fixture(scope="module")
def sample_rows():
    with (DATASET_DIR / "sample_output.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_formatting():
    assert fmt_date("2026-12-18") == "Dec 18"
    assert fmt_date("2026-06-08") == "Jun 8"
    assert fmt_usd(77.0) == "$77" and fmt_usd(52.5) == "$52.50"


def test_collector_dedupes_keeps_order():
    c = EvidenceCollector()
    assert c.add("case_01", "first")
    assert c.add("scope_29", "x", peer=True)
    assert not c.add("case_01", "second")
    assert not c.add("scope_30", "  ")
    assert c.to_json() == [{"source_id": "case_01", "detail": "first"}, {"source_id": "scope_29", "detail": "x"}]
    assert c.peer_ids == {"scope_29"}


def test_request_ref_style(reqs):
    (r,) = refs_for_request(reqs["case_02"])
    assert r.detail == "Lower cost per confirmed eligible kit request. The budget is $171 and the evidence cutoff is Jan 17."


def test_delivery_ref_style(store, reqs):
    d = store.delivery("delivery_06")
    sc = store.scope(d.scope_id)
    (r,) = refs_for_delivery(d, sc)
    assert r.detail.startswith(f"{d.ad_id} ran in {sc.region} on ") and r.detail.endswith(".")


def test_case_refs_cover_metrics(store, reqs, sample_rows):
    """Base-layer refs include the case id and every metric row's outcome + secondary report;
    they validate cleanly and match the samples with high precision."""
    tp = fp = fn = 0
    for row in sample_rows:
        q = reqs[row["case_id"]]
        pairs = compute_case_metrics(store, q)
        c = EvidenceCollector()
        c.extend(refs_for_case(store, q, pairs, build_capacity(store, q)))
        ids = set(c.source_ids)
        assert c.source_ids[0] == q.case_id
        for p in pairs:
            assert set(p.outcome_report_ids) <= ids and set(p.secondary_report_ids) <= ids
        assert validate_refs(c.refs, store, q) == [], q.case_id
        sample = {e["source_id"] for e in json.loads(row["evidence_refs_json"])}
        tp, fp, fn = tp + len(ids & sample), fp + len(ids - sample), fn + len(sample - ids)
    assert tp / (tp + fp) > 0.98
    assert tp / (tp + fn) > 0.8


def test_validator_accepts_all_sample_refs(store, reqs, sample_rows):
    assert len(sample_rows) == 37
    for row in sample_rows:
        q = reqs[row["case_id"]]
        assert validate_refs(json.loads(row["evidence_refs_json"]), store, q) == [], q.case_id


def test_validator_rejects_bad_refs(store, reqs):
    q = reqs["case_01"]
    ok = {"source_id": "case_01", "detail": "ok"}
    # post-cutoff secondary report
    sr = store.get_record("secondary-report_05")
    assert sr.reported_on > q.as_of and sr.delivery_id == "delivery_04"
    probs = validate_refs([ok, {"source_id": "secondary-report_05", "detail": "leak"}], store, q)
    assert any("after as_of" in p for p in probs)
    # foreign-case scope / case
    foreign = next(s for s in store.scopes("case_02"))
    probs = validate_refs([{"source_id": foreign.scope_id, "detail": "x"}], store, q)
    assert any("not case_01" in p or "belongs to" in p for p in probs)
    assert validate_refs([{"source_id": "case_02", "detail": "x"}], store, q)
    # nonexistent / malformed / empty / duplicate
    assert any("does not exist" in p for p in validate_refs([{"source_id": "outcome-report_999999", "detail": "x"}], store, q))
    assert any("format" in p for p in validate_refs([{"source_id": "bogus", "detail": "x"}], store, q))
    assert any("empty detail" in p for p in validate_refs([{"source_id": "case_01", "detail": " "}], store, q))
    assert any("duplicate" in p for p in validate_refs([ok, ok], store, q))
    # report of a foreign case's delivery
    foreign_rep = store.outcome_reports([store.deliveries("case_02")[0].delivery_id])[0]
    assert validate_refs([{"source_id": foreign_rep.report_id, "detail": "x"}], store, q)
