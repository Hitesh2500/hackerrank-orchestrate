"""Read-only access to the kickoff dataset.

Every query that returns time-stamped evidence takes the request's ``as_of`` and hides
records published after it (``reported_on > as_of``).
"""
from __future__ import annotations

import csv
import functools
import os
import sqlite3
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(os.environ.get("CAMPAIGN_DATASET_DIR", ROOT / "dataset"))

SCORED_REQUESTS = DATASET / "marketing_requests.csv"
SAMPLE_REQUESTS = DATASET / "sample_marketing_requests.csv"
SAMPLE_OUTPUT = DATASET / "sample_output.csv"
BRIEFS = DATASET / "campaign_briefs"
MEDIA_ROOT = DATASET

DBS = ("ads", "ad_limits", "ab_tests", "case_scopes", "delivery_report",
       "outcome_reports", "secondary_reports", "video_segment_metrics")


_local = threading.local()


def _db() -> sqlite3.Connection:
    """One in-memory connection per thread with every dataset file attached read-only.

    sqlite3 connections cache prepared statements, so sharing one across threads can mix result rows.
    """
    con = getattr(_local, "con", None)
    if con is None:
        con = sqlite3.connect(":memory:", uri=True)
        con.row_factory = sqlite3.Row
        for name in DBS:
            uri = (DATASET / f"{name}.sqlite").resolve().as_uri() + "?mode=ro"
            con.execute("ATTACH DATABASE ? AS " + name, (uri,))
        _local.con = con
    return con


def rows(sql: str, args=()) -> list[dict]:
    return [dict(r) for r in _db().execute(sql, args)]


# --------------------------------------------------------------------------- requests

def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@functools.lru_cache(maxsize=None)
def requests_by_id() -> dict[str, dict]:
    out = {}
    for path in (SCORED_REQUESTS, SAMPLE_REQUESTS):
        for r in _read_csv(path):
            out[r["case_id"]] = r
    return out


def scored_case_ids() -> list[str]:
    return [r["case_id"] for r in _read_csv(SCORED_REQUESTS)]


def sample_case_ids() -> list[str]:
    return [r["case_id"] for r in _read_csv(SAMPLE_REQUESTS)]


def sample_outputs() -> dict[str, dict]:
    return {r["case_id"]: r for r in _read_csv(SAMPLE_OUTPUT)}


def get_request(case_id: str) -> dict:
    return dict(requests_by_id()[case_id])


def fnum(x):
    """CSV number or None."""
    if x is None or x == "":
        return None
    return float(x)


# --------------------------------------------------------------------------- briefs

@functools.lru_cache(maxsize=None)
def briefs_by_campaign() -> dict[str, str]:
    out = {}
    for p in sorted(BRIEFS.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "Campaign ID" in line and "`" in line:
                cid = line.split("`")[1]
                out[cid] = text
                break
    return out


def get_brief(campaign_id: str) -> str:
    return briefs_by_campaign().get(campaign_id, "")


# --------------------------------------------------------------------------- scopes / deliveries

def case_scopes(case_id: str) -> list[dict]:
    return rows("select * from case_scopes.case_scopes where case_id=? order by scope_id", (case_id,))


def scope(scope_id: str) -> dict | None:
    r = rows("select * from case_scopes.case_scopes where scope_id=?", (scope_id,))
    return r[0] if r else None


def deliveries_for_scopes(scope_ids: list[str]) -> list[dict]:
    if not scope_ids:
        return []
    ph = ",".join("?" * len(scope_ids))
    return rows(f"select * from delivery_report.delivery_report where scope_id in ({ph}) "
                "order by scope_id, ad_id, delivery_id", tuple(scope_ids))


def delivery(delivery_id: str) -> dict | None:
    r = rows("select * from delivery_report.delivery_report where delivery_id=?", (delivery_id,))
    return r[0] if r else None


def ad(ad_id: str) -> dict | None:
    r = rows("select * from ads.ads where ad_id=?", (ad_id,))
    return r[0] if r else None


def ads_for_campaign(campaign_id: str) -> list[dict]:
    return rows("select * from ads.ads where campaign_id=? order by ad_source, ad_id", (campaign_id,))


def media_paths(ad_row: dict) -> list[str]:
    """Carousel ads store one path per line; text-only ads store ''."""
    return [p.strip() for p in (ad_row.get("media_path") or "").splitlines() if p.strip()]


# --------------------------------------------------------------------------- time-filtered evidence

def outcome_reports(delivery_id: str, as_of: str) -> list[dict]:
    return rows("select * from outcome_reports.outcome_reports where delivery_id=? and reported_on<=? "
                "order by event, reported_on, report_id", (delivery_id, as_of))


def secondary_reports(delivery_id: str, as_of: str) -> list[dict]:
    return rows("select * from secondary_reports.secondary_reports where delivery_id=? and reported_on<=? "
                "order by metric, reported_on, report_id", (delivery_id, as_of))


def ad_limits_for_scopes(scope_ids: list[str], as_of: str) -> list[dict]:
    """Limits already published at as_of (some may only take effect later)."""
    if not scope_ids:
        return []
    ph = ",".join("?" * len(scope_ids))
    return rows(f"select * from ad_limits.ad_limits where scope_id in ({ph}) and reported_on<=? "
                "order by scope_id, ad_id, reported_on, effective_on, limit_id", (*scope_ids, as_of))


def ab_rows_for_deliveries(delivery_ids: list[str], as_of: str) -> list[dict]:
    if not delivery_ids:
        return []
    ph = ",".join("?" * len(delivery_ids))
    ids = rows(f"select distinct comparison_id from ab_tests.ab_tests where delivery_id in ({ph}) "
               "and reported_on<=?", (*delivery_ids, as_of))
    out = []
    for r in ids:
        out += ab_test(r["comparison_id"], as_of)
    return out


def ab_test(comparison_id: str, as_of: str) -> list[dict]:
    return rows("select * from ab_tests.ab_tests where comparison_id=? and reported_on<=? "
                "order by arm_id, delivery_id", (comparison_id, as_of))


def video_segments(delivery_id: str, as_of: str) -> list[dict]:
    return rows("select * from video_segment_metrics.video_segment_metrics where delivery_id=? "
                "and reported_on<=? order by segment_start_ms", (delivery_id, as_of))


def record_lookup(source_id: str) -> tuple[str, dict] | None:
    """Find any cited record by ID. Returns (kind, row)."""
    sid = source_id.strip()
    table = [
        ("outcome-report_", "outcome", "select * from outcome_reports.outcome_reports where report_id=?"),
        ("secondary-report_", "secondary", "select * from secondary_reports.secondary_reports where report_id=?"),
        ("ad-limit_", "ad_limit", "select * from ad_limits.ad_limits where limit_id=?"),
        ("ab-test_", "ab_test", "select * from ab_tests.ab_tests where comparison_id=? limit 1"),
        ("video-segment_", "video_segment",
         "select * from video_segment_metrics.video_segment_metrics where segment_report_id=?"),
        ("delivery_", "delivery", "select * from delivery_report.delivery_report where delivery_id=?"),
        ("scope_", "scope", "select * from case_scopes.case_scopes where scope_id=?"),
        ("ad_", "ad", "select * from ads.ads where ad_id=?"),
    ]
    for prefix, kind, sql in table:
        if sid.startswith(prefix):
            r = rows(sql, (sid,))
            return (kind, r[0]) if r else None
    if sid.startswith("case_") and sid in requests_by_id():
        return ("case", requests_by_id()[sid])
    if sid.startswith("campaign_") and sid in briefs_by_campaign():
        return ("campaign", {"campaign_id": sid})
    return None
