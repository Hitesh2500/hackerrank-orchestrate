"""Read-only access layer over the 8 dataset SQLite DBs, briefs and media.

Join path::

    request.case_id -> case_scopes.case_id -> scope_id
      -> delivery_report.scope_id -> delivery_id
      -> outcome_reports / secondary_reports / video_segment_metrics / ab_tests
    request.campaign_id -> ads.campaign_id ;  ad_limits(scope_id, ad_id)

Peers: scopes with case_id IS NULL (eligible/max_spend NULL) hold *peer*
deliveries (45 rows), and these coincide exactly with ads.ad_source='peer'
(every delivery in a peer scope uses a peer ad and vice versa). Peer ads carry
the campaign_id of the campaign they benchmark.

Id formats (all unique per table unless noted):
  case_NN            requests / case_scopes.case_id (537 = 500 scored + 37 sample)
  scope_NN           case_scopes.scope_id
  campaign_NN        ads.campaign_id (30 campaigns)
  ad_NN              ads.ad_id
  delivery_NN        delivery_report.delivery_id
  outcome-report_NN  outcome_reports.report_id
  secondary-report_NN secondary_reports.report_id
  ad-limit_NN        ad_limits.limit_id
  ab-test_NN         ab_tests.comparison_id (NOT unique per row: one row per arm;
                     arm_NN is only unique within a comparison)
  video-segment_NN   video_segment_metrics.segment_report_id

Briefs: campaign_briefs/<brand-slug>.md each contain "**Campaign ID** `campaign_NN`";
the mapping is built by parsing that line (not by guessing from brand names).

The store is strictly read-only (``mode=ro`` URIs for the main DB and every
ATTACHed DB, plus ``PRAGMA query_only``). Data is static, so results are cached.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Iterable

from campaign_agent.paths import DATASET_DIR

from .models import (
    ABTestRow,
    Ad,
    AdLimit,
    Delivery,
    OutcomeReport,
    Request,
    Scope,
    SecondaryReport,
    VideoSegment,
)
from .requests import load_all_requests

_DBS = (
    "case_scopes", "ad_limits", "ads", "delivery_report", "outcome_reports",
    "secondary_reports", "ab_tests", "video_segment_metrics",
)
_CAMPAIGN_RE = re.compile(r"\*\*Campaign ID\*\*\s*`(campaign_\d+)`")


@dataclass(frozen=True, slots=True)
class CaseBundle:
    """Raw (un-cutoff) rows linked to one case."""

    request: Request | None
    scopes: list[Scope]
    deliveries: list[Delivery]
    ads: list[Ad]  # campaign ads (incl. peer ads of the campaign)
    ad_limits: list[AdLimit]
    outcome_reports: list[OutcomeReport]
    secondary_reports: list[SecondaryReport]
    ab_tests: list[ABTestRow]
    video_segments: list[VideoSegment]


def _qs(n: int) -> str:
    return ",".join("?" * n)


class DataStore:
    def __init__(self, dataset_dir: Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)
        self._conn = self._connect()
        self._cache: dict[Any, Any] = {}

    # -- lifecycle ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        def uri(name: str) -> str:
            return f"file:{self.dataset_dir / (name + '.sqlite')}?mode=ro"

        conn = sqlite3.connect(uri(_DBS[0]), uri=True, check_same_thread=False)
        for name in _DBS[1:]:
            conn.execute(f"ATTACH DATABASE ? AS {name}", (uri(name),))
        conn.execute("PRAGMA query_only = ON")
        return conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "DataStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- helpers -----------------------------------------------------------
    def _q(self, cls: type, sql: str, params: Iterable[Any] = ()) -> list:
        key = (cls, sql, tuple(params))
        hit = self._cache.get(key)
        if hit is None:
            rows = self._conn.execute(sql, key[2]).fetchall()
            hit = tuple(cls(*r) for r in rows)
            self._cache[key] = hit
        return list(hit)

    def _in(self, cls: type, sql: str, ids: Iterable[str], order: str) -> list:
        ids = sorted(set(ids))
        if not ids:
            return []
        out: list = []
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            out += self._q(cls, sql.format(qs=_qs(len(chunk))), chunk)
        return sorted(out, key=order if callable(order) else None)

    # -- scopes ------------------------------------------------------------
    _SCOPE = (
        "SELECT scope_id,case_id,country,region,audience,platform,channel,device,os,"
        "language,age_band,eligible,max_spend_usd FROM main.case_scopes"
    )

    def _mk_scope(self, rows: list[Scope]) -> list[Scope]:
        return [
            Scope(*(getattr(s, f) if f != "eligible" else (None if s.eligible is None else bool(s.eligible))
                    for f in Scope.__slots__))
            for s in rows
        ]

    def scopes(self, case_id: str) -> list[Scope]:
        return self._mk_scope(self._q(Scope, self._SCOPE + " WHERE case_id=? ORDER BY scope_id", (case_id,)))

    def scope(self, scope_id: str) -> Scope | None:
        r = self._mk_scope(self._q(Scope, self._SCOPE + " WHERE scope_id=?", (scope_id,)))
        return r[0] if r else None

    def peer_scopes(self) -> list[Scope]:
        return self._mk_scope(self._q(Scope, self._SCOPE + " WHERE case_id IS NULL ORDER BY scope_id"))

    # -- ads ---------------------------------------------------------------
    _AD = "SELECT ad_id,campaign_id,ad_copy,cta,media_path,ad_source,brand FROM ads.ads"

    def ads(self, campaign_id: str, include_peer: bool = True) -> list[Ad]:
        sql = self._AD + " WHERE campaign_id=?" + ("" if include_peer else " AND ad_source='campaign'") + " ORDER BY ad_id"
        return self._q(Ad, sql, (campaign_id,))

    def ad(self, ad_id: str) -> Ad | None:
        r = self._q(Ad, self._AD + " WHERE ad_id=?", (ad_id,))
        return r[0] if r else None

    # -- deliveries --------------------------------------------------------
    _DEL = (
        "SELECT d.delivery_id,d.scope_id,d.delivery_date,d.impressions,d.clicks,d.interactions,"
        "d.video_starts,d.spend_usd,d.ad_id FROM delivery_report.delivery_report d"
    )

    def deliveries(self, case_id: str) -> list[Delivery]:
        return self._q(
            Delivery,
            self._DEL + " JOIN main.case_scopes s ON s.scope_id=d.scope_id WHERE s.case_id=?"
            " ORDER BY d.delivery_date,d.delivery_id",
            (case_id,),
        )

    def deliveries_for_scope(self, scope_id: str) -> list[Delivery]:
        return self._q(Delivery, self._DEL + " WHERE d.scope_id=? ORDER BY d.delivery_date,d.delivery_id", (scope_id,))

    def delivery(self, delivery_id: str) -> Delivery | None:
        r = self._q(Delivery, self._DEL + " WHERE d.delivery_id=?", (delivery_id,))
        return r[0] if r else None

    def peer_deliveries(self, campaign_id: str | None = None) -> list[Delivery]:
        """Deliveries in peer scopes (case_id IS NULL), optionally restricted to
        peer ads of ``campaign_id``. In the data, peer scopes <=> peer ads."""
        sql = (
            self._DEL + " JOIN main.case_scopes s ON s.scope_id=d.scope_id"
            " JOIN ads.ads a ON a.ad_id=d.ad_id WHERE s.case_id IS NULL"
        )
        params: tuple = ()
        if campaign_id is not None:
            sql += " AND a.campaign_id=?"
            params = (campaign_id,)
        return self._q(Delivery, sql + " ORDER BY d.delivery_date,d.delivery_id", params)

    # -- linked reports ----------------------------------------------------
    def outcome_reports(self, delivery_ids: Iterable[str]) -> list[OutcomeReport]:
        return self._in(
            OutcomeReport,
            "SELECT report_id,delivery_id,event,stage,count,reported_on,settles_on,measurement_definition "
            "FROM outcome_reports.outcome_reports WHERE delivery_id IN ({qs})",
            delivery_ids, lambda r: (r.delivery_id, r.reported_on, r.report_id),
        )

    def secondary_reports(self, delivery_ids: Iterable[str]) -> list[SecondaryReport]:
        return self._in(
            SecondaryReport,
            "SELECT report_id,delivery_id,metric,numerator,denominator,window_days,reported_on,settles_on "
            "FROM secondary_reports.secondary_reports WHERE delivery_id IN ({qs})",
            delivery_ids, lambda r: (r.delivery_id, r.reported_on, r.report_id),
        )

    def ad_limits(self, scope_ids: Iterable[str]) -> list[AdLimit]:
        return self._in(
            AdLimit,
            "SELECT limit_id,scope_id,ad_id,max_spend_usd,remaining_capacity,effective_on,reported_on,reason "
            "FROM ad_limits.ad_limits WHERE scope_id IN ({qs})",
            scope_ids, lambda r: (r.scope_id, r.ad_id, r.effective_on, r.limit_id),
        )

    _AB = (
        "SELECT comparison_id,arm_id,delivery_id,assignment_method,changed_element,held_fixed,reported_on "
        "FROM ab_tests.ab_tests"
    )

    def ab_tests_for_deliveries(self, delivery_ids: Iterable[str]) -> list[ABTestRow]:
        return self._in(
            ABTestRow, self._AB + " WHERE delivery_id IN ({qs})", delivery_ids,
            lambda r: (r.comparison_id, r.arm_id, r.delivery_id),
        )

    def ab_test(self, comparison_id: str) -> list[ABTestRow]:
        return self._q(ABTestRow, self._AB + " WHERE comparison_id=? ORDER BY arm_id,delivery_id", (comparison_id,))

    def video_segments(self, delivery_ids: Iterable[str]) -> list[VideoSegment]:
        return self._in(
            VideoSegment,
            "SELECT segment_report_id,delivery_id,segment_start_ms,segment_end_ms,playbacks_at_start,"
            "playbacks_at_end,cta_clicks,reported_on FROM video_segment_metrics.video_segment_metrics "
            "WHERE delivery_id IN ({qs})",
            delivery_ids, lambda r: (r.delivery_id, r.segment_start_ms, r.segment_report_id),
        )

    # -- briefs & media ----------------------------------------------------
    def _brief_map(self) -> dict[str, Path]:
        m = self._cache.get("briefs")
        if m is None:
            m = {}
            for p in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
                hit = _CAMPAIGN_RE.search(p.read_text(encoding="utf-8"))
                if hit:
                    m[hit.group(1)] = p
            self._cache["briefs"] = m
        return m

    def brief_path(self, campaign_id: str) -> Path:
        try:
            return self._brief_map()[campaign_id]
        except KeyError:
            raise KeyError(f"no brief for {campaign_id}") from None

    def brief(self, campaign_id: str) -> str:
        return self.brief_path(campaign_id).read_text(encoding="utf-8")

    def media_path(self, ad: Ad) -> Path | None:
        return (self.dataset_dir / ad.media_path) if ad.media_path else None

    # -- citation lookup ---------------------------------------------------
    _PREFIXES: dict[str, tuple[type, str]] = {
        "scope_": (Scope, "scope"),
        "ad_": (Ad, "ad"),
        "delivery_": (Delivery, "delivery"),
    }

    def get_record(self, source_id: str) -> Any | None:
        """Look up a record by citation id. ``ab-test_NN`` returns list[ABTestRow];
        ``case_NN`` returns the Request; others return their dataclass; unknown -> None."""
        sid = source_id.strip()
        if sid.startswith("scope_"):
            return self.scope(sid)
        if sid.startswith("ad-limit_"):
            r = self._q(AdLimit, "SELECT limit_id,scope_id,ad_id,max_spend_usd,remaining_capacity,effective_on,"
                        "reported_on,reason FROM ad_limits.ad_limits WHERE limit_id=?", (sid,))
            return r[0] if r else None
        if sid.startswith("ad_"):
            return self.ad(sid)
        if sid.startswith("delivery_"):
            return self.delivery(sid)
        if sid.startswith("outcome-report_"):
            r = self._q(OutcomeReport, "SELECT report_id,delivery_id,event,stage,count,reported_on,settles_on,"
                        "measurement_definition FROM outcome_reports.outcome_reports WHERE report_id=?", (sid,))
            return r[0] if r else None
        if sid.startswith("secondary-report_"):
            r = self._q(SecondaryReport, "SELECT report_id,delivery_id,metric,numerator,denominator,window_days,"
                        "reported_on,settles_on FROM secondary_reports.secondary_reports WHERE report_id=?", (sid,))
            return r[0] if r else None
        if sid.startswith("ab-test_"):
            return self.ab_test(sid) or None
        if sid.startswith("video-segment_"):
            r = self._q(VideoSegment, "SELECT segment_report_id,delivery_id,segment_start_ms,segment_end_ms,"
                        "playbacks_at_start,playbacks_at_end,cta_clicks,reported_on "
                        "FROM video_segment_metrics.video_segment_metrics WHERE segment_report_id=?", (sid,))
            return r[0] if r else None
        if sid.startswith("case_"):
            return self._requests().get(sid)
        return None

    # -- convenience -------------------------------------------------------
    def _requests(self) -> dict[str, Request]:
        """Both request CSVs, parsed once per store (data is static)."""
        m = self._cache.get("requests")
        if m is None:
            m = self._cache["requests"] = load_all_requests()
        return m

    def case_bundle(self, case_id: str) -> CaseBundle:
        """Raw rows linked to a case; memoised per store (treat the lists as read-only)."""
        key = ("case_bundle", case_id)
        hit = self._cache.get(key)
        if hit is None:
            hit = self._cache[key] = self._build_bundle(case_id)
        return hit

    def _build_bundle(self, case_id: str) -> CaseBundle:
        req = self._requests().get(case_id)
        scopes = self.scopes(case_id)
        dels = self.deliveries(case_id)
        dids = [d.delivery_id for d in dels]
        return CaseBundle(
            request=req,
            scopes=scopes,
            deliveries=dels,
            ads=self.ads(req.campaign_id) if req else [],
            ad_limits=self.ad_limits(s.scope_id for s in scopes),
            outcome_reports=self.outcome_reports(dids),
            secondary_reports=self.secondary_reports(dids),
            ab_tests=self.ab_tests_for_deliveries(dids),
            video_segments=self.video_segments(dids),
        )
