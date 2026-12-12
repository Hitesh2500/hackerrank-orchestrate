"""Agent tool layer with server-side ``as_of`` enforcement (issue #24).

The model never sees or supplies ``as_of`` or ``case_id``: :class:`ToolContext` binds the request's
case and cutoff, every handler reads them from there, and the JSON Schemas forbid extra arguments
(an ``as_of`` argument is rejected with a pointed message).  Each tool is a thin wrapper over the
read-only data layer / deterministic engine and returns a JSON-serializable dict::

    {"ok": true,  "tool": name, "as_of": "...", "data": {...}, "source_ids": ["delivery_1", ...]}
    {"ok": false, "tool": name, "as_of": "...", "error": {"code": ..., "message": ...}, "source_ids": []}

``source_ids`` lists the records the answer is *based on* (citable ids).  Error codes:
``unknown_tool``, ``invalid_args``, ``out_of_scope`` (a record of another case / not in this
campaign), ``not_found``, ``not_available_at_as_of`` (exists but is dated/reported after the cutoff),
``internal_error``.  Tool calls never raise.

as_of enforcement (all server side)
-----------------------------------
* deliveries dated after ``as_of`` are dropped; outcome / secondary rows go through
  ``engine.snapshots`` (latest visible row, restatements dated after ``as_of`` ignored);
* ``ad_limits``: rows reported after ``as_of`` are hidden, rows reported but not yet effective are
  shown anonymously as ``scheduled`` (no id, never usable), superseded / not-approved rows are
  labelled; only the effective row is usable and cited;
* A/B comparisons are listed/analysed only when every row was reported on or before ``as_of``;
* video segments reported after ``as_of`` are dropped;
* records of other cases are refused; peer deliveries of the *same campaign* are readable through
  ``get_peer_delivery`` / ``get_video_segments`` (flagged ``peer: true``) when dated on or before
  ``as_of``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Callable, Iterable, Mapping

from campaign_agent.data import DataStore
from campaign_agent.data.models import Ad, Delivery, Request
from campaign_agent.engine.ab_analysis import ComparisonResult, analyze_case_comparisons, comparison_visible
from campaign_agent.engine.limits import parse_limit_row, resolve_effective_limits, row_cap_usd
from campaign_agent.engine.metrics import PairMetrics, compute_pair
from campaign_agent.engine.snapshots import (
    CaseSnapshots,
    OutcomeSnapshot,
    SecondarySnapshot,
    select_case_snapshots,
)

VIDEO_EXT = (".mp4", ".mov", ".webm", ".m4v")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif")
HIDDEN_FLAGS = frozenset({"later_reports_excluded"})  # would hint at post-cutoff records
MAX_TIMESTAMPS = 12

# error codes
UNKNOWN_TOOL, INVALID_ARGS, OUT_OF_SCOPE = "unknown_tool", "invalid_args", "out_of_scope"
NOT_FOUND, NOT_AVAILABLE, INTERNAL = "not_found", "not_available_at_as_of", "internal_error"


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(slots=True)
class ToolOutput:
    data: dict[str, Any]
    source_ids: list[str] = field(default_factory=list)
    summary: str = ""


# --------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------
class ToolContext:
    """One case bound server-side: ``store`` + ``request`` (case id and ``as_of`` come from here)."""

    def __init__(self, store: DataStore, request: Request):
        self.store = store
        self.request = request
        self._memo: dict[str, Any] = {}

    case_id = property(lambda self: self.request.case_id)
    as_of = property(lambda self: self.request.as_of)

    def _m(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    @property
    def bundle(self):
        return self._m("bundle", lambda: self.store.case_bundle(self.case_id))

    @property
    def scopes(self) -> dict[str, Any]:
        return self._m("scopes", lambda: {s.scope_id: s for s in self.bundle.scopes})

    @property
    def visible_deliveries(self) -> list[Delivery]:
        return self._m("vis", lambda: [d for d in self.bundle.deliveries if d.delivery_date <= self.as_of])

    @property
    def snaps(self) -> CaseSnapshots:
        b = self.bundle
        return self._m("snaps", lambda: select_case_snapshots(self.request, b.deliveries, b.outcome_reports,
                                                              b.secondary_reports))

    @property
    def campaign_ads(self) -> dict[str, Ad]:
        return self._m("ads", lambda: {a.ad_id: a for a in self.store.ads(self.request.campaign_id)})

    @property
    def peer_deliveries(self) -> dict[str, Delivery]:
        """All same-campaign peer deliveries (including ones dated after ``as_of``; filtered at use)."""
        return self._m("peers", lambda: {d.delivery_id: d for d in self.store.peer_deliveries(self.request.campaign_id)})

    @property
    def comparisons(self) -> dict[str, ComparisonResult]:
        return self._m("cmp", lambda: {c.comparison_id: c for c in analyze_case_comparisons(self.store, self.request)})

    @property
    def case_comparison_ids(self) -> list[str]:
        b = self.bundle
        return self._m("cids", lambda: sorted({r.comparison_id for r in b.ab_tests}))

    # ---- guards ---------------------------------------------------------------
    def require_scope(self, scope_id: str) -> Any:
        sc = self.scopes.get(scope_id)
        if sc is None:
            if self.store.scope(scope_id) is not None:
                raise ToolError(OUT_OF_SCOPE, f"{scope_id} does not belong to {self.case_id}")
            raise ToolError(NOT_FOUND, f"unknown scope {scope_id}")
        return sc

    def require_ad(self, ad_id: str) -> Ad:
        ad = self.campaign_ads.get(ad_id)
        if ad is None:
            if self.store.ad(ad_id) is not None:
                raise ToolError(OUT_OF_SCOPE, f"{ad_id} is not an ad of {self.request.campaign_id}")
            raise ToolError(NOT_FOUND, f"unknown ad {ad_id}")
        return ad

    def locate_delivery(self, delivery_id: str) -> tuple[Delivery, bool]:
        """(delivery, is_peer) for a delivery of this case or a same-campaign peer; enforces ``as_of``."""
        d = self.store.delivery(delivery_id)
        if d is None:
            raise ToolError(NOT_FOUND, f"unknown delivery {delivery_id}")
        if d.scope_id in self.scopes:
            peer = False
        elif delivery_id in self.peer_deliveries:
            peer = True
        else:
            raise ToolError(OUT_OF_SCOPE, f"{delivery_id} belongs to another case/campaign")
        if d.delivery_date > self.as_of:
            raise ToolError(NOT_AVAILABLE, f"{delivery_id} is not available at the case cutoff")
        return d, peer

    def peer_snapshots(self, d: Delivery) -> CaseSnapshots:
        return select_case_snapshots(self.request, [d], self.store.outcome_reports([d.delivery_id]),
                                     self.store.secondary_reports([d.delivery_id]))


# --------------------------------------------------------------------------
# fact builders
# --------------------------------------------------------------------------
def media_type(media_path: str | None) -> str:
    p = (media_path or "").lower()
    if not p:
        return "text_only"
    if p.endswith(VIDEO_EXT):
        return "video"
    if p.endswith(IMAGE_EXT):
        return "image"
    return "other"


def _flags(flags: Iterable[str]) -> list[str]:
    return [f for f in flags if f not in HIDDEN_FLAGS]


def _outcome_json(o: OutcomeSnapshot) -> dict[str, Any]:
    return {
        "event": o.event, "status": o.status, "count": o.value, "report_id": o.report_id,
        "reported_on": o.reported_on, "settles_on": o.settles_on,
        "definition": o.definition_kind.value if o.definition_kind else None, "flags": _flags(o.flags),
        "superseded_report_ids": list(o.superseded_report_ids), "ignored_report_ids": list(o.ignored_report_ids),
    }


def _secondary_json(s: SecondarySnapshot) -> dict[str, Any]:
    return {
        "metric": s.metric, "status": s.status, "numerator": s.numerator, "denominator": s.denominator,
        "window_days": s.window_days, "report_id": s.report_id, "reported_on": s.reported_on,
        "settles_on": s.settles_on, "flags": _flags(s.flags), "superseded_report_ids": list(s.superseded_report_ids),
    }


def delivery_facts(d: Delivery, snaps: CaseSnapshots) -> tuple[dict[str, Any], list[str]]:
    """Delivery row + visible outcome / secondary / funnel facts, and the ids they rest on."""
    o, s = snaps.outcomes[d.delivery_id], snaps.secondaries[d.delivery_id]
    funnel = {ev: snaps.funnel[(did, ev)] for (did, ev) in sorted(snaps.funnel) if did == d.delivery_id}
    facts = {
        "delivery_id": d.delivery_id, "scope_id": d.scope_id, "ad_id": d.ad_id, "delivery_date": d.delivery_date,
        "impressions": d.impressions, "clicks": d.clicks,
        "ctr": round(d.clicks / d.impressions, 4) if d.impressions else None,
        "spend_usd": round(d.spend_usd, 2), "interactions": d.interactions, "video_starts": d.video_starts,
        "outcome": _outcome_json(o), "secondary": _secondary_json(s),
        "funnel": {ev: {k: v for k, v in _outcome_json(f).items() if k in ("status", "count", "report_id", "reported_on", "flags")}
                   for ev, f in funnel.items()},
    }
    ids = [d.delivery_id, *o.used_report_ids, *s.used_report_ids, *(f.report_id for f in funnel.values() if f.report_id)]
    return facts, ids


def _pair_json(pm: PairMetrics) -> dict[str, Any]:
    m = pm.to_json(include_counts=True)
    m["flags"] = _flags(pm.flags)
    return m


# --------------------------------------------------------------------------
# handlers
# --------------------------------------------------------------------------
def _get_request(ctx: ToolContext, args: dict) -> ToolOutput:
    r = ctx.request
    data = {k: getattr(r, k) for k in r.__slots__ if k != "is_sample"}
    return ToolOutput(data, [r.case_id], f"{r.case_id} {r.objective} budget ${r.budget_usd:g} as_of {r.as_of}")


def _get_brief(ctx: ToolContext, args: dict) -> ToolOutput:
    cid = ctx.request.campaign_id
    try:
        text = ctx.store.brief(cid)
    except KeyError:
        raise ToolError(NOT_FOUND, f"no brief for {cid}") from None
    return ToolOutput({"campaign_id": cid, "brief_markdown": text}, [cid], f"brief for {cid}, {len(text)} chars")


def _list_scopes(ctx: ToolContext, args: dict) -> ToolOutput:
    ads_by_scope: dict[str, list[str]] = {}
    for d in ctx.visible_deliveries:
        ads_by_scope.setdefault(d.scope_id, [])
        if d.ad_id not in ads_by_scope[d.scope_id]:
            ads_by_scope[d.scope_id].append(d.ad_id)
    scopes = []
    for sid, s in sorted(ctx.scopes.items()):
        scopes.append({
            "scope_id": sid, "country": s.country, "region": s.region, "audience": s.audience,
            "platform": s.platform, "channel": s.channel, "device": s.device, "os": s.os,
            "language": s.language, "age_band": s.age_band, "eligible": s.eligible,
            "max_spend_usd": s.max_spend_usd, "ad_ids": ads_by_scope.get(sid, []),
        })
    ads = [{"ad_id": a.ad_id, "ad_source": a.ad_source, "media_type": media_type(a.media_path)}
           for a in sorted(ctx.campaign_ads.values(), key=lambda a: a.ad_id)]
    peers = [{"delivery_id": d.delivery_id, "ad_id": d.ad_id, "delivery_date": d.delivery_date}
             for d in sorted(ctx.peer_deliveries.values(), key=lambda d: d.delivery_id) if d.delivery_date <= ctx.as_of]
    data = {"scopes": scopes, "campaign_ads": ads, "peer_deliveries": peers,
            "note": "scopes with eligible=false or a null cap cannot be funded as listed; peer deliveries are "
                    "benchmarks of the same campaign (use get_peer_delivery)."}
    n_el = sum(1 for s in scopes if s["eligible"])
    return ToolOutput(data, [s["scope_id"] for s in scopes],
                      f"{len(scopes)} scopes ({n_el} eligible), {len(ads)} campaign ads, {len(peers)} peer deliveries")


def _query_performance(ctx: ToolContext, args: dict) -> ToolOutput:
    sid, aid = args.get("scope_id"), args.get("ad_id")
    if sid is not None:
        ctx.require_scope(sid)
    if aid is not None:
        ctx.require_ad(aid)
    groups: dict[tuple[str, str], list[Delivery]] = {}
    for sc in sorted(ctx.scopes):
        for d in ctx.visible_deliveries:
            if d.scope_id == sc and (sid is None or sc == sid) and (aid is None or d.ad_id == aid):
                groups.setdefault((sc, d.ad_id), []).append(d)
    pairs, ids = [], []
    for (sc, ad), dels in groups.items():
        pm = compute_pair(ctx.request, ad, sc, dels, ctx.snaps, include_counts=True)
        facts = []
        for d in dels:
            f, fids = delivery_facts(d, ctx.snaps)
            facts.append(f)
            ids += fids
        ids += [sc, ad]
        pairs.append({"scope_id": sc, "ad_id": ad, "eligible": bool(ctx.scopes[sc].eligible),
                      "metrics": _pair_json(pm), "deliveries": facts})
    r = ctx.request
    data = {
        "objective": r.objective, "success_event": r.success_event,
        "secondary": {"metric": r.secondary_metric, "operator": r.secondary_operator, "limit_pct": r.secondary_limit_pct},
        "pairs": pairs,
    }
    if not pairs:
        data["note"] = "no visible deliveries match the filters"
    return ToolOutput(data, ids, f"{len(pairs)} (scope, ad) pairs, {sum(len(p['deliveries']) for p in pairs)} deliveries")


def _limit_json(r, parsed: bool = True) -> dict[str, Any]:
    out = {"limit_id": r.limit_id, "max_spend_usd": r.max_spend_usd, "remaining_capacity": r.remaining_capacity,
           "cap_usd": row_cap_usd(r), "effective_on": r.effective_on, "reported_on": r.reported_on,
           "reason": r.reason}
    if parsed:
        out["parsed"] = {k: v for k, v in parse_limit_row(r).items() if k not in ("raw", "limit_id")}
    return out


def _get_ad_limits(ctx: ToolContext, args: dict) -> ToolOutput:
    sid, aid = args.get("scope_id"), args.get("ad_id")
    if sid is not None:
        ctx.require_scope(sid)
    if aid is not None:
        ctx.require_ad(aid)
    as_of = ctx.as_of
    rows = [r for r in ctx.bundle.ad_limits
            if (sid is None or r.scope_id == sid) and (aid is None or r.ad_id == aid)]
    known = [r for r in rows if r.reported_on <= as_of]  # later-reported rows are invisible
    effective = resolve_effective_limits(known, as_of)
    by_pair: dict[tuple[str, str], list] = {}
    for r in known:
        by_pair.setdefault((r.scope_id, r.ad_id), []).append(r)
    out, ids = [], []
    for (sc, ad), rs in sorted(by_pair.items()):
        eff = effective.get((sc, ad))
        entry: dict[str, Any] = {"scope_id": sc, "ad_id": ad, "effective": _limit_json(eff) if eff else None,
                                 "superseded": [], "not_approved_for_current": [], "scheduled": []}
        if eff:
            ids += [eff.limit_id, sc, ad]
        for r in sorted(rs, key=lambda r: (r.effective_on, r.limit_id)):
            if eff is not None and r.limit_id == eff.limit_id:
                continue
            if r.effective_on > as_of:  # reported, not yet in force: shown anonymously, never usable
                entry["scheduled"].append({
                    "usable": False, "effective_on": r.effective_on, "max_spend_usd": r.max_spend_usd,
                    "remaining_capacity": r.remaining_capacity, "reason": r.reason})
            elif not parse_limit_row(r).get("approved_for_current", True):
                entry["not_approved_for_current"].append({**_limit_json(r, parsed=False), "usable": False})
            else:
                entry["superseded"].append({**_limit_json(r, parsed=False), "usable": False})
        out.append(entry)
    data = {"limits": out,
            "note": "A (scope, ad) pair without an effective row is bounded only by its scope cap (list_scopes). "
                    "Only `effective` rows are usable; `scheduled` rows are not in force at the cutoff."}
    n_eff = sum(1 for e in out if e["effective"])
    return ToolOutput(data, ids, f"{len(out)} pairs with limit rows, {n_eff} with an effective row")


def _list_comparisons(ctx: ToolContext, args: dict) -> ToolOutput:
    out, ids = [], []
    rows_by: dict[str, list] = {}
    for r in ctx.bundle.ab_tests:
        rows_by.setdefault(r.comparison_id, []).append(r)
    for cid in ctx.case_comparison_ids:
        rows = rows_by[cid]
        if not comparison_visible(rows, ctx.as_of):
            continue  # reported after the cutoff: invisible
        arms: dict[str, list[str]] = {}
        for r in rows:
            arms.setdefault(r.arm_id, []).append(r.delivery_id)
        res = ctx.comparisons.get(cid)
        out.append({"comparison_id": cid, "reported_on": max(r.reported_on for r in rows),
                    "arms": [{"arm_id": a, "delivery_ids": sorted(ds)} for a, ds in sorted(arms.items())],
                    "analyzable": res is not None})
        ids.append(cid)
    return ToolOutput({"comparisons": out}, ids, f"{len(out)} completed comparison(s) visible at cutoff")


def _get_ab_test(ctx: ToolContext, args: dict) -> ToolOutput:
    cid = args["comparison_id"]
    if cid not in ctx.case_comparison_ids:
        if ctx.store.ab_test(cid):
            raise ToolError(OUT_OF_SCOPE, f"{cid} belongs to another case")
        raise ToolError(NOT_FOUND, f"unknown comparison {cid}")
    res = ctx.comparisons.get(cid)
    if res is None:
        raise ToolError(NOT_AVAILABLE, f"{cid} has no usable result at the case cutoff")
    src = {}
    for r in ctx.store.ab_test(cid):
        src.setdefault(r.arm_id, {"assignment_method": r.assignment_method, "changed_element": r.changed_element,
                                  "held_fixed": r.held_fixed})
    arms = [{
        "arm_id": a.arm_id, "label": a.label, "ad_ids": list(a.ad_ids), "scope_ids": list(a.scope_ids),
        "delivery_ids": list(a.delivery_ids), "spend_usd": round(a.spend_usd, 2), "pooled": a.pooled,
        "pooling_note": a.pooling_note or None, "metrics": _pair_json(a.metrics), "source_text": src.get(a.arm_id),
    } for a in res.arms]
    data = {
        "comparison_id": cid, "reported_on": res.reported_on, "assignment": res.assignment,
        "isolated": res.isolated, "varied": list(res.varied), "held_fixed": list(res.held_fixed),
        "dropped_held_fixed": list(res.dropped_held_fixed),
        "changes": [{"element": c.element, "phrase": c.phrase} for c in res.changes], "arms": arms,
        "finding": res.finding, "winner_arm": res.winner_arm_id, "directional_winner_arm": res.directional_winner_arm_id,
        "winner_basis": res.winner_basis, "decision_impact": res.decision_impact, "flags": list(res.flags),
    }
    return ToolOutput(data, list(res.source_ids), f"{cid}: {res.decision_impact}, isolated={res.isolated}, winner={res.winner_arm_id}")


def _get_video_segments(ctx: ToolContext, args: dict) -> ToolOutput:
    d, peer = ctx.locate_delivery(args["delivery_id"])
    segs = [s for s in ctx.store.video_segments([d.delivery_id]) if s.reported_on <= ctx.as_of]
    out = []
    for s in segs:
        out.append({"segment_report_id": s.segment_report_id, "start_ms": s.segment_start_ms, "end_ms": s.segment_end_ms,
                    "playbacks_at_start": s.playbacks_at_start, "playbacks_at_end": s.playbacks_at_end,
                    "retention": round(s.playbacks_at_end / s.playbacks_at_start, 4) if s.playbacks_at_start else None,
                    "cta_clicks": s.cta_clicks, "reported_on": s.reported_on})
    ad = ctx.store.ad(d.ad_id)
    data = {"delivery_id": d.delivery_id, "ad_id": d.ad_id, "peer": peer, "media_type": media_type(ad.media_path if ad else None),
            "segments": out}
    if not out:
        data["note"] = "no video segment report is visible for this delivery"
    return ToolOutput(data, [d.delivery_id, *(s["segment_report_id"] for s in out)], f"{len(out)} segment(s) for {d.delivery_id}")


def _inspect_creative(ctx: ToolContext, args: dict) -> ToolOutput:
    ad = ctx.require_ad(args["ad_id"])
    kind = media_type(ad.media_path)
    stamps = [int(t) for t in args.get("timestamps") or []]
    path = ctx.store.media_path(ad)
    exists = bool(path and path.is_file())
    seg_deliveries = []
    if kind == "video":
        dids = [d.delivery_id for d in ctx.visible_deliveries if d.ad_id == ad.ad_id]
        have = {s.delivery_id for s in ctx.store.video_segments(dids) if s.reported_on <= ctx.as_of}
        seg_deliveries = sorted(have)
    data = {
        "ad_id": ad.ad_id, "ad_source": ad.ad_source, "peer": ad.ad_source == "peer", "brand": ad.brand,
        "ad_copy": ad.ad_copy, "cta": ad.cta,
        "media": {"type": kind, "path": ad.media_path or None, "filename": PurePosixPath(ad.media_path).name if ad.media_path else None,
                  "available": exists, "size_bytes": path.stat().st_size if exists else None},
        "requested_timestamps": stamps, "video_segment_delivery_ids": seg_deliveries,
        "description": None,
        "note": "Multimodal description of the image/video is not available yet (issue #25): only the ad copy, "
                "CTA and media metadata are returned. Use get_video_segments for per-segment retention.",
    }
    if stamps and kind != "video":
        data["note"] += " timestamps ignored: this ad has no video."
    return ToolOutput(data, [ad.ad_id], f"{ad.ad_id} {kind}, cta={ad.cta!r}, copy {len(ad.ad_copy or '')} chars")


def _get_peer_delivery(ctx: ToolContext, args: dict) -> ToolOutput:
    d, peer = ctx.locate_delivery(args["delivery_id"])
    if not peer:
        raise ToolError(OUT_OF_SCOPE, f"{d.delivery_id} is a delivery of {ctx.case_id}, not a peer delivery; use query_performance")
    facts, ids = delivery_facts(d, ctx.peer_snapshots(d))
    sc = ctx.store.scope(d.scope_id)
    ad = ctx.store.ad(d.ad_id)
    data = {
        "peer": True, "delivery": facts,
        "scope": {k: getattr(sc, k) for k in ("scope_id", "country", "region", "audience", "platform", "channel", "device",
                                               "os", "language", "age_band")} if sc else None,
        "ad": {"ad_id": ad.ad_id, "ad_copy": ad.ad_copy, "cta": ad.cta, "media_type": media_type(ad.media_path)} if ad else None,
        "note": "Peer delivery: a benchmark of the same campaign in another placement; not a fundable placement of this case.",
    }
    return ToolOutput(data, [*ids, d.scope_id, d.ad_id], f"peer {d.delivery_id} ad {d.ad_id} outcome {facts['outcome']['status']}")


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[ToolContext, dict], ToolOutput]

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": json.loads(json.dumps(self.input_schema))}


def _obj(props: dict[str, Any] | None = None, required: Iterable[str] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": props or {}, "required": list(required), "additionalProperties": False}


_S = {"type": "string"}

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("get_request",
             "Return this case's request: question, campaign, budget, objective, success event, secondary metric and "
             "limit, decision deadline and the as_of cutoff (fixed server-side; evidence after it is never returned).",
             _obj(), _get_request),
    ToolSpec("get_brief",
             "Return the client's campaign brief (markdown): goals, success criteria, budget rules, brand constraints.",
             _obj(), _get_brief),
    ToolSpec("list_scopes",
             "List this case's scopes (country, region, audience, platform, channel, device, language, age band, eligibility, "
             "spend cap) with the ads delivered in each, plus the campaign's ads and the visible peer benchmark deliveries.",
             _obj(), _list_scopes),
    ToolSpec("query_performance",
             "Pooled metrics per (scope, ad) as of the cutoff (primary metric, secondary metric vs its limit, spend, outcomes, "
             "status confirmed/pending/unavailable) plus per-delivery facts: impressions, clicks, CTR, spend, funnel counts, "
             "outcome and secondary report status. Filter with scope_id and/or ad_id; omit both for the whole case.",
             _obj({"scope_id": {**_S, "description": "scope id of this case, e.g. scope_12"},
                   "ad_id": {**_S, "description": "ad id of this campaign, e.g. ad_05"}}), _query_performance),
    ToolSpec("get_ad_limits",
             "Ad spend limits in force at the cutoff per (scope, ad): the effective row (cap, remaining capacity, parsed reason "
             "text), superseded / not-approved rows, and rows scheduled for later (not usable). Filter by scope_id and/or ad_id.",
             _obj({"scope_id": _S, "ad_id": _S}), _get_ad_limits),
    ToolSpec("list_comparisons",
             "List the completed A/B comparisons of this case that were reported by the cutoff (ids, arms, deliveries).",
             _obj(), _list_comparisons),
    ToolSpec("get_ab_test",
             "Analysed A/B comparison: what changed and what was held fixed, assignment reliability, per-arm primary/secondary "
             "metrics, whether the element is isolated, the decision impact and the winning arm if the evidence supports one.",
             _obj({"comparison_id": {**_S, "description": "e.g. ab-test_01 (from list_comparisons)"}}, ["comparison_id"]),
             _get_ab_test),
    ToolSpec("get_video_segments",
             "Per-segment video playback retention and CTA clicks for a delivery of this case (or a peer delivery of the same "
             "campaign); segments reported after the cutoff are omitted.",
             _obj({"delivery_id": {**_S, "description": "e.g. delivery_123"}}, ["delivery_id"]), _get_video_segments),
    ToolSpec("inspect_creative",
             "Inspect an ad's creative: ad copy, call to action and media metadata (type, path, size). A visual/audio description "
             "of the media is not available yet (description is null). Optional timestamps (milliseconds) mark video moments of interest.",
             _obj({"ad_id": {**_S, "description": "e.g. ad_05"},
                   "timestamps": {"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": MAX_TIMESTAMPS,
                                  "description": "video positions in milliseconds"}}, ["ad_id"]),
             _inspect_creative),
    ToolSpec("get_peer_delivery",
             "Facts of a peer benchmark delivery of the same campaign (listed by list_scopes): delivery metrics, outcome and "
             "secondary status at the cutoff, scope and ad. Peer evidence is context, not a fundable placement.",
             _obj({"delivery_id": {**_S, "description": "a peer delivery id from list_scopes"}}, ["delivery_id"]),
             _get_peer_delivery),
)


def _validate_args(schema: Mapping[str, Any], args: Mapping[str, Any]) -> list[str]:
    """Minimal JSON-Schema check for the subset the tools use (object/string/integer/array, required, enum)."""
    problems: list[str] = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            problems.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            if name in ("as_of", "case_id", "cutoff", "date"):
                problems.append(f"argument '{name}' is not accepted: the case and as_of cutoff are fixed server-side")
            else:
                problems.append(f"unexpected argument '{name}'")
            continue
        problems += _check_value(props[name], value, name)
    return problems


def _check_value(sch: Mapping[str, Any], v: Any, where: str) -> list[str]:
    t = sch.get("type")
    if t == "string":
        if not isinstance(v, str) or not v.strip():
            return [f"'{where}' must be a non-empty string"]
        if "enum" in sch and v not in sch["enum"]:
            return [f"'{where}' must be one of {sch['enum']}"]
    elif t == "integer":
        if isinstance(v, bool) or not isinstance(v, int):
            return [f"'{where}' must be an integer"]
        if "minimum" in sch and v < sch["minimum"]:
            return [f"'{where}' must be >= {sch['minimum']}"]
    elif t == "array":
        if not isinstance(v, list):
            return [f"'{where}' must be an array"]
        if len(v) > sch.get("maxItems", len(v)):
            return [f"'{where}' has more than {sch['maxItems']} items"]
        out: list[str] = []
        for i, x in enumerate(v):
            out += _check_value(sch.get("items", {}), x, f"{where}[{i}]")
        return out
    return []


class ToolRegistry:
    """Provider-neutral tool registry bound to one case; logs every call to the tracer."""

    def __init__(self, ctx: ToolContext, tracer: Any | None = None, tools: Iterable[ToolSpec] = TOOLS):
        self.ctx = ctx
        self.tracer = tracer
        self._tools = {t.name: t for t in tools}

    @classmethod
    def for_case(cls, store: DataStore, request: Request, tracer: Any | None = None) -> "ToolRegistry":
        return cls(ToolContext(store, request), tracer)

    def specs(self) -> list[dict[str, Any]]:
        """``[{name, description, input_schema}]`` (JSON Schema); see :func:`to_anthropic_tools` / :func:`to_openai_tools`."""
        return [t.spec() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        args = {} if args is None else args
        base = {"tool": name, "as_of": self.ctx.as_of}
        summary, sids = "", []
        try:
            spec = self._tools.get(name)
            if spec is None:
                raise ToolError(UNKNOWN_TOOL, f"unknown tool '{name}'; available: {', '.join(self._tools)}")
            if not isinstance(args, Mapping):
                raise ToolError(INVALID_ARGS, "arguments must be a JSON object")
            problems = _validate_args(spec.input_schema, args)
            if problems:
                raise ToolError(INVALID_ARGS, "; ".join(problems))
            out = spec.handler(self.ctx, dict(args))
            sids = list(dict.fromkeys(out.source_ids))
            result = {"ok": True, **base, "data": out.data, "source_ids": sids}
            result = json.loads(json.dumps(result, allow_nan=False))  # guarantee JSON-serializable
            summary = out.summary
        except ToolError as exc:
            result = {"ok": False, **base, "error": {"code": exc.code, "message": exc.message}, "source_ids": []}
            summary, sids = f"{exc.code}: {exc.message}", []
        except Exception as exc:  # never raise into the model
            result = {"ok": False, **base, "error": {"code": INTERNAL, "message": f"{type(exc).__name__}: {exc}"},
                      "source_ids": []}
            summary, sids = f"{INTERNAL}: {type(exc).__name__}", []
        latency = (time.perf_counter() - t0) * 1000
        if self.tracer is not None:
            self.tracer.tool_call(name, args if isinstance(args, Mapping) else {"_raw": str(args)}, summary, sids, latency,
                                  ok=result["ok"], error=result.get("error"))
        return result


# --------------------------------------------------------------------------
# provider format converters (pure dict transforms)
# --------------------------------------------------------------------------
def to_anthropic_tools(specs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic Messages API ``tools`` (the neutral spec already has this shape)."""
    return [{"name": s["name"], "description": s["description"], "input_schema": json.loads(json.dumps(s["input_schema"]))}
            for s in specs]


def to_openai_tools(specs: Iterable[Mapping[str, Any]], *, responses_api: bool = False) -> list[dict[str, Any]]:
    """OpenAI function tools: Chat Completions nested form, or the flat Responses-API form."""
    out = []
    for s in specs:
        params = json.loads(json.dumps(s["input_schema"]))
        if responses_api:
            out.append({"type": "function", "name": s["name"], "description": s["description"], "parameters": params})
        else:
            out.append({"type": "function",
                        "function": {"name": s["name"], "description": s["description"], "parameters": params}})
    return out
