"""Evidence refs builder with provenance and cutoff validation (issue #10).

Every number in a plan must cite the record behind it.  This module provides

* :class:`EvidenceCollector` -- ordered, de-duplicated ``{"source_id","detail"}`` list;
* builders producing short factual ``detail`` strings in the style of
  ``dataset/sample_output.csv`` (see below);
* :func:`validate_refs` -- checks every cited id exists, belongs to the case
  (or is a flagged / same-campaign peer record), is visible at ``as_of`` and is
  not duplicated.

Conventions inferred from the 37 sample plans
---------------------------------------------
* one ref per ``source_id`` (no duplicates in any sample); the case ref is first;
* then per scope (in order of first use): scope/cap ref, followed by each pair's
  outcome report then its secondary report; delivery / ad / ab-test /
  video-segment refs come last (they back creative / comparison claims);
* details are one short factual sentence, ``$`` amounts without trailing ``.0``,
  dates as ``Jan 6`` (no year), region names from the scope (``the`` only before
  United States / Northeast / Midwest / West Coast in "in ..." phrasing).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, Mapping, Sequence

from campaign_agent.data import DataStore
from campaign_agent.data.models import (
    Ad,
    AdLimit,
    Delivery,
    OutcomeReport,
    Request,
    Scope,
    SecondaryReport,
    VideoSegment,
)

from .metrics import PairMetrics
from .snapshots import PENDING, UNAVAILABLE

_THE_REGIONS = frozenset({"United States", "Northeast", "Midwest", "West Coast"})
_ID_RE = re.compile(
    r"^(case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test|video-segment)_\d+$"
)


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def fmt_usd(x: float | int | None) -> str:
    if x is None:
        return "$?"
    x = round(float(x), 2)
    sign, x = ("-", -x) if x < 0 else ("", x)
    return f"{sign}${int(x):,}" if x == int(x) else f"{sign}${x:,.2f}"


def fmt_date(iso: str | None) -> str:
    """'2026-12-18' -> 'Dec 18' (no year, no zero padding)."""
    if not iso:
        return "an unknown date"
    d = date.fromisoformat(iso[:10])
    return f"{d.strftime('%b')} {d.day}"


def fmt_int(n: int | float | None) -> str:
    return "?" if n is None else f"{int(n):,}"


def place_name(scope: Scope | None) -> str:
    if scope is None:
        return "the scope"
    return scope.region or scope.country


def place_in(scope: Scope | None) -> str:
    """Name with the article the samples use after 'in' ("the Northeast")."""
    n = place_name(scope)
    return f"the {n}" if n in _THE_REGIONS else n


def _sentence(text: str) -> str:
    text = text.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def objective_phrase(request: Request) -> str:
    event = request.success_event.replace("_", " ")
    if request.objective == "cost_per_outcome":
        return f"Lower cost per {event}"
    if request.objective == "net_value":
        return f"Maximize net value from {event}"
    return f"Maximize confirmed results for {event}"


# --------------------------------------------------------------------------
# collector
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Ref:
    source_id: str
    detail: str
    kind: str | None = None
    peer: bool = False

    def to_json(self) -> dict[str, str]:
        return {"source_id": self.source_id, "detail": self.detail}


class EvidenceCollector:
    """Ordered, de-duplicated evidence list (first detail wins; later duplicates
    are dropped, as in every sample plan)."""

    def __init__(self) -> None:
        self._refs: dict[str, Ref] = {}

    def add(self, source_id: str, detail: str, *, kind: str | None = None, peer: bool = False) -> bool:
        """Add a ref; returns False when ``source_id`` is already present or inputs are empty."""
        sid = (source_id or "").strip()
        detail = (detail or "").strip()
        if not sid or not detail or sid in self._refs:
            return False
        self._refs[sid] = Ref(sid, detail, kind or sid.rsplit("_", 1)[0], peer)
        return True

    def extend(self, refs: Iterable[Ref | tuple[str, str] | Mapping[str, str]]) -> None:
        for r in refs:
            if isinstance(r, Ref):
                self.add(r.source_id, r.detail, kind=r.kind, peer=r.peer)
            elif isinstance(r, Mapping):
                self.add(r["source_id"], r["detail"])
            else:
                self.add(r[0], r[1])

    def __contains__(self, source_id: str) -> bool:
        return source_id in self._refs

    def __len__(self) -> int:
        return len(self._refs)

    @property
    def refs(self) -> list[Ref]:
        return list(self._refs.values())

    @property
    def source_ids(self) -> list[str]:
        return list(self._refs)

    @property
    def peer_ids(self) -> set[str]:
        return {r.source_id for r in self._refs.values() if r.peer}

    def to_json(self) -> list[dict[str, str]]:
        return [r.to_json() for r in self._refs.values()]


# --------------------------------------------------------------------------
# builders (return list[Ref]; feed to EvidenceCollector.extend)
# --------------------------------------------------------------------------
def refs_for_request(request: Request) -> list[Ref]:
    """Case ref: objective, budget and evidence cutoff."""
    detail = (
        f"{objective_phrase(request)}. The budget is {fmt_usd(request.budget_usd)} "
        f"and the evidence cutoff is {fmt_date(request.as_of)}."
    )
    return [Ref(request.case_id, detail, "case")]


def ref_for_scope(scope: Scope) -> Ref:
    where = place_in(scope)
    if scope.eligible is False:
        return Ref(scope.scope_id, f"Ineligible placement in {where}. Spend cap {fmt_usd(0)}.", "scope")
    if scope.max_spend_usd is None:
        return Ref(scope.scope_id, f"Eligible placement in {where}. No scope spend cap.", "scope")
    return Ref(scope.scope_id, f"Eligible placement in {where}. Spend cap {fmt_usd(scope.max_spend_usd)}.", "scope")


def _outcome_detail(scope: Scope | None, ad_id: str, report: OutcomeReport | None, status: str,
                    settles_on: str | None) -> str:
    base = f"{place_name(scope)} qualifying outcome report for {ad_id}"
    if status == PENDING:
        return f"{base} is pending. Expected {fmt_date(settles_on)}." if settles_on else f"{base} is pending."
    return base


def _secondary_detail(metric: str, numerator: int | None, denominator: int | None, window_days: int | None,
                      status: str, settles_on: str | None) -> str:
    name = _sentence(metric)
    if status == PENDING:
        return f"{name} is pending. Expected {fmt_date(settles_on)}." if settles_on else f"{name} is pending."
    if status == UNAVAILABLE or numerator is None or denominator is None:
        return f"{name} was not available at the cutoff."
    over = f" over {window_days} days" if window_days else ""
    return f"{name} was {numerator} of {denominator}{over}."


def refs_for_pair_metrics(pair: PairMetrics, scope: Scope | None = None) -> list[Ref]:
    """Outcome report(s) then secondary report(s) actually used for the pair
    (superseded / future reports are intentionally not cited)."""
    out: list[Ref] = []
    for o in pair.outcome_snapshots:
        if o.report_id:
            out.append(Ref(o.report_id, _outcome_detail(scope, pair.ad_id, None, o.status, o.settles_on),
                           "outcome-report"))
    for s in pair.secondary_snapshots:
        if s.report_id:
            out.append(Ref(s.report_id, _secondary_detail(s.metric, s.numerator, s.denominator, s.window_days,
                                                          s.status, s.settles_on), "secondary-report"))
    return out


def refs_for_caps(capacity: Any, scope_id: str, ad_id: str, store: DataStore, *, binding_only: bool = False) -> list[Ref]:
    """Refs for the caps covering a placement: scope cap/ineligibility (scope ref),
    ad-limit rows (ad-limit ref; detail = the limit's own reason text) and
    question-level pools (cited via the case id)."""
    srcs = capacity.binding_sources(scope_id, ad_id) if binding_only else capacity.sources(scope_id, ad_id)
    out: list[Ref] = []
    for src in srcs:
        if src.kind in ("scope", "scope_ineligible"):
            sc = store.scope(src.source_id)
            if sc is not None:
                out.append(ref_for_scope(sc))
        elif src.kind == "ad_limit":
            row = store.get_record(src.source_id)
            sc = store.scope(scope_id)
            if isinstance(row, AdLimit):
                out.append(Ref(row.limit_id, _ad_limit_detail(row, sc), "ad-limit"))
        else:  # question_shared_cap / closed_market -> the request states it
            kind_txt = "Shared cap" if src.kind == "question_shared_cap" else "Closed market"
            amt = f" of {fmt_usd(src.amount)}" if src.kind == "question_shared_cap" and src.amount is not None else ""
            out.append(Ref(src.source_id, f"{kind_txt}{amt} stated in the request: {src.detail}.", "case"))
    return out


def _ad_limit_detail(row: AdLimit, scope: Scope | None) -> str:
    reason = (row.reason or "").strip()
    if reason:
        return reason
    if row.remaining_capacity == 0:
        return f"{row.ad_id} has no remaining capacity in {place_in(scope)}."
    return f"{row.ad_id} is capped at {fmt_usd(row.max_spend_usd)} in {place_in(scope)}."


def refs_for_delivery(delivery: Delivery, scope: Scope | None = None, *, full: bool = False, peer: bool = False) -> list[Ref]:
    """Delivery fact: ``ad_05 ran in New York City on Jan 6 and spent $52.``;
    ``full=True`` adds impressions and clicks (the second sample style)."""
    where = place_in(scope)
    if full:
        d = (f"{delivery.ad_id} ran in {where} on {fmt_date(delivery.delivery_date)}. {fmt_usd(delivery.spend_usd)} spent, "
             f"{fmt_int(delivery.impressions)} impressions, {fmt_int(delivery.clicks)} clicks.")
    else:
        d = f"{delivery.ad_id} ran in {where} on {fmt_date(delivery.delivery_date)} and spent {fmt_usd(delivery.spend_usd)}."
    return [Ref(delivery.delivery_id, d, "delivery", peer)]


def refs_for_ad(ad: Ad, note: str | None = None, *, peer: bool = False) -> list[Ref]:
    return [Ref(ad.ad_id, note or f"{ad.brand} ad copy, CTA, and linked creative.", "ad", peer)]


def refs_for_video_segment(seg: VideoSegment) -> list[Ref]:
    s, e = seg.segment_start_ms / 1000, seg.segment_end_ms / 1000
    cta = "no CTA click count" if seg.cta_clicks is None else f"{seg.cta_clicks} CTA clicks"
    return [Ref(seg.segment_report_id,
                f"{s:g}–{e:g}s in {seg.delivery_id}: {fmt_int(seg.playbacks_at_start)} starts, "
                f"{fmt_int(seg.playbacks_at_end)} reaching the end, {cta}.", "video-segment")]


def _join_and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def question_rule_sentences(request: Request) -> list[str]:
    """Short facts about rules that live only in the request's question (cited via the case id):
    a shared cap with its superseded / future history, and a minimum confirmed-outcome requirement."""
    from dataclasses import asdict

    from campaign_agent.constraints import extract_constraints
    from campaign_agent.engine.allocator import shared_cap_info

    try:
        cons = extract_constraints(request.question, asdict(request))
    except Exception:  # evidence must never break the run
        return []
    out: list[str] = []
    info = shared_cap_info(cons, request.as_of)
    if info is not None:
        ads = _join_and(info["ads"])
        if info["cap_usd"] is not None:
            sent = (f"The request states a shared cap of {fmt_usd(info['cap_usd'])} across {ads} together, "
                    f"effective {fmt_date(info['effective_on'])}, which controls at the cutoff")
            if info["superseded"]:
                sent += "; the " + _join_and([f"{fmt_usd(h['cap_usd'])} cap effective {fmt_date(h['effective_on'])}"
                                              for h in info["superseded"]]) + " is superseded"
            out.append(sent + ".")
        for h in info["future"]:
            out.append(f"A {fmt_usd(h['cap_usd'])} shared cap takes effect {fmt_date(h['effective_on'])}, "
                       "after the cutoff, so it is not applied.")
    n = cons.min_confirmed_outcomes
    if n is not None:
        out.append(f"The request requires at least {n} confirmed outcomes before funding an unproven option; "
                   "pending reports do not count.")
    return out


def refs_for_case(store: DataStore, request: Request, pairs: Sequence[PairMetrics], capacity: Any | None = None) -> list[Ref]:
    """Base-layer refs in sample order: case, then per scope (first use): scope/cap
    refs, then each pair's outcome + secondary report."""
    out = refs_for_request(request)
    extra = question_rule_sentences(request)
    if extra:  # the case ref is the citation for rules stated only in the question text
        out = [Ref(out[0].source_id, out[0].detail + " " + " ".join(extra), out[0].kind)]
    scopes = {s.scope_id: s for s in store.scopes(request.case_id)}
    seen: set[str] = set()
    for p in pairs:
        sc = scopes.get(p.scope_id) or store.scope(p.scope_id)
        if p.scope_id not in seen:
            seen.add(p.scope_id)
            if sc is not None:
                out.append(ref_for_scope(sc))
        if capacity is not None:
            out += [r for r in refs_for_caps(capacity, p.scope_id, p.ad_id, store) if r.kind != "scope"]
        out += refs_for_pair_metrics(p, sc)
    return out


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def validate_refs(
    refs: Iterable[Ref | Mapping[str, Any]],
    store: DataStore,
    request: Request,
    *,
    peer_ids: Iterable[str] = (),
) -> list[str]:
    """Return a list of problems (empty = valid).

    Checks: id format and existence; no duplicates; non-empty detail; case
    membership (case id == request; scope in case scopes; delivery/report linked
    to the case's deliveries; ad in the case's campaign; ab-test arms' deliveries
    in the case; limits on case scopes); peer records (peer scope/delivery of the
    case's campaign, or ids in ``peer_ids``) are allowed; every dated record
    (reported_on / delivery_date) must be <= ``request.as_of``.
    """
    problems: list[str] = []
    peers = set(peer_ids)
    case_scopes = {s.scope_id for s in store.scopes(request.case_id)}
    case_dels = {d.delivery_id for d in store.deliveries(request.case_id)}
    peer_dels = {d.delivery_id for d in store.peer_deliveries(request.campaign_id)}
    peer_scope_ids = {d.scope_id for d in store.peer_deliveries(request.campaign_id)}
    as_of = request.as_of
    seen: set[str] = set()

    def delivery_ok(did: str, sid: str) -> bool:
        if did in case_dels:
            return True
        if did in peer_dels or sid in peers or did in peers:
            return True
        problems.append(f"{sid}: delivery {did} is not part of {request.case_id}")
        return False

    def late(sid: str, field: str, value: str | None) -> None:
        if value and value > as_of:
            problems.append(f"{sid}: {field} {value} is after as_of {as_of}")

    for ref in refs:
        sid = ref.source_id if isinstance(ref, Ref) else str(ref.get("source_id", ""))
        detail = ref.detail if isinstance(ref, Ref) else ref.get("detail")
        sid = sid.strip()
        if not sid:
            problems.append("empty source_id")
            continue
        if sid in seen:
            problems.append(f"{sid}: duplicate source_id")
        seen.add(sid)
        if not isinstance(detail, str) or not detail.strip():
            problems.append(f"{sid}: empty detail")
        if not _ID_RE.match(sid):
            problems.append(f"{sid}: unrecognised source_id format")
            continue
        rec = store.get_record(sid)
        if rec is None:
            problems.append(f"{sid}: record does not exist")
            continue

        if sid.startswith("case_"):
            if sid != request.case_id:
                problems.append(f"{sid}: different case than {request.case_id}")
        elif sid.startswith("scope_"):
            if sid not in case_scopes and not (sid in peer_scope_ids or sid in peers):
                problems.append(f"{sid}: scope belongs to {rec.case_id or 'no case (peer)'}, not {request.case_id}")
        elif sid.startswith("ad-limit_"):
            if rec.scope_id not in case_scopes:
                problems.append(f"{sid}: limit is on foreign scope {rec.scope_id}")
            late(sid, "reported_on", rec.reported_on)
        elif sid.startswith("ad_"):
            if rec.campaign_id != request.campaign_id:
                problems.append(f"{sid}: ad belongs to {rec.campaign_id}, not {request.campaign_id}")
        elif sid.startswith("delivery_"):
            delivery_ok(sid, sid)
            late(sid, "delivery_date", rec.delivery_date)
        elif sid.startswith(("outcome-report_", "secondary-report_", "video-segment_")):
            delivery_ok(rec.delivery_id, sid)
            late(sid, "reported_on", rec.reported_on)
        elif sid.startswith("ab-test_"):
            for row in rec:
                if row.delivery_id not in case_dels and row.delivery_id not in peer_dels and sid not in peers:
                    problems.append(f"{sid}: arm {row.arm_id} delivery {row.delivery_id} is not part of {request.case_id}")
                late(sid, "reported_on", row.reported_on)
    return problems
