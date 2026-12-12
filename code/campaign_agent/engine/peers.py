"""Peer benchmark comparability check and peer creative ideas (issue #19).

57 of the 500 scored requests (and 5 of the 37 samples' neighbours) name a *reference extract*:
"Use delivery_N as the reference extract for this review" / "A past campaign report looks stronger".
Survey of those 57 reference deliveries (see ``tests/test_peers.py`` for the pinned examples)::

    40  client archive   ad_source='campaign', a delivery in an INELIGIBLE scope of the same case, only
                         a funnel report (7-day "Paid outbound clicks" -- 24 -- or a dashboard
                         "landing_engaged_session"/"landing_page_session" pair whose final day is a
                         partial export -- 16): no qualifying-outcome report at all.
    17  peer extract     ad_source='peer' in a peer scope (case_id NULL) carrying the *peer brand's*
                         outcome (a different event for 13, the client's own event for 4) plus one
                         funnel report: 14-day "engagement_interaction" (all clicks and reactions) or
                         7-day "outbound_click" (paid clicks).

Peers are never fundable.  Their numbers are computed exactly like client metrics
(:func:`campaign_agent.engine.metrics.compute_pair` over the snapshots visible at ``as_of``) and only
used as a benchmark when **all three** comparability checks pass:

``goal``      the peer reports a confirmed *outcome-stage* report for ``request.success_event``
              (same event id).  A different event ("verified_in_store_footwear_sale" vs the client's
              "retained_eligible_air_monarch_iv_order"), only a funnel report, a pending count, or a
              delivery dated after the cutoff fails.
``audience``  at least one client scope matches the peer scope on country, market (region), platform,
              channel and audience text (the word "eligible" is ignored).  A client-archive reference
              whose own scope is ineligible fails too: that placement cannot be booked.
``window``    the measurement windows line up: the peer's funnel report must be an event the client also
              reports over the *same number of days* (client paid clicks use 7-day windows, so the 14-day
              all-interactions count fails), no export may be marked partial ("final day is a partial
              export"), and when both sides have a secondary review window the day counts must match.
              A peer with no stated window cannot be verified.

Outcome: of the 57, **2 are comparable** (case_331 Meesho delivery_2187 and case_601 Dunkin' delivery_2348:
same event, same audience, same 7-day click window); the 55 others fail with explicit reasons.

The peer's own numbers are always computed and shown (``own_metrics``, on the peer's own event), but
``benchmark`` is only filled when comparable.  Peer creative may still inspire a proposed test or a
creative brief (:func:`peer_creative_idea`), flagged as peer evidence, whether or not the numbers are
comparable.

LLM hook: every verdict carries machine reasons (``reason_codes``) and short human ``reasons``; an LLM
may rewrite the prose or add image/video observations but must not flip ``comparable``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Iterable, Sequence

from campaign_agent.data import DataStore
from campaign_agent.data.models import Ad, Delivery, OutcomeReport, Request, Scope
from campaign_agent.engine.evidence import Ref, fmt_date, place_in, refs_for_ad, refs_for_delivery
from campaign_agent.engine.metrics import PairMetrics, compute_pair
from campaign_agent.engine.snapshots import CONFIRMED, classify_definition, select_case_snapshots

_WINDOW_RE = re.compile(r"Reporting window (\d{4}-\d{2}-\d{2}) through (\d{4}-\d{2}-\d{2})", re.I)

# reason codes
NOT_VISIBLE = "delivery_after_cutoff"
GOAL_DIFFERENT_EVENT = "goal_different_event"
GOAL_FUNNEL_ONLY = "goal_funnel_only"
GOAL_PENDING = "goal_pending"
GOAL_NO_REPORT = "goal_no_report"
AUDIENCE_MISMATCH = "audience_mismatch"
AUDIENCE_INELIGIBLE = "audience_ineligible_scope"
WINDOW_PARTIAL = "window_partial_export"
WINDOW_DIFFERENT = "window_different_length"
WINDOW_METRIC = "window_different_metric"
WINDOW_UNSTATED = "window_not_stated"
WINDOW_SECONDARY = "window_secondary_days_differ"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def window_days(definition: str | None) -> int | None:
    """Inclusive day count of ``Reporting window A through B`` (``None`` when not stated)."""
    m = _WINDOW_RE.search(definition or "")
    if not m:
        return None
    a, b = (date.fromisoformat(x) for x in m.groups())
    return (b - a).days + 1


def _words(snake: str) -> str:
    return snake.replace("_", " ")


def _norm_audience(text: str | None) -> str:
    t = re.sub(r"\beligible\b", " ", (text or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def scope_differences(peer: Scope, client: Scope) -> list[str]:
    """Names of the audience fields on which ``peer`` and ``client`` differ."""
    diffs = []
    if peer.country != client.country:
        diffs.append("country")
    if (peer.region or "") != (client.region or ""):
        diffs.append("market")
    if peer.platform != client.platform:
        diffs.append("platform")
    if peer.channel != client.channel:
        diffs.append("channel")
    if _norm_audience(peer.audience) != _norm_audience(client.audience):
        diffs.append("audience")
    return diffs


@dataclass(frozen=True, slots=True)
class Check:
    name: str  # goal | audience | window
    ok: bool
    detail: str  # one short sentence
    codes: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"check": self.name, "ok": self.ok, "detail": self.detail, "codes": list(self.codes)}


@dataclass(slots=True)
class PeerAssessment:
    request_case_id: str
    delivery_id: str
    ad_id: str
    scope_id: str
    brand: str
    is_peer: bool  # ad_source == 'peer' (False: a client past-campaign extract)
    delivery_date: str
    checks: list[Check]
    own_metrics: PairMetrics | None  # computed like client metrics on the peer's own event (None if no outcome)
    own_event: str | None
    request_metrics: PairMetrics | None  # on request.success_event (None when the event is absent)
    matched_client_scope: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def comparable(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def reasons(self) -> list[str]:
        return [c.detail for c in self.checks if not c.ok]

    @property
    def reason_codes(self) -> list[str]:
        return [code for c in self.checks if not c.ok for code in c.codes]

    @property
    def benchmark(self) -> dict[str, Any] | None:
        """Peer primary metric on the request's own event; only when comparable."""
        m = self.request_metrics
        if not self.comparable or m is None:
            return None
        return {"delivery_id": self.delivery_id, "ad_id": self.ad_id, "spend_usd": m.spend_usd,
                "qualifying_outcomes": m.qualifying_outcomes, "primary": m.primary.to_json(),
                "secondary": m.secondary.to_json(True) if m.secondary.status == CONFIRMED else None}

    @property
    def source_ids(self) -> tuple[str, ...]:
        m = self.own_metrics
        ids = [self.delivery_id, self.ad_id]
        if m is not None:
            ids += list(m.outcome_report_ids) + list(m.secondary_report_ids)
        return tuple(dict.fromkeys(ids))

    def verdict_sentence(self) -> str:
        who = self.brand if self.is_peer else f"the client's own past {self.delivery_id}"
        if self.comparable:
            return (f"{who} is comparable on goal, audience and measurement window, so it can be used as a "
                    f"benchmark.")
        return f"{who} is not a fair benchmark: " + "; ".join(self.reasons) + "."

    def to_json(self) -> dict[str, Any]:
        return {
            "delivery_id": self.delivery_id, "ad_id": self.ad_id, "scope_id": self.scope_id, "brand": self.brand,
            "peer": self.is_peer, "comparable": self.comparable, "reasons": self.reasons,
            "reason_codes": self.reason_codes, "checks": [c.to_json() for c in self.checks],
            "matched_client_scope": self.matched_client_scope, "benchmark": self.benchmark,
            "own_event": self.own_event,
            "own_metrics": None if self.own_metrics is None else self.own_metrics.to_json(True),
            "notes": list(self.notes),
        }

    def refs(self, store: DataStore) -> list[Ref]:
        """Evidence refs for the peer delivery (and ad), flagged peer, with the verdict as detail."""
        d = store.delivery(self.delivery_id)
        ad = store.ad(self.ad_id)
        sc = store.scope(self.scope_id)
        out: list[Ref] = []
        if d is not None:
            base = refs_for_delivery(d, sc, peer=True)[0]
            verdict = "Comparable benchmark." if self.comparable else "Not comparable: " + "; ".join(self.reasons) + "."
            out.append(Ref(base.source_id, f"{base.detail} {verdict}", "delivery", True))
        if ad is not None and self.is_peer:
            out.extend(refs_for_ad(ad, f"{ad.brand} peer creative (copy, CTA, media).", peer=True))
        return out


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def _case_windows(store: DataStore, request: Request) -> tuple[dict[str, set[int]], set[int]]:
    """Client-side reporting windows visible at ``as_of``: ``({funnel event: {days}}, {secondary window days})``."""
    b = store.case_bundle(request.case_id)
    funnel: dict[str, set[int]] = {}
    for o in b.outcome_reports:
        if o.reported_on <= request.as_of and (n := window_days(o.measurement_definition)):
            funnel.setdefault(o.event, set()).add(n)
    sec = {s.window_days for s in b.secondary_reports
           if s.reported_on <= request.as_of and s.metric == request.secondary_metric and s.window_days}
    return funnel, sec


def _goal_check(request: Request, delivery: Delivery, orows: Sequence[OutcomeReport], visible: bool) -> Check:
    if not visible:
        return Check("goal", False, f"{delivery.delivery_id} is dated {fmt_date(delivery.delivery_date)}, after the "
                     f"{fmt_date(request.as_of)} cutoff", (NOT_VISIBLE,))
    vis = [o for o in orows if o.reported_on <= request.as_of]
    outcomes = [o for o in vis if o.stage == "outcome"]
    same = [o for o in outcomes if o.event == request.success_event]
    if same:
        last = max(same, key=lambda o: (o.reported_on, o.report_id))
        if last.count is None:
            return Check("goal", False, "the peer's qualifying-outcome count is still pending", (GOAL_PENDING,))
        return Check("goal", True, f"same qualifying outcome ({_words(request.success_event)})")
    if outcomes:
        ev = ", ".join(sorted({_words(o.event) for o in outcomes}))
        return Check("goal", False, f"its outcome is '{ev}', not the client's '{_words(request.success_event)}'",
                     (GOAL_DIFFERENT_EVENT,))
    funnel = sorted({_words(o.event) for o in vis if o.stage == "funnel"})
    if funnel:
        return Check("goal", False, f"it only reports funnel counts ({', '.join(funnel)}) and no qualifying "
                     f"outcome for '{_words(request.success_event)}'", (GOAL_FUNNEL_ONLY,))
    return Check("goal", False, "no report is visible at the cutoff", (GOAL_NO_REPORT,))


def _audience_check(store: DataStore, request: Request, scope: Scope, client_scopes: Sequence[Scope]
                    ) -> tuple[Check, str | None]:
    own_case = scope.case_id == request.case_id  # a client-archive extract: its scope belongs to this case
    candidates = [s for s in client_scopes if s.scope_id != scope.scope_id]
    eligible = [s for s in candidates if s.eligible]
    pool = eligible or candidates
    best: tuple[int, Scope] | None = None
    for s in pool:
        diff = scope_differences(scope, s)
        if best is None or len(diff) < best[0]:
            best = (len(diff), s)
    if best is None:
        return Check("audience", False, "the case has no client scope to compare the audience with",
                     (AUDIENCE_MISMATCH,)), None
    n_diff, match = best
    if n_diff:
        diffs = ", ".join(scope_differences(scope, match))
        return Check("audience", False,
                     f"its audience ('{scope.audience}' in {place_in(scope)} on {scope.platform}) differs from the "
                     f"client's closest scope {match.scope_id} on {diffs}", (AUDIENCE_MISMATCH,)), match.scope_id
    if own_case and scope.eligible is False:
        return Check("audience", False,
                     f"the extract's own placement ({scope.scope_id}) is ineligible for this client, although its "
                     f"audience matches {match.scope_id}", (AUDIENCE_INELIGIBLE,)), match.scope_id
    return Check("audience", True, f"same audience, market and placement as client scope {match.scope_id}"), match.scope_id


def _window_check(request: Request, orows: Sequence[OutcomeReport], srows: Sequence[Any],
                  client_funnel: dict[str, set[int]], client_sec: set[int]) -> Check:
    vis = [o for o in orows if o.reported_on <= request.as_of]
    problems: list[str] = []
    codes: list[str] = []
    stated = False
    for o in vis:
        if o.stage != "funnel":
            continue
        n = window_days(o.measurement_definition)
        _kind, flags = classify_definition(o.measurement_definition)
        if "partial_window" in flags:
            problems.append(f"its {_words(o.event)} export is partial (the final day is incomplete)")
            codes.append(WINDOW_PARTIAL)
            stated = True
            continue
        if n is None:
            continue
        stated = True
        cdays = client_funnel.get(o.event)
        if cdays is None:
            have = ", ".join(f"{_words(e)} over {'/'.join(map(str, sorted(d)))} days"
                             for e, d in sorted(client_funnel.items())) or "no windowed funnel counts"
            problems.append(f"it counts {_words(o.event)} over {n} days; the client reports {have}")
            codes.append(WINDOW_METRIC)
        elif n not in cdays:
            problems.append(f"its {_words(o.event)} window is {n} days against the client's "
                            f"{'/'.join(map(str, sorted(cdays)))}")
            codes.append(WINDOW_DIFFERENT)
    psec = {s.window_days for s in srows if s.reported_on <= request.as_of and s.window_days}
    if psec and client_sec:
        stated = True
        if not psec & client_sec:
            problems.append(f"its secondary review window is {'/'.join(map(str, sorted(psec)))} days against the "
                            f"client's {'/'.join(map(str, sorted(client_sec)))}")
            codes.append(WINDOW_SECONDARY)
    elif psec:
        stated = True
    if problems:
        return Check("window", False, "; ".join(problems), tuple(dict.fromkeys(codes)))
    if not stated:
        return Check("window", False, "no measurement window is stated for the extract", (WINDOW_UNSTATED,))
    return Check("window", True, "same reporting window length as the client's reports")


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def peer_metrics(store: DataStore, request: Request, delivery: Delivery, *, event: str | None = None,
                 secondary_metric: str | None = None) -> PairMetrics | None:
    """Metrics of one (peer) delivery computed like client pairs, on ``event`` (default: the request's).

    ``None`` when the delivery is dated after ``as_of`` (nothing visible)."""
    req = replace(request, success_event=event or request.success_event,
                  secondary_metric=secondary_metric or request.secondary_metric)
    orows = store.outcome_reports([delivery.delivery_id])
    srows = store.secondary_reports([delivery.delivery_id])
    snaps = select_case_snapshots(req, [delivery], orows, srows)
    if delivery.delivery_id not in snaps.outcomes:
        return None
    return compute_pair(req, delivery.ad_id, delivery.scope_id, [delivery], snaps, include_counts=True)


def assess_peer_delivery(store: DataStore, request: Request, delivery_id: str) -> PeerAssessment | None:
    """Comparability verdict of ``delivery_id`` against the request's goal, audience and window."""
    d = store.delivery(delivery_id)
    if d is None:
        return None
    ad = store.ad(d.ad_id)
    scope = store.scope(d.scope_id)
    if ad is None or scope is None:
        return None
    orows = store.outcome_reports([delivery_id])
    srows = store.secondary_reports([delivery_id])
    visible = d.delivery_date <= request.as_of
    client_scopes = store.scopes(request.case_id)
    cfunnel, csec = _case_windows(store, request)

    goal = _goal_check(request, d, orows, visible)
    audience, matched = _audience_check(store, request, scope, client_scopes)
    window = _window_check(request, orows, srows, cfunnel, csec)

    # peer's own numbers on its own outcome event (informational) and on the request's event
    vis_out = sorted({(o.event) for o in orows if o.stage == "outcome" and o.reported_on <= request.as_of})
    own_event = request.success_event if request.success_event in vis_out else (vis_out[0] if vis_out else None)
    own_metrics = None
    req_metrics = None
    notes: list[str] = []
    if visible:
        sec_names = sorted({s.metric for s in srows if s.reported_on <= request.as_of})
        sec = request.secondary_metric if request.secondary_metric in sec_names else (sec_names[0] if sec_names else None)
        if own_event:
            own_metrics = peer_metrics(store, request, d, event=own_event, secondary_metric=sec)
        if request.success_event in vis_out:
            req_metrics = peer_metrics(store, request, d)
        if sec and sec != request.secondary_metric:
            notes.append(f"peer secondary '{_words(sec)}' is not the client's '{_words(request.secondary_metric)}'")
    if d.delivery_date > request.as_of:
        notes.append("delivery is dated after as_of; no metrics computed")
    return PeerAssessment(
        request.case_id, d.delivery_id, d.ad_id, d.scope_id, ad.brand, ad.ad_source == "peer", d.delivery_date,
        [goal, audience, window], own_metrics, own_event, req_metrics, matched, notes,
    )


def peer_deliveries_visible(store: DataStore, request: Request) -> list[Delivery]:
    """Peer deliveries of the request's campaign dated on or before ``as_of``."""
    return [d for d in store.peer_deliveries(request.campaign_id) if d.delivery_date <= request.as_of]


def assess_case_peers(store: DataStore, request: Request, constraints: Any = None) -> list[PeerAssessment]:
    """The named reference extract when the request has one, else every visible peer delivery of the campaign."""
    ref = getattr(constraints, "reference_delivery_id", None)
    ids = [ref] if ref else [d.delivery_id for d in peer_deliveries_visible(store, request)]
    out = [a for i in ids if (a := assess_peer_delivery(store, request, i)) is not None]
    return out


def best_assessment_for_ad(assessments: Iterable[PeerAssessment], ad_id: str) -> PeerAssessment | None:
    """The most informative verdict among the deliveries of one peer ad: a comparable one, else the one
    failing the fewest checks (ties: the most recent delivery, then id)."""
    mine = [a for a in assessments if a.ad_id == ad_id]
    if not mine:
        return None
    return sorted(mine, key=lambda a: (not a.comparable, sum(1 for c in a.checks if not c.ok),
                                       -date.fromisoformat(a.delivery_date).toordinal(), a.delivery_id))[0]


def peer_request_relevant(constraints: Any) -> bool:
    """True when the request is about a peer / reference extract."""
    arch = set(getattr(constraints, "archetypes", []) or [])
    return bool(getattr(constraints, "reference_delivery_id", None) or getattr(constraints, "peer_brand", None)
                or getattr(constraints, "peer_benchmark", False)
                or arch & {"peer_benchmark_report", "peer_creative_idea"})


# --------------------------------------------------------------------------
# peer creative ideas
# --------------------------------------------------------------------------
# (regex on the peer copy, creative element, short description of the peer's angle)
_ANGLES: list[tuple[str, str, str]] = [
    (r"free delivery|free shipping|cash[- ]on[- ]delivery|delivery", "delivery copy", "delivery-promise"),
    (r"\d+% off|\bsave\b|\bdiscount|rs\.?\s?\d+|₹\s?\d+|\$\s?\d+|\boff\b|deal", "offer copy", "price-or-discount"),
    (r"rewards?|points", "rewards copy", "rewards"),
    (r"returns?|refund", "returns copy", "easy-returns"),
    (r"pickup|pick up|order ahead|\bapp\b", "app-order copy", "in-app ordering"),
]


@dataclass(frozen=True, slots=True)
class PeerIdea:
    peer_ad_id: str
    peer_delivery_id: str | None
    brand: str
    element: str  # client element to test
    detail: str  # the peer detail that inspired it (a quoted line of copy)
    angle: str
    media_path: str | None = None
    comparable: bool | None = None  # verdict of the peer delivery, when assessed

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(i for i in (self.peer_ad_id, self.peer_delivery_id) if i)


def _lines(copy: str | None) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", copy or "")
    return [p.strip() for p in parts if p and p.strip()]


def peer_creative_idea(store: DataStore, request: Request, peer_ad: Ad, *, hint: str = "",
                       delivery_id: str | None = None, comparable: bool | None = None) -> PeerIdea | None:
    """One deterministic idea from a peer ad's copy: the line that carries the angle the request hints at
    (else the first angle found).  The LLM stage can replace the wording and look at the image/video."""
    text = peer_ad.ad_copy or ""
    if not text.strip():
        return None
    hint_l = hint.lower()
    ordered = list(_ANGLES)
    # an angle named in the request wins (e.g. "free delivery", "rewards")
    ordered.sort(key=lambda a: 0 if re.search(a[0], hint_l) and re.search(a[0], text.lower()) else 1)
    for rx, element, angle in ordered:
        if not re.search(rx, text, re.I):
            continue
        for line in _lines(text):
            if re.search(rx, line, re.I):
                return PeerIdea(peer_ad.ad_id, delivery_id, peer_ad.brand, element, line, angle,
                                peer_ad.media_path or None, comparable)
    first = (_lines(text) or [text])[0]
    return PeerIdea(peer_ad.ad_id, delivery_id, peer_ad.brand, "headline", first, "headline",
                    peer_ad.media_path or None, comparable)


def peer_ideas_for_case(store: DataStore, request: Request, constraints: Any = None,
                        assessments: Sequence[PeerAssessment] | None = None) -> list[PeerIdea]:
    """Peer creative ideas for the request: the named reference's ad first, then the other peer ads of the
    campaign (one idea per peer ad)."""
    assessments = list(assessments if assessments is not None else assess_case_peers(store, request, constraints))
    by_ad = {i: best_assessment_for_ad(assessments, i) for i in dict.fromkeys(a.ad_id for a in assessments if a.is_peer)}
    order: list[str] = list(by_ad)
    for ad in store.ads(request.campaign_id):
        if ad.ad_source == "peer" and ad.ad_id not in order:
            order.append(ad.ad_id)
    brand = getattr(constraints, "peer_brand", None)
    ideas: list[PeerIdea] = []
    for ad_id in order:
        ad = store.ad(ad_id)
        if ad is None or ad.ad_source != "peer" or (brand and ad.brand.lower() != brand.lower()):
            continue
        a = by_ad.get(ad_id)
        idea = peer_creative_idea(store, request, ad, hint=request.question, delivery_id=a.delivery_id if a else None,
                                  comparable=a.comparable if a else None)
        if idea:
            ideas.append(idea)
    return ideas


def summarize_peer_verdicts(assessments: Iterable[PeerAssessment]) -> str:
    """Short human summary for the rationale / LLM prompt."""
    return " ".join(a.verdict_sentence() for a in assessments)


__all__ = [
    "Check", "PeerAssessment", "PeerIdea", "assess_case_peers", "best_assessment_for_ad", "assess_peer_delivery", "peer_creative_idea",
    "peer_ideas_for_case", "peer_metrics", "peer_request_relevant", "scope_differences", "window_days",
    "summarize_peer_verdicts",
]
