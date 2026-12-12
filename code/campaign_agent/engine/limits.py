"""Effective ad limits, scope caps and shared capacity pools at ``as_of``.

Dataset survey (``ad_limits``, 792 rows) -- what the data means
================================================================

Versioning.  Rows are versioned per ``(scope_id, ad_id)``: *provisional*
(earliest), *updated approval* (the one usually in force) and *next release*
(``effective_on`` after the cutoff; ``reported_on`` may also be after it).  A
row is usable at ``as_of`` iff ``effective_on <= as_of`` AND
``reported_on <= as_of`` (ISO strings compare lexicographically).  Among usable
rows the one with the greatest ``(effective_on, reported_on, limit_id)`` wins.
There are no ties on ``(scope_id, ad_id, effective_on)`` in the data, and
``reported_on > effective_on`` never occurs (reports are same-day or earlier
for "next release" rows), so the tie-break is only a stable fallback.
Rows flagged ``approved_for_current=False`` by :func:`parse_limit_reason`
("Not approved for the current booking", "too late to use as an approved
quote") are skipped when picking the effective row, because they describe a
later cycle even if their dates have passed.

``remaining_capacity`` semantics.  It is NULL in 774/792 rows.  It is a
*unit* count (orders / installs / stock units), NOT dollars and NOT a dollar
cap: the only positive value is ``ad-limit_01`` (``remaining_capacity=12`` with
``max_spend_usd=55``) and the sample allocation funds the full $55.  The
other 17 non-null values are all ``0`` and all appear on "Updated operations
approval ... Availability is local and cannot be transferred." rows, whose
``max_spend_usd`` is also 0.0 (the CHECK constraint guarantees one of the two
is non-NULL).  Rule implemented: ``remaining_capacity == 0`` => dollar cap 0
even if ``max_spend_usd > 0``; a positive value is informational only
(exposed on the cap source) and never tightens or loosens the dollar cap.

Missing limit rows.  A placement with no *effective* ``ad_limits`` row is
bounded only by its scope cap (uncapped by ad).  Evidence: in the 37 sample
plans 53 of 59 funded placements have no ad-limit row at all (e.g. case_02
scope_54/ad_05 $77 == scope cap 77) and are funded up to the scope cap; the 6
that carry a row (case_01, 16, 26, 35, 636, 637) are each funded at exactly
the row's ``max_spend_usd`` (binding).  The same rule is used when rows exist for the pair but none is
effective yet at ``as_of``.

Null caps.  ``Scope.max_spend_usd is None`` on an *eligible* scope means
uncapped by the scope (only test/block cases).  ``eligible is False`` scopes
have a NULL cap by schema but are not fundable: modelled as a 0 pool.
``max_spend_usd`` is the scope's *remaining* room already (case_16: scope_93
cap 75 == 30 + 45 funded) and is SHARED by every ad placed in that scope.

Reason-text templates (792 rows; counts from the data)
------------------------------------------------------
See :data:`REASON_TEMPLATES` and :func:`parse_limit_reason`.  Numbers that are
parsed: additional-spend dollars, block price, finance contribution per order
(+ booking price), per-arm media price, setup fee, per-arm minimum / available
/ per-day delivery, review days, start date, accelerated-vs-standard slot
options, max video slot seconds, crop percent.  Everything else keeps only the
raw text (creative / trafficking handoff constraints are prose).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Mapping

from campaign_agent.data import AdLimit, DataStore, Request, Scope

EPS = 1e-9

# --------------------------------------------------------------------------
# reason-text parsing
# --------------------------------------------------------------------------

_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_N = r"(\d+|" + "|".join(_NUM_WORDS) + r")"
_MONEY = r"\$(\d+(?:\.\d+)?)"


def _num(tok: str) -> int:
    return int(tok) if tok.isdigit() else _NUM_WORDS[tok.lower()]


def _f(m: "re.Match[str]", i: int = 1) -> float:
    return float(m.group(i))


def _month_day(text: str, year: int | None) -> tuple[str | None, str | None]:
    """First ``Month D`` (or ISO date) in ``text`` -> (iso or None, raw)."""
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if m:
        return m.group(1), m.group(1)
    m = re.search(r"\b(" + "|".join(k.capitalize() for k in _MONTHS) + r") (\d{1,2})\b", text)
    if not m:
        return None, None
    raw = f"{m.group(1)} {m.group(2)}"
    if year is None:
        return None, raw
    return date(year, _MONTHS[m.group(1).lower()], int(m.group(2))).isoformat(), raw


# (template id, compiled regex on the *start* of the reason, human description)
REASON_TEMPLATES: list[tuple[str, "re.Pattern[str]", str]] = [
    ("test_slot_clearance", re.compile(r"^Signed placement clearance for the current rollout\. \S"),
     "signed clearance + per-arm test quote (media floor, setup, recipients, review days) [4 rows]"),
    ("signed_clearance", re.compile(r"^Signed placement clearance for the current rollout\.$"),
     "plain signed clearance, no numbers [16]"),
    ("test_slot_options", re.compile(r"^Both slots attach"),
     "standard vs accelerated test slot quote [2]"),
    ("provisional_accelerated_quote", re.compile(r"^Provisional accelerated quote"),
     "superseded provisional test quote [2]"),
    ("roster_refresh_future", re.compile(r"^Next roster refresh"),
     "future roster refresh, not usable at the cutoff [2]"),
    ("indivisible_block", re.compile(r"^Signed indivisible booking"),
     "full block price, no partial placement [20]"),
    ("finance_terms", re.compile(r"^Signed account finance terms"),
     "booking price + signed contribution per qualifying order [20]"),
    ("finance_revision_next_cycle", re.compile(r"^Next-cycle finance revision"),
     "later-cycle contribution, not approved for current booking [10]"),
    ("provisional_booking_quote", re.compile(r"^Earlier provisional booking quote"),
     "superseded by the signed quote [10]"),
    ("additional_spend_cap", re.compile(
        r"^(Boston operations cleared up to|The available stock supports only|The dealer can support) \$"),
     "stated $ of additional spend [1+2+1]"),
    ("trafficking_handoff", re.compile(r"^Signed trafficking handoff"),
     "signed creative/placement handoff, prose [~30 variants x2]"),
    ("preliminary_slot_spec", re.compile(r"^Preliminary slot spec"), "superseded creative spec [prose]"),
    ("next_booking_proposal", re.compile(r"^Next booking proposal"), "future booking proposal [prose]"),
    ("updated_ops_approval", re.compile(r"^Updated operations approval"),
     "updated approval; local, non-transferable; carries remaining_capacity=0 [17 rows x2 incl. group]"),
    ("next_release", re.compile(r"^(Next release|Next allocation window)"),
     "future release / next window, effective after cutoff [34+34]"),
    ("provisional_allocation", re.compile(
        r"^(Provisional allocation before review|Provisional clearance|Earlier provisional allocation)"),
     "superseded provisional limit [18+20+34]"),
    ("approval_generic", re.compile(
        r"^(Placement approval for this variant|Current signed spend clearance|Current approved ceiling|"
        r"Approved local backup|Revised placement clearance|Signed Northeast rollout)"),
     "plain approval wording, no numbers [68+68+60+34+20+2]"),
    ("no_capacity_prose", re.compile(r"no remaining eligible appointments"), "prose zero (max_spend_usd=0) [1]"),
    ("creative_prose", re.compile(r"^[A-Z]"),
     "creative / placement prose (assumptions, requirements, withdrawn slots); no limit numbers [~90]"),
]


def classify_reason(reason: str) -> str:
    for tid, rx, _ in REASON_TEMPLATES:
        if rx.search(reason):
            return tid
    return "other"


def parse_limit_reason(reason: str, *, year: int | None = None) -> dict[str, Any]:
    """Parse the numbers that downstream tickets (#9 blocks, #15 test feasibility) need.

    Always returns ``{"template", "raw", ...}``; only reliably parseable keys are
    added (absent key == not stated).  ``year`` is used to resolve month/day
    start dates ("Start February 22"); without it only ``start_date_text`` is set.

    Keys (all optional): ``additional_spend_usd``, ``block_price_usd``,
    ``indivisible`` (bool), ``booking_usd``, ``contribution_per_order_usd``,
    ``approved_for_current`` (False => skip for current decisions),
    ``media_per_arm_usd`` (test: media cost per arm), ``setup_fee_usd`` (one-off,
    0 for "no setup charge"), ``min_per_arm`` (recipients each arm must book),
    ``available_per_arm``, ``per_day_per_arm`` (delivery rate), ``review_days``,
    ``start_date`` / ``start_date_text``, ``options`` (standard/accelerated slots:
    each ``{total_usd, min_per_arm, available_per_arm, per_day_per_arm}``,
    mutually exclusive), ``max_video_seconds``, ``crop_top_pct``,
    ``zero_capacity_language`` (bool, "Availability is local ...").
    """
    out: dict[str, Any] = {"template": classify_reason(reason), "raw": reason}
    t = out["template"]

    m = re.search(r"\$(\d+(?:\.\d+)?) of additional spend", reason)
    if m:
        out["additional_spend_usd"] = _f(m)

    m = re.search(r"booking for the next flight: " + _MONEY + r" total", reason)
    if m:
        out["block_price_usd"] = _f(m)
        out["indivisible"] = True
    elif re.search(r"No partial placement", reason):
        out["indivisible"] = True

    m = re.search(r"full " + _MONEY + r" booking", reason)
    if m:
        out["booking_usd"] = _f(m)
    m = re.search(r"[Cc]ontribution (?:is )?" + _MONEY, reason)
    if m:
        out["contribution_per_order_usd"] = _f(m)
    if re.search(r"Not approved for the current booking|too late to use as an approved quote", reason):
        out["approved_for_current"] = False
    if "Availability is local and cannot be transferred" in reason:
        out["zero_capacity_language"] = True

    m = re.search(r"top (\d+)% of its height", reason)
    if m:
        out["crop_top_pct"] = int(m.group(1))
    m = re.search(r"maximum (\d+)-second video slot", reason)
    if m:
        out["max_video_seconds"] = int(m.group(1))

    if t == "test_slot_options":
        out.update(_parse_slot_options(reason, year))
    elif t == "provisional_accelerated_quote":
        m = re.search(_MONEY + r" and (\d+) available per arm", reason)
        if m:
            out["options"] = {"accelerated": {"total_usd": _f(m), "available_per_arm": int(m.group(2))}}
        out["superseded"] = True
    elif t == "test_slot_clearance":
        out.update(_parse_test_clearance(reason, year))
    return out


def _parse_test_clearance(reason: str, year: int | None) -> dict[str, Any]:
    o: dict[str, Any] = {}
    m = re.search(r"(?:media floor is|Media is) " + _MONEY + r" (?:for each arm|per arm)", reason)
    if m:
        o["media_per_arm_usd"] = _f(m)
    m = re.search(r"setup is " + _MONEY + r" once", reason)
    if m:
        o["setup_fee_usd"] = _f(m)
    elif re.search(r"no setup charge", reason, re.I):
        o["setup_fee_usd"] = 0.0
    m = re.search(r"(?:must book|takes) (\d+) (?:distinct|unique) eligible (?:recipients|people)(?: per arm)?", reason)
    if m:
        o["min_per_arm"] = int(m.group(1))
    m = re.search(r"with (\d+) available per arm", reason)
    if m:
        o["available_per_arm"] = int(m.group(1))
    m = re.search(r"(?:(\d+) assigned per arm per day|assign (\d+) per arm each day)", reason)
    if m:
        o["per_day_per_arm"] = int(m.group(1) or m.group(2))
    m = re.search(r"[Aa]llow " + _N + r" (?:more )?days after delivery", reason)
    if m:
        o["review_days"] = _num(m.group(1))
    # start date: "test slot is January 28" / "begins 2026-12-10"
    m = re.search(r"(?:test slot is|begins|[Ss]tart) ([A-Za-z]+ \d{1,2}|\d{4}-\d{2}-\d{2})", reason)
    if m:
        iso, raw = _month_day(m.group(1), year)
        o["start_date_text"] = raw
        if iso:
            o["start_date"] = iso
    return o


def _parse_slot_options(reason: str, year: int | None) -> dict[str, Any]:
    o: dict[str, Any] = {}
    m = re.search(r"[Ss]tart ([A-Za-z]+ \d{1,2})", reason)
    if m:
        iso, raw = _month_day(m.group(1), year)
        o["start_date_text"] = raw
        if iso:
            o["start_date"] = iso
    m = re.search(r"allow " + _N + r" more days after delivery", reason)
    if m:
        o["review_days"] = _num(m.group(1))
    opts: dict[str, dict[str, float | int]] = {}
    m = re.search(r"Standard costs " + _MONEY + r" total, needs (\d+) assigned users per arm, has (\d+) available "
                  r"per arm in total, and delivers (\d+) per arm per day", reason)
    if m:
        opts["standard"] = {"total_usd": _f(m), "min_per_arm": int(m.group(2)),
                            "available_per_arm": int(m.group(3)), "per_day_per_arm": int(m.group(4))}
    m = re.search(r"Accelerated costs " + _MONEY + r" total, needs (\d+) per arm, can deliver (\d+) per arm per day, "
                  r"and has (\d+) approved unique users per arm", reason)
    if m:
        opts["accelerated"] = {"total_usd": _f(m), "min_per_arm": int(m.group(2)),
                               "per_day_per_arm": int(m.group(3)), "available_per_arm": int(m.group(4))}
    if opts:
        o["options"] = opts
        o["mutually_exclusive"] = "mutually exclusive" in reason
    return o


def parse_limit_row(row: AdLimit) -> dict[str, Any]:
    """:func:`parse_limit_reason` with the year taken from the row's ``effective_on``."""
    p = parse_limit_reason(row.reason, year=int(row.effective_on[:4]))
    p["limit_id"] = row.limit_id
    return p


# --------------------------------------------------------------------------
# effective limit resolution
# --------------------------------------------------------------------------


def _row_order(r: AdLimit) -> tuple[str, str, str]:
    num = re.search(r"(\d+)$", r.limit_id)
    return (r.effective_on, r.reported_on, f"{int(num.group(1)):09d}" if num else r.limit_id)


def is_usable(row: AdLimit, as_of: str) -> bool:
    if row.effective_on > as_of or row.reported_on > as_of:
        return False
    return parse_limit_reason(row.reason).get("approved_for_current", True)


def resolve_effective_limits(rows: Iterable[AdLimit], as_of: str) -> dict[tuple[str, str], AdLimit]:
    """Latest usable row per ``(scope_id, ad_id)`` (see module docstring)."""
    best: dict[tuple[str, str], AdLimit] = {}
    for r in rows:
        if not is_usable(r, as_of):
            continue
        k = (r.scope_id, r.ad_id)
        if k not in best or _row_order(r) > _row_order(best[k]):
            best[k] = r
    return best


def row_cap_usd(row: AdLimit) -> float | None:
    """Dollar cap of one row: 0 if ``remaining_capacity == 0``; else ``max_spend_usd`` (None = no ad cap)."""
    if row.remaining_capacity == 0:
        return 0.0
    return row.max_spend_usd


# --------------------------------------------------------------------------
# capacity model
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CapSource:
    """Citation handle for one cap: ``source_id`` is a ``limit_id``, ``scope_id`` or ``case_id``."""

    kind: str  # ad_limit | scope | scope_ineligible | question_shared_cap | closed_market
    source_id: str
    amount: float | None
    detail: str = ""


@dataclass(slots=True)
class Pool:
    """A dollar pool shared by every placement it covers. ``amount None`` = unlimited."""

    pool_id: str
    source: CapSource
    amount: float | None
    scopes: frozenset[str]
    ads: frozenset[str] | None = None  # None = every ad
    consumed: float = 0.0

    @property
    def remaining(self) -> float | None:
        return None if self.amount is None else max(self.amount - self.consumed, 0.0)

    def covers(self, scope_id: str, ad_id: str) -> bool:
        return scope_id in self.scopes and (self.ads is None or ad_id in self.ads)


@dataclass(slots=True)
class CapacityModel:
    """Dollar capacity per placement ``(scope_id, ad_id)`` at ``as_of``.

    Every pool that covers a placement must have room: ``available`` is the
    minimum remaining over pools (``None`` = unconstrained).  Pools: one per
    effective ad limit (placement-private), one per scope (shared by all ads in
    the scope; amount 0 when the scope is ineligible), one per closed market /
    question-stated shared cap.
    """

    case_id: str
    as_of: str
    pools: list[Pool] = field(default_factory=list)
    effective_limits: dict[tuple[str, str], AdLimit] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    closed_market_scopes: dict[str, list[str]] = field(default_factory=dict)

    # -- queries ---------------------------------------------------------
    def pools_for(self, scope_id: str, ad_id: str) -> list[Pool]:
        return [p for p in self.pools if p.covers(scope_id, ad_id)]

    def cap_for(self, scope_id: str, ad_id: str) -> float | None:
        """Static cap of the placement with nothing consumed (min over covering pools)."""
        amts = [p.amount for p in self.pools_for(scope_id, ad_id) if p.amount is not None]
        return min(amts) if amts else None

    def available(self, scope_id: str, ad_id: str) -> float | None:
        """Room left right now (min of pool remainders); ``None`` = unconstrained."""
        rem = [p.remaining for p in self.pools_for(scope_id, ad_id) if p.remaining is not None]
        return min(rem) if rem else None

    def binding_sources(self, scope_id: str, ad_id: str) -> list[CapSource]:
        """Sources of the pools that currently limit the placement (remaining == available),
        or all finite sources when nothing is consumed; use for evidence citations."""
        av = self.available(scope_id, ad_id)
        return [p.source for p in self.pools_for(scope_id, ad_id)
                if p.remaining is not None and av is not None and p.remaining <= av + EPS]

    def sources(self, scope_id: str, ad_id: str) -> list[CapSource]:
        """All finite cap sources covering the placement (for citing every cap considered)."""
        return [p.source for p in self.pools_for(scope_id, ad_id) if p.amount is not None]

    def effective_limit(self, scope_id: str, ad_id: str) -> AdLimit | None:
        return self.effective_limits.get((scope_id, ad_id))

    def fundable(self, scope_id: str, ad_id: str) -> bool:
        av = self.available(scope_id, ad_id)
        return av is None or av > EPS

    # -- mutation ----------------------------------------------------------
    def consume(self, scope_id: str, ad_id: str, amount: float) -> None:
        """Consume ``amount`` from every covering pool; ValueError if it would overdraw."""
        if amount < -EPS:
            raise ValueError("amount must be >= 0")
        av = self.available(scope_id, ad_id)
        if av is not None and amount > av + EPS:
            raise ValueError(f"{scope_id}/{ad_id}: {amount} exceeds available {av}")
        for p in self.pools_for(scope_id, ad_id):
            p.consumed += amount

    def clone(self) -> "CapacityModel":
        return CapacityModel(
            self.case_id, self.as_of,
            [Pool(p.pool_id, p.source, p.amount, p.scopes, p.ads, p.consumed) for p in self.pools],
            self.effective_limits, list(self.notes), dict(self.closed_market_scopes),
        )

    def describe(self) -> list[dict[str, Any]]:
        return [{"pool": p.pool_id, "kind": p.source.kind, "source_id": p.source.source_id,
                 "amount": p.amount, "consumed": p.consumed, "detail": p.source.detail,
                 "scopes": sorted(p.scopes), "ads": None if p.ads is None else sorted(p.ads)} for p in self.pools]


def _norm(s: str | None) -> str:
    return (s or "").strip().lower()


def _in_market(scope: Scope, market: str) -> bool:
    m = _norm(market)
    return m in {_norm(scope.region), _norm(scope.country)}


def _shared_cap_in_force(constraints: Any, as_of: str) -> tuple[float | None, str | None]:
    """Latest question-stated shared cap with effective_on <= as_of (history first)."""
    hist = list(getattr(constraints, "shared_cap_history", None) or [])
    ok = sorted((h for h in hist if h.get("effective_on", "") <= as_of), key=lambda h: h["effective_on"])
    if ok:
        return float(ok[-1]["cap_usd"]), ok[-1]["effective_on"]
    if hist:  # history exists but nothing effective yet -> no cap in force
        return None, None
    cap = getattr(constraints, "shared_cap_usd", None)
    return (None if cap is None else float(cap)), getattr(constraints, "shared_cap_effective_on", None)


def build_capacity(store: DataStore, request: Request | Mapping[str, Any] | str, constraints: Any = None,
                   as_of: str | None = None, apply_closed_markets: bool = False) -> CapacityModel:
    """Build the :class:`CapacityModel` for one request.

    ``request`` may be a ``Request``, a mapping with ``case_id``/``as_of`` or a
    bare case id (then ``as_of`` is required).  Pools are defined over
    scope-id x ad-id sets, so any ``(scope_id, ad_id)`` can be queried.

    Closed markets: ``constraints.closed_markets`` is recorded in
    ``model.closed_market_scopes`` (market -> scope ids) but only turned into
    zero pools when ``apply_closed_markets=True``.  In the data the closure is
    already encoded (closed scopes carry ``max_spend_usd=0`` in case_04/19/23),
    and the phrase is also used for a *single dealer/ad* closing (case_35: "the
    cheaper West Midlands dealer has stopped taking appointments" -- the market
    is still funded via the other ad's limit), so a blanket market zero would
    be wrong by default.
    """
    if isinstance(request, str):
        case_id = request
    elif isinstance(request, Mapping):
        case_id, as_of = request["case_id"], as_of or request.get("as_of")
    else:
        case_id, as_of = request.case_id, as_of or request.as_of
    if not as_of:
        raise ValueError("as_of is required")

    scopes = store.scopes(case_id)
    rows = store.ad_limits([s.scope_id for s in scopes])
    eff = resolve_effective_limits(rows, as_of)

    model = CapacityModel(case_id, as_of, effective_limits=eff)

    # scope pools (shared across all ads of the scope)
    for s in scopes:
        covered = frozenset({s.scope_id})
        if s.eligible is False:
            model.pools.append(Pool(f"scope:{s.scope_id}", CapSource("scope_ineligible", s.scope_id, 0.0, "scope not eligible"),
                                    0.0, covered))
        elif s.max_spend_usd is not None:
            model.pools.append(Pool(f"scope:{s.scope_id}", CapSource("scope", s.scope_id, s.max_spend_usd, "scope max_spend_usd"),
                                    float(s.max_spend_usd), covered))

    # ad-limit pools (private to the placement)
    for (scope_id, ad_id), row in sorted(eff.items()):
        cap = row_cap_usd(row)
        if cap is None:
            continue
        detail = f"remaining_capacity={row.remaining_capacity}" if row.remaining_capacity is not None else "max_spend_usd"
        model.pools.append(Pool(f"ad_limit:{row.limit_id}", CapSource("ad_limit", row.limit_id, cap, detail),
                                float(cap), frozenset({scope_id}), frozenset({ad_id})))

    if constraints is not None:
        # closed markets -> zero pools
        for mk in getattr(constraints, "closed_markets", []) or []:
            covered = frozenset(s.scope_id for s in scopes if _in_market(s, mk))
            if covered:
                model.closed_market_scopes[mk] = sorted(covered)
                if apply_closed_markets:
                    model.pools.append(Pool(f"closed:{_norm(mk)}",
                                            CapSource("closed_market", case_id, 0.0, f"{mk} closed"), 0.0, covered))
            else:
                model.notes.append(f"closed market {mk!r} matches no scope")
        # question-stated shared cap across several ads
        cap, eff_on = _shared_cap_in_force(constraints, as_of)
        sh_ads = list(getattr(constraints, "shared_cap_ads", []) or [])
        if cap is not None and sh_ads:
            sc_id = getattr(constraints, "shared_cap_scope", None)
            mk = getattr(constraints, "shared_cap_market", None)
            sel = [s for s in scopes if (sc_id is None or s.scope_id == sc_id) and (mk is None or _in_market(s, mk))]
            covered = frozenset(s.scope_id for s in sel)
            model.pools.append(Pool("question_shared_cap",
                                    CapSource("question_shared_cap", case_id, cap, f"effective_on={eff_on}; ads={','.join(sh_ads)}"),
                                    cap, covered, frozenset(sh_ads)))
        elif sh_ads and cap is None:
            model.notes.append("shared cap stated but none in force at as_of")
    return model
