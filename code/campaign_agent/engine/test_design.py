"""Proposed-test feasibility and templated test design (issue #15).

``comparisons_json`` entries with ``status='proposed'``: what a client could A/B test
next, what it would cost, whether it fits the budget left after today's rollout and
whether its result can be read by a stated date.  Everything numeric/feasibility is
deterministic; the arms / varied / held_fixed / decision_rule texts are templated
(the LLM stage may later rewrite the prose, never the numbers).

Pricing sources (survey of the 537 requests; see also ``limits.REASON_TEMPLATES``)
-----------------------------------------------------------------------------------
* **Question** (``constraints.per_arm_media_usd`` / ``setup_fee_usd``): case_636/637 and
  the 14 ``rollout_then_test_slot`` requests ("at least $24 of media per arm", "plus a
  one-time $6 setup fee").  Price only, no timing -> never a deadline verdict.
* **ad_limits reason rows**, templates ``test_slot_clearance`` (one slot: media per arm,
  setup once, ``min_per_arm`` recipients, ``available_per_arm``, ``per_day_per_arm``,
  ``review_days``, start date -- IKEA ad-limit_10/13, Cadbury ad-limit_22/25) and
  ``test_slot_options`` (Postman ad-limit_698/701: *standard* vs *accelerated*, each with a
  fixed all-in ``total_usd`` for both arms, mutually exclusive).  These rows are
  placed by the data generator on scopes that are not always the rollout scope and are
  *not* the placement's effective limit row (``resolve_effective_limits`` may pick a
  later plain row), so test rows are collected separately here.  Never used:
  ``provisional_accelerated_quote`` (superseded), ``roster_refresh_future`` (too late for
  the cutoff), any row with ``effective_on`` or ``reported_on`` after ``as_of``.
* Where both exist, the signed quote wins (per field) when the question says the price comes
  from a signed/approved quote or does not state the field; otherwise the question's field wins.
  Timing always comes from the row.

Deadline convention (verified against the data)
-----------------------------------------------
``result_ready_on = start + ceil(min_per_arm / per_day_per_arm) days + review_days`` (start is
"day zero", stated in the rows) and the result fits iff ``result_ready_on <= result_deadline``
(**inclusive**).  Evidence: IKEA ad-limit_10 Jan 28 + ceil(15/18)=1 + 2 = Jan 31 vs the
"report by January 31" deadline (case_50/88) is designed to fit exactly; Cadbury London
Dec 10 + ceil(19/21)=1 + 2 = Dec 13 fits the Dec 13 review (case_138) while the same slot
starting Dec 11 (case_426) lands on Dec 14 and misses it; Postman Feb 22: standard
ceil(24/12)=2 + 2 = Feb 26 misses Feb 25, accelerated ceil(16/16)=1 + 2 = Feb 25 fits exactly
(case_433; in case_459 the accelerated option has only 13 < 16 approved users, so nothing fits).
A stated option is only feasible when ``available_per_arm >= min_per_arm``.

``decision_deadline`` (a request column, always filled) is the date the *allocation* is due and
is never a test-result date; only ``constraints.result_deadline`` is.

Not applicable data: ``constraints.recipients_per_arm`` / ``daily_capacity`` / ``review_days``
(question-stated timing) never occur in the data; supported with ``start = as_of`` as fallback.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from campaign_agent.data import AdLimit, DataStore, Request, Scope

from .limits import is_usable, parse_limit_row

EPS = 1e-9

#: ad_limits templates that carry a usable test quote.
TEST_QUOTE_TEMPLATES = ("test_slot_clearance", "test_slot_options")

OPTION_ORDER = ("standard", "accelerated")


# --------------------------------------------------------------------------
# pure feasibility arithmetic
# --------------------------------------------------------------------------
def _num(x: float | int) -> int | float:
    """int when whole (sample shape), else a rounded float."""
    f = round(float(x), 2)
    return int(f) if abs(f - round(f)) < 1e-9 else f


def delivery_days(min_per_arm: int, per_day_per_arm: int) -> int:
    """Full delivery days needed to book ``min_per_arm`` recipients at ``per_day_per_arm``."""
    if per_day_per_arm <= 0:
        raise ValueError("per_day_per_arm must be positive")
    return max(math.ceil(min_per_arm / per_day_per_arm), 0)


def result_ready_on(start_date: str, delivery: int, review: int) -> str:
    """ISO date the result is readable: start (day zero) + delivery days + review days."""
    return (date.fromisoformat(start_date) + timedelta(days=delivery + review)).isoformat()


def estimate_test_cost(arms: int, media_per_arm_usd: float, setup_fee_usd: float = 0.0) -> int | float:
    """``arms x media per arm + one-time fees``."""
    return _num(arms * media_per_arm_usd + setup_fee_usd)


# --------------------------------------------------------------------------
# quote model
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SlotOption:
    """One bookable slot.  ``total_usd`` is a fixed all-in price (both arms), else ``None``."""

    name: str | None  # "standard" | "accelerated" | None (single slot)
    total_usd: float | None = None
    min_per_arm: int | None = None
    available_per_arm: int | None = None
    per_day_per_arm: int | None = None


@dataclass(slots=True)
class TestQuote:
    __test__ = False  # not a pytest class

    arms: int
    media_per_arm_usd: float | None
    setup_fee_usd: float
    options: list[SlotOption]
    review_days: int | None
    start_date: str | None
    price_source: str  # question | ad_limit | question+ad_limit
    limit_id: str | None = None
    scope_id: str | None = None
    ad_id: str | None = None
    mutually_exclusive: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def source_ids(self) -> tuple[str, ...]:
        return (self.limit_id,) if self.limit_id else ()


@dataclass(frozen=True, slots=True)
class OptionEvaluation:
    option: str | None
    estimated_cost_usd: int | float
    fits_budget: bool
    min_per_arm: int | None = None
    available_per_arm: int | None = None
    per_day_per_arm: int | None = None
    enough_recipients: bool | None = None  # available_per_arm >= min_per_arm (None = unknown)
    delivery_days: int | None = None
    review_days: int | None = None
    start_date: str | None = None
    result_ready_on: str | None = None
    fits_deadline: bool | None = None  # None = no deadline given or timing unknown
    fully_fits: bool = False  # recipients ok, budget ok, deadline ok (or not asked)

    @property
    def timing_known(self) -> bool:
        return self.result_ready_on is not None


@dataclass(slots=True)
class TestFeasibility:
    __test__ = False

    quote: TestQuote
    available_for_test_usd: int | float
    result_deadline: str | None
    evaluations: list[OptionEvaluation]
    chosen: OptionEvaluation
    reason: str

    def fields(self) -> dict[str, Any]:
        """Feasibility keys for a ``comparisons_json`` entry (no ``None`` values)."""
        c = self.chosen
        out: dict[str, Any] = {
            "estimated_cost_usd": c.estimated_cost_usd,
            "available_for_test_usd": self.available_for_test_usd,
            "fits_budget": c.fits_budget,
        }
        if c.option is not None:
            out["option"] = c.option
        if c.timing_known:
            out.update(
                {
                    "start_date": c.start_date,
                    "min_per_arm": c.min_per_arm,
                    "per_day_per_arm": c.per_day_per_arm,
                    "delivery_days": c.delivery_days,
                    "review_days": c.review_days,
                    "result_ready_on": c.result_ready_on,
                }
            )
            if c.available_per_arm is not None:
                out["available_per_arm"] = c.available_per_arm
        if self.result_deadline is not None and c.fits_deadline is not None:
            out["result_deadline"] = self.result_deadline
            out["fits_deadline"] = c.fits_deadline
        if c.timing_known or len(self.evaluations) > 1:
            out["feasibility_note"] = self.reason
        return out


# --------------------------------------------------------------------------
# finding the quote
# --------------------------------------------------------------------------
def _norm(s: str | None) -> str:
    return (s or "").strip().lower()


_TEST_MARKET_RE = re.compile(
    r"(?:test slot|experiment|test|trial|slot) in ([A-Z][\w’'.–-]*(?: [A-Z][\w’'.–-]*)*)"
    r"|price the ([A-Z][\w’'.–-]*(?: [A-Z][\w’'.–-]*)*?) (?:video )?(?:experiment|test)"
)


def _test_market(question: str) -> str | None:
    """Market the test slot is in (``separate test slot in Los Angeles``), when stated."""
    m = _TEST_MARKET_RE.search(question)
    return (m.group(1) or m.group(2)) if m else None


def _scope_in_market(s: Scope, market: str | None) -> bool:
    return bool(market) and _norm(market) in {_norm(s.region), _norm(s.country)}


def _option_from_parsed(parsed: dict[str, Any]) -> tuple[list[SlotOption], bool]:
    opts = parsed.get("options") or {}
    out: list[SlotOption] = []
    for name in OPTION_ORDER:
        o = opts.get(name)
        if not o:
            continue
        out.append(SlotOption(name, o.get("total_usd"), o.get("min_per_arm"), o.get("available_per_arm"),
                              o.get("per_day_per_arm")))
    return out, bool(parsed.get("mutually_exclusive"))


def _usable_test_rows(store: DataStore, request: Request) -> list[tuple[AdLimit, dict[str, Any]]]:
    """Latest usable test-quote row per ``(scope, ad)`` at ``as_of`` (superseded / future ones dropped)."""
    rows = store.ad_limits([s.scope_id for s in store.scopes(request.case_id)])
    best: dict[tuple[str, str], tuple[AdLimit, dict[str, Any]]] = {}
    for r in rows:
        if not is_usable(r, request.as_of):
            continue
        parsed = parse_limit_row(r)
        if parsed["template"] not in TEST_QUOTE_TEMPLATES or parsed.get("superseded"):
            continue
        k = (r.scope_id, r.ad_id)
        if k not in best or (r.effective_on, r.reported_on, r.limit_id) > (
            best[k][0].effective_on, best[k][0].reported_on, best[k][0].limit_id
        ):
            best[k] = (r, parsed)
    return [best[k] for k in sorted(best)]


def find_test_quote(store: DataStore, request: Request, constraints: Any) -> TestQuote | None:
    """Test price (+timing) for the request, ``None`` when neither question nor data price a test."""
    rows = _usable_test_rows(store, request)
    row: tuple[AdLimit, dict[str, Any]] | None = None
    if rows:
        market = _test_market(request.question)
        scopes = {s.scope_id: s for s in store.scopes(request.case_id)}
        cond_ad = (getattr(constraints, "conditional_followup", None) or {}).get("ad_id")
        named = set(getattr(constraints, "named_ads", []) or [])

        def rank(item: tuple[AdLimit, dict[str, Any]]) -> tuple[int, int, str, str]:
            r = item[0]
            return (0 if _scope_in_market(scopes[r.scope_id], market) else 1,
                    0 if r.ad_id in ({cond_ad} | named) else 1, r.scope_id, r.ad_id)

        row = min(rows, key=rank)

    q_media = getattr(constraints, "per_arm_media_usd", None)
    q_setup = getattr(constraints, "setup_fee_usd", None)
    q_arms = getattr(constraints, "test_arms", None)
    signed = bool(getattr(constraints, "price_from_signed_quote", False))
    if row is None and q_media is None:
        return None

    notes: list[str] = []
    options: list[SlotOption] = []
    mutually_exclusive = False
    media, setup = q_media, q_setup
    review = getattr(constraints, "review_days", None)
    start: str | None = None
    r_min = getattr(constraints, "recipients_per_arm", None)
    r_day = getattr(constraints, "daily_capacity", None)
    limit_id = scope_id = ad_id = None
    source = "question"
    if row is not None:
        r, p = row
        limit_id, scope_id, ad_id = r.limit_id, r.scope_id, r.ad_id
        options, mutually_exclusive = _option_from_parsed(p)
        row_media, row_setup = p.get("media_per_arm_usd"), p.get("setup_fee_usd")
        # signed quote wins per field when the question says so or does not state the field
        if row_media is not None and (q_media is None or signed):
            media = row_media
        if row_setup is not None and (q_setup is None or signed):
            setup = row_setup
        if not options and any(p.get(k) is not None for k in ("min_per_arm", "per_day_per_arm", "available_per_arm")):
            options = [SlotOption(None, None, p.get("min_per_arm"), p.get("available_per_arm"), p.get("per_day_per_arm"))]
        review = p.get("review_days", review)
        start = p.get("start_date")
        source = "ad_limit" if q_media is None and q_setup is None else "question+ad_limit"
        if start is None and p.get("start_date_text"):
            notes.append(f"start date {p['start_date_text']!r} could not be resolved to a year")
    elif r_min is not None and r_day:
        options = [SlotOption(None, None, r_min, None, r_day)]
        start = request.as_of
        notes.append("start date not stated: assumed as_of")
    if not options:
        options = [SlotOption(None)]
    if all(o.total_usd is None for o in options) and media is None:
        return None
    return TestQuote(
        arms=q_arms or 2, media_per_arm_usd=media, setup_fee_usd=float(setup or 0.0), options=options,
        review_days=review, start_date=start, price_source=source, limit_id=limit_id, scope_id=scope_id,
        ad_id=ad_id, mutually_exclusive=mutually_exclusive, notes=notes,
    )


# --------------------------------------------------------------------------
# feasibility
# --------------------------------------------------------------------------
def _evaluate(opt: SlotOption, quote: TestQuote, available: float, deadline: str | None) -> OptionEvaluation:
    if opt.total_usd is not None:
        cost = _num(opt.total_usd)
    else:
        cost = estimate_test_cost(quote.arms, quote.media_per_arm_usd or 0.0, quote.setup_fee_usd)
    fits_budget = cost <= available + EPS
    enough = None
    if opt.min_per_arm is not None and opt.available_per_arm is not None:
        enough = opt.available_per_arm >= opt.min_per_arm
    days = ready = fits_deadline = None
    review = quote.review_days
    if opt.min_per_arm is not None and opt.per_day_per_arm and review is not None and quote.start_date:
        days = delivery_days(opt.min_per_arm, opt.per_day_per_arm)
        ready = result_ready_on(quote.start_date, days, review)
    if deadline is not None and ready is not None:
        fits_deadline = ready <= deadline and enough is not False
    fully = fits_budget and enough is not False and (deadline is None or fits_deadline is True)
    return OptionEvaluation(
        option=opt.name, estimated_cost_usd=cost, fits_budget=fits_budget, min_per_arm=opt.min_per_arm,
        available_per_arm=opt.available_per_arm, per_day_per_arm=opt.per_day_per_arm, enough_recipients=enough,
        delivery_days=days, review_days=review if ready else None, start_date=quote.start_date if ready else None,
        result_ready_on=ready, fits_deadline=fits_deadline, fully_fits=fully,
    )


def _why(ev: OptionEvaluation, available: float, deadline: str | None) -> str:
    bits = [f"{ev.option + ' option ' if ev.option else ''}costs ${ev.estimated_cost_usd:g} against ${available:g} left after rollout "
            f"({'fits' if ev.fits_budget else 'does not fit'})"]
    if ev.enough_recipients is False:
        bits.append(f"only {ev.available_per_arm} approved recipients per arm for the {ev.min_per_arm} needed")
    if ev.result_ready_on:
        bits.append(f"{ev.start_date} + {ev.delivery_days} delivery day(s) + {ev.review_days} review day(s) "
                    f"= result on {ev.result_ready_on}")
        if deadline is not None:
            bits.append(f"{'meets' if ev.fits_deadline else 'misses'} the {deadline} deadline")
    return "; ".join(bits)


def evaluate_options(quote: TestQuote, available_usd: float, result_deadline: str | None = None,
                     prefer_larger_sample: bool = False) -> TestFeasibility:
    """Evaluate every option and choose one.

    Chosen = among options that fully fit (enough approved recipients, cost <= ``available_usd``,
    result by the deadline when one is given) the cheapest (the largest sample if
    ``prefer_larger_sample``; ties -> earlier result, standard first).  If none fits, the
    closest one (enough recipients, then within budget, then earliest result) is reported with
    its failing flags.
    """
    evs = [_evaluate(o, quote, available_usd, result_deadline) for o in quote.options]
    ok = [e for e in evs if e.fully_fits]
    if ok:
        key = (lambda e: (-(e.min_per_arm or 0), e.estimated_cost_usd, e.result_ready_on or "")) \
            if prefer_larger_sample else (lambda e: (e.estimated_cost_usd, e.result_ready_on or "", -(e.min_per_arm or 0)))
        chosen = min(ok, key=key)
        why = "chosen: " + _why(chosen, available_usd, result_deadline)
        if len(evs) > 1:
            others = [f"{e.option}: {_why(e, available_usd, result_deadline)}" for e in evs if e is not chosen]
            why += (" (cheapest option that fits)" if not prefer_larger_sample else " (largest fitting sample)")
            if others:
                why += "; alternative(s) - " + " | ".join(others)
    else:
        chosen = min(evs, key=lambda e: (e.enough_recipients is False, not e.fits_budget, e.result_ready_on or "9999",
                                         e.estimated_cost_usd))
        why = "no option fully fits; closest: " + _why(chosen, available_usd, result_deadline)
        others = [f"{e.option}: {_why(e, available_usd, result_deadline)}" for e in evs if e is not chosen]
        if others:
            why += "; alternative(s) - " + " | ".join(others)
    return TestFeasibility(quote, _num(available_usd), result_deadline, evs, chosen, why)


def assess_feasibility(store: DataStore, request: Request, constraints: Any, plan: Any,
                       quote: TestQuote | None = None) -> TestFeasibility | None:
    """Cost / budget / deadline verdict for the test priced by the request, ``None`` if unpriced.

    ``available_for_test_usd`` is ``plan.unallocated_budget_usd`` (budget minus the rollout
    allocations); the test cost never feeds back into it.
    """
    quote = quote or find_test_quote(store, request, constraints)
    if quote is None:
        return None
    larger = bool(re.search(r"\blarger(?:st)? (?:feasible )?(?:sample|slot)|\blargest feasible slot",
                            request.question, re.I))
    return evaluate_options(quote, float(plan.unallocated_budget_usd), getattr(constraints, "result_deadline", None),
                            prefer_larger_sample=larger)


# --------------------------------------------------------------------------
# when to propose
# --------------------------------------------------------------------------
_TEST_WORD = re.compile(r"\b(?:test|tests|experiment|a/b|comparison)\b", re.I)
_EXTRA_ASK = re.compile(r"testable sentence|would justify switching|revise the comparison|specify any rerun", re.I)
_FOLLOWUP_SLOT = re.compile(r"(?:reserve|book|fund)\s+the\s+[\w ]{0,30}follow-up", re.I)
_PRICED_ARCHETYPES = ("priced_test", "test_deadline_check", "rollout_then_test_slot")


def _pair_for(pairs: list[Any], ad_id: str) -> list[Any]:
    return [p for p in pairs if p.ad_id == ad_id]


def proposal_triggers(request: Request, constraints: Any, pairs: list[Any], has_quote: bool = False
                  ) -> tuple[list[str], str | None]:
    """``(reasons to propose, reason for skipping)``; reasons empty -> no proposal.

    Conditional follow-ups ("only if the current cohort has a settled count of zero") are
    decided by the condition alone: proposed iff the named ad's pooled settled count is 0
    (pending / unavailable counts are *not* zero).  Otherwise a proposal needs the request to
    call for a test (``asks_for_test``, a priced/deadline test, a draft test, a completed-test
    follow-up, "testable sentence" wording).  Samples show that a pending secondary alone does
    not call for one.
    """
    arch = set(getattr(constraints, "archetypes", []) or [])
    cond = getattr(constraints, "conditional_followup", None)
    if cond:
        ad = cond["ad_id"]
        ps = _pair_for(pairs, ad)
        counts = [p.qualifying_outcomes for p in ps]
        if ps and all(c == 0 for c in counts):
            return ["conditional_followup"], None
        why = (f"conditional follow-up for {ad}: settled count is "
               f"{'pending/unavailable' if any(c is None for c in counts) else sorted(set(counts))}, not zero")
        return [], why
    reasons: list[str] = []
    q = request.question
    if getattr(constraints, "draft_test_question", None) or getattr(constraints, "draft_test_status", None):
        reasons.append("draft_test")
    if "completed_ab_followup_test" in arch:
        reasons.append("completed_ab_followup_test")
    if arch & set(_PRICED_ARCHETYPES) and (
        _TEST_WORD.search(q) or has_quote or getattr(constraints, "result_deadline", None)
    ):
        reasons.append("priced_or_deadline_test")
    if getattr(constraints, "asks_for_test", False) and not (
        _FOLLOWUP_SLOT.search(q) and not _TEST_WORD.search(_FOLLOWUP_SLOT.sub("", q))
    ):
        reasons.append("asks_for_test")
    if _EXTRA_ASK.search(q):
        reasons.append("test_wording")
    return reasons, (None if reasons else "request does not call for a test")


# --------------------------------------------------------------------------
# templated design
# --------------------------------------------------------------------------
# (regex on the lower-cased question / draft question, varied element, arm-B phrase, touches)
# ``touches`` = what the edit changes: copy | media | cue (used to drop it from held_fixed)
_SUBJECTS: list[tuple[str, str, str, str]] = [
    (r"verification|expected-output", "wording of the verification instruction", "the expected-output check spelled out", "copy"),
    (r"opening shot|opening scene|first seconds|first-flavor shot|first flavor shot", "opening shot", "a revised opening shot", "media"),
    (r"poster instructions|earlier prompt|prompt earlier|booth cut", "position of the poster instruction", "the poster instruction earlier in the cut", "media"),
    (r"single-cup|cup count|framing claim|number of cups", "number of cups shown", "the cup count changed on its own", "media"),
    (r"size (?:message|cue)", "size cue", "the size cue shown earlier", "copy"),
    (r"product crop|larger product", "product crop", "a larger product crop", "media"),
    (r"cost-ownership|cost ownership", "offer example", "a concrete cost-ownership example", "copy"),
    (r"compatibility", "lead message", "compatibility check shown first", "copy"),
    (r"booking cue", "booking cue", "a clearer booking cue", "copy"),
    (r"model[- ]check", "opening", "the eligible-model check surfaced first", "copy"),
    (r"delivery (?:line|message)|free delivery", "delivery message", "the approved delivery message", "copy"),
    (r"pin-code|pin code", "eligibility line", "PIN-code eligibility stated", "copy"),
    (r"opening line|opening[- ]copy|first line|opening-line|new opening|opening sentence", "opening line", "a revised opening line", "copy"),
    (r"text-only|text only", "media format", "a text-only version", "media"),
    (r"qualify them earlier|fewer than four", "qualification message", "the earlier-qualification message", "copy"),
    (r"audience-message|audience message", "audience message", "an audience-specific message", "copy"),
    (r"starter-test|starter test", "instruction", "a starter-test instruction", "copy"),
    (r"wording", "wording", "revised wording", "copy"),
    (r"caption", "caption", "a revised caption", "copy"),
    (r"\bcta\b|call to action", "CTA", "a revised CTA", "CTA"),
    (r"opening", "opening", "a revised opening", "media"),
]


_HOLD_SENTENCE = re.compile(r"[^.?!]*\b(?:keep|preserve|fixed|unchanged|retain)\b[^.?!]*[.?!]?", re.I)


def _subject(text: str, strip_held: bool = False) -> tuple[str, str, str] | None:
    """Element under test named in ``text``; ``strip_held`` drops "keep/preserve ..." sentences first."""
    t = (_HOLD_SENTENCE.sub(" ", text) if strip_held else text).lower()
    for rx, element, arm_b, touches in _SUBJECTS:
        if re.search(rx, t):
            return element, arm_b, touches
    return None


def _clean(s: str) -> str:
    return s.strip().strip("‘’'“”\"").strip()


def _words(snake: str) -> str:
    return snake.replace("_", " ")


_OP_PHRASE = {"<=": "stays at or below", "<": "stays below", ">=": "stays at or above", ">": "stays above"}


def _fmt_pct(x: float) -> str:
    return f"{x:g}%"


def decision_rule(request: Request, arm_a: str, arm_b: str) -> str:
    """``Switch to <B> if it <improves primary> and <secondary> <op> <limit>% after both arms settle ...``"""
    outcome = _words(request.success_event)
    if request.objective == "cost_per_outcome":
        primary = f"lowers cost per {outcome}"
    elif request.objective == "net_value":
        primary = f"raises net value per {outcome}"
    else:
        primary = f"raises confirmed {outcome}s at equal spend"
    op = _OP_PHRASE.get(request.secondary_operator, "meets the limit of")
    sec = f"{_words(request.secondary_metric)} {op} {_fmt_pct(request.secondary_limit_pct)}"
    return f"Switch to {arm_b} if it {primary} and {sec} after both arms settle. Otherwise keep {arm_a}."


_FIXED_LIST_RE = re.compile(r"Keep the currently approved ([\w ,]+?) fixed", re.I)


def _market_label(scope: Scope | None) -> str | None:
    if scope is None:
        return None
    return scope.region or scope.country


@dataclass(slots=True)
class TestProposal:
    __test__ = False

    entry: dict[str, Any]  # comparisons_json entry (without source_ids)
    source_ids: tuple[str, ...]
    triggers: list[str]
    feasibility: TestFeasibility | None = None
    notes: list[str] = field(default_factory=list)
    ad_id: str | None = None
    scope_id: str | None = None

    def to_json(self, internal: bool = True) -> dict[str, Any]:
        d = dict(self.entry)
        if internal:
            d["source_ids"] = list(self.source_ids)
        return d


def _pick_base(store: DataStore, request: Request, constraints: Any, plan: Any, pairs: list[Any],
               quote: TestQuote | None) -> tuple[str | None, Scope | None]:
    """Ad (and scope) the test is built around."""
    scopes = {s.scope_id: s for s in store.scopes(request.case_id)}
    cond = getattr(constraints, "conditional_followup", None)
    if cond:
        ps = _pair_for(pairs, cond["ad_id"])
        return cond["ad_id"], scopes.get(ps[0].scope_id) if ps else None
    if quote and quote.ad_id:
        return quote.ad_id, scopes.get(quote.scope_id)
    market = _test_market(request.question)
    allocs = list(plan.allocations)
    if market:
        in_m = [a for a in allocs if _scope_in_market(scopes.get(a.scope_id), market)]
        if in_m:
            allocs = in_m
    if allocs:
        a = allocs[0]
        return a.ad_id, scopes.get(a.scope_id)
    ranked = [p for p in pairs if p.primary.value is not None]
    if ranked:
        p = min(ranked, key=lambda p: (p.primary.value, p.ad_id)) if request.objective == "cost_per_outcome" \
            else max(ranked, key=lambda p: (p.primary.value, p.ad_id))
        return p.ad_id, scopes.get(p.scope_id)
    return None, None


def _completed_hint(store: DataStore, request: Request) -> tuple[list[str], str | None]:
    """``(varied of the completed comparison, assignment class)`` from the analyzer, best effort."""
    try:
        from .ab_analysis import analyze_case_comparisons

        res = analyze_case_comparisons(store, request)
    except Exception:  # pragma: no cover - analyzer is optional context here
        return [], None
    if not res:
        return [], None
    last = res[-1]
    return list(last.varied), last.assignment


def _design(store: DataStore, request: Request, constraints: Any, base_ad: str | None, scope: Scope | None,
            triggers: list[str], priced: bool) -> tuple[list[str], list[str], list[str], str, list[str]]:
    """``(arms, varied, held_fixed, decision_rule, notes)`` for the templated test."""
    notes: list[str] = []
    q = request.question
    draft = _clean(constraints.draft_test_question) if getattr(constraints, "draft_test_question", None) else None
    sub = _subject(draft) if draft else None
    sub = sub or _subject(q, strip_held=True)
    completed_varied: list[str] = []
    if sub is None and "conditional_followup" not in triggers:
        completed_varied, assignment = _completed_hint(store, request)
        if completed_varied:
            # isolate the first of several changed elements, or rerun the contaminated one cleanly
            element = completed_varied[0]
            sub = (element, f"{element} changed on its own", "")
            notes.append(f"follow-up isolates {element!r} from the completed comparison"
                         + (f" (assignment {assignment})" if assignment else ""))
    if sub:
        element, arm_b_phrase, touches = sub
    elif "conditional_followup" in triggers:
        element, arm_b_phrase, touches = "creative element behind the weak launch", "the revised creative element", ""
    else:
        element, arm_b_phrase, touches = "one creative element", "the single edited element", ""
    if sub is None and not draft:
        notes.append("no keyword match for the element under test; generic template")
    if draft:
        if sub is None:
            element, arm_b_phrase = draft, "the change in the draft question"
        notes.append(f"draft creative question: {draft!r}; awaiting approval -- no effect on today's allocation"
                     if getattr(constraints, "draft_test_status", None) == "awaiting_approval"
                     else f"draft creative question: {draft!r}")
    ad = base_ad or "the booked ad"
    arm_a = f"Current {ad}" if base_ad else "Current ad"
    arm_b = f"{ad} with {arm_b_phrase}" if base_ad else f"Ad with {arm_b_phrase}"
    market = _market_label(scope)
    m = _FIXED_LIST_RE.search(q)
    if m:
        held = [h.strip() for h in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1)) if h.strip()]
    else:
        held = [f"{market} audience" if market else "audience", "placement", "offer"]
        held += [h for h in ("copy", "media", "CTA") if h != touches]
        if priced:
            held.append("media budget per arm")
        # elements the completed comparison changed together with the one now isolated stay fixed
        held += [v for v in completed_varied[1:] if v not in held]
    rule = decision_rule(request, arm_a, arm_b)
    return [arm_a, arm_b], [element], held, rule, notes


def propose_tests_detailed(store: DataStore, request: Request, constraints: Any, plan: Any,
                           pairs: list[Any]) -> list[TestProposal]:
    """Proposed-test entries with provenance (see :func:`propose_tests`)."""
    quote = find_test_quote(store, request, constraints)
    triggers, _skip = proposal_triggers(request, constraints, pairs, has_quote=quote is not None)
    if not triggers:
        return []
    base_ad, scope = _pick_base(store, request, constraints, plan, pairs, quote)
    feas = assess_feasibility(store, request, constraints, plan, quote)
    arms, varied, held, rule, notes = _design(store, request, constraints, base_ad, scope, triggers, feas is not None)

    cond = getattr(constraints, "conditional_followup", None)
    pre = ""
    if cond:
        pre = (f"Run only because {cond['ad_id']}'s settled count is zero; this follow-up does not change today's "
               f"allocation. ")
        notes.append("conditional follow-up: " + pre.strip())
    elif getattr(constraints, "draft_test_status", None) == "awaiting_approval":
        pre = "Awaiting approval; this test does not change today's allocation. "
    rule = pre + rule
    entry: dict[str, Any] = {
        "status": "proposed", "comparison_id": None, "arms": arms, "varied": varied, "held_fixed": held,
    }
    if feas is not None:
        entry.update(feas.fields())
        notes.extend(feas.quote.notes)
        if feas.result_deadline is not None and feas.chosen.fits_deadline is None:
            notes.append(f"result deadline {feas.result_deadline} stated but no delivery timing priced: "
                         "fits_deadline omitted")
    entry["decision_rule"] = rule
    src = list(feas.quote.source_ids) if feas else []
    if base_ad:
        src.append(base_ad)
    if cond:
        src.extend(i for p in _pair_for(pairs, cond["ad_id"]) for i in p.source_ids)
    return [TestProposal(entry, tuple(dict.fromkeys(src)), triggers, feas, notes, base_ad,
                         scope.scope_id if scope else None)]


def propose_tests(store: DataStore, request: Request, constraints: Any, plan: Any, pairs: list[Any]
                  ) -> list[dict[str, Any]]:
    """``comparisons_json`` entries (``status='proposed'``) for the request, ``[]`` if none is called for.

    Each entry carries ``source_ids`` (internal citation handles: quote ``limit_id``, tested ad,
    for conditional follow-ups the pair's delivery/report ids) which the writer must strip
    (``TestProposal.to_json(internal=False)`` does).  Feasibility keys appear only when the
    request/data price the test: ``estimated_cost_usd``, ``available_for_test_usd``
    (= ``plan.unallocated_budget_usd``), ``fits_budget``; with a priced slot also ``option``
    (standard/accelerated), ``start_date``, ``min_per_arm``, ``per_day_per_arm``,
    ``delivery_days``, ``review_days``, ``result_ready_on``, ``available_per_arm`` and
    ``feasibility_note``; ``result_deadline`` + ``fits_deadline`` only when a result date is stated
    AND the slot timing is priced.
    """
    return [p.to_json(internal=True) for p in propose_tests_detailed(store, request, constraints, plan, pairs)]


def strip_internal(entry: dict[str, Any]) -> dict[str, Any]:
    """Entry without the internal ``source_ids`` key."""
    return {k: v for k, v in entry.items() if k != "source_ids"}
