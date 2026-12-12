"""Greedy budget allocator (issue #9).

``plan_case(store, request, constraints=None) -> (AllocationPlan, list[PairMetrics])``

Algorithm (verified: reproduces 37/37 sample plans, see ``tests/test_allocator.py``)
==================================================================================
1. *Candidates* are the (eligible scope, ad) pairs of :func:`compute_case_metrics`
   that pass every **filter rule** (small functions returning an
   :class:`Exclusion` or ``None`` so the rationale can quote them):

   ``rule_primary_confirmed``     primary confirmed with non-zero outcomes
   ``rule_secondary_ok``          secondary settled (confirmed) and ``meets_limit``
   ``rule_min_confirmed_outcomes`` question: "Require at least N confirmed outcomes"
   ``rule_value_basis``           net_value only: a per-outcome value must be known
                                  (question ``value_terms`` > request ``outcome_value_usd``
                                  > signed contribution on the effective ad-limit row)
   ``rule_positive_net``          net_value only: historical net value must be > 0

2. *Rank* by objective (exact rational arithmetic, no rounding):
   ``cost_per_outcome`` spend/outcomes asc; ``net_value`` net/spend desc;
   ``max_confirmed_outcomes`` outcomes desc.  Ties: ``(scope_id, ad_id)``.
3. *Allocate* ``min(CapacityModel.available, remaining budget)`` in whole dollars
   (fractional room is floored; the data has none), consuming every covering pool
   (scope cap shared by all ads of the scope, ad limit, question shared cap).
4. ``unallocated_budget_usd = budget - sum(allocations)``; test costs are never
   subtracted.  Pending / failing / unsupported placements are never funded.

Block mode (basic, see :func:`plan_blocks`)
-------------------------------------------
Used when the question states ``blocks_indivisible`` and a ``projection_rule``
("divide the quoted budget by the historical spend ... round down").  Each
candidate is one all-or-nothing block priced by its effective ad-limit row; at
most ``max_blocks`` (default 1) are booked; a net_value block must have a
positive net (``outcomes*(contribution-incentive)-price``) or the budget stays
unallocated.

Fixed option menus (basic, see :func:`plan_fixed_options`): a question that lists
fixed, indivisible booking options with their own projected counts (case_293,
case_442) is solved by enumerating the non-overlapping option subsets that fit
the budget, the capacity pools, the combined rollout rate and any per-market cap,
maximising projected outcomes.  Only ``max_confirmed_outcomes`` menus are
supported; other objectives fall back to greedy with a note.

Unsupported (left to issue #16): net_value / cost menus, multi-block budgets with
partial overlap rules beyond shared (ad, market) components.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import Any, Callable

from campaign_agent.constraints import extract_constraints
from campaign_agent.constraints.models import RequestConstraints
from campaign_agent.data import DataStore
from campaign_agent.data.models import Request
from campaign_agent.engine.limits import (
    CapacityModel,
    _shared_cap_in_force,
    CapSource,
    build_capacity,
    parse_limit_row,
)
from campaign_agent.engine.metrics import (
    PRIMARY_UNITS,
    PairMetrics,
    PrimaryMetric,
    compute_case_metrics,
)
from campaign_agent.engine.snapshots import CONFIRMED

# reason codes -------------------------------------------------------------
INELIGIBLE_SCOPE = "ineligible_scope"
PRIMARY_NOT_CONFIRMED = "primary_not_confirmed"
ZERO_OUTCOMES = "zero_outcomes"
SECONDARY_NOT_SETTLED = "secondary_not_settled"
SECONDARY_FAILS_LIMIT = "secondary_fails_limit"
BELOW_MIN_OUTCOMES = "below_min_confirmed_outcomes"
NO_VALUE_BASIS = "no_value_basis"
NONPOSITIVE_NET = "nonpositive_net_value"
NO_CAPACITY = "no_capacity"
BUDGET_EXHAUSTED = "budget_exhausted"
NO_BLOCK_PRICE = "no_block_price"
BLOCK_EXCEEDS_BUDGET = "block_exceeds_budget"
BLOCK_EXCEEDS_CAPACITY = "block_exceeds_capacity"
PROJECTED_ZERO = "projected_zero_outcomes"
BLOCK_NOT_SELECTED = "block_not_selected"


# --------------------------------------------------------------------------
# output dataclasses
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Allocation:
    ad_id: str
    scope_id: str
    amount_usd: int
    rank_key: tuple[Any, ...]  # (objective key as float, scope_id, ad_id) -- lower ranks first
    cap_sources: tuple[CapSource, ...] = ()  # caps that limited the amount (empty if budget-limited)
    limited_by: str = "cap"  # cap | budget | block
    rank: int = 0  # 1-based position in the candidate ranking
    detail: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"ad_variant_id": self.ad_id, "scope": {"scope_id": self.scope_id}, "allocation_usd": self.amount_usd}


@dataclass(frozen=True, slots=True)
class Exclusion:
    ad_id: str | None  # None = a whole scope (ineligible scope)
    scope_id: str
    reason_code: str
    detail: str
    source_ids: tuple[str, ...] = ()
    # structured facts for the rationale (e.g. ``{"outcomes": 7, "minimum": 9}``); not part of equality
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    def to_json(self) -> dict[str, Any]:
        return {"ad_variant_id": self.ad_id, "scope": {"scope_id": self.scope_id},
                "reason_code": self.reason_code, "detail": self.detail, "source_ids": list(self.source_ids)}


@dataclass(slots=True)
class AllocationPlan:
    case_id: str
    budget_usd: int | float
    allocations: list[Allocation] = field(default_factory=list)
    unallocated_budget_usd: int | float = 0
    excluded: list[Exclusion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    mode: str = "greedy"  # greedy | block
    # -- explanation facts (consumed by rationale.py; all optional) ----------------------------
    min_confirmed_outcomes: int | None = None  # question: "Require at least N confirmed outcomes"
    shared_cap: dict[str, Any] | None = None  # see :func:`shared_cap_info` (+ ``allocated_usd``, ``binding``)
    blocks: list[dict[str, Any]] = field(default_factory=list)  # block mode: every priced+projected block

    @property
    def allocated_usd(self) -> int | float:
        return _num(sum(a.amount_usd for a in self.allocations))

    def to_json(self) -> list[dict[str, Any]]:
        """``allocations_json`` array (sample shape)."""
        return [a.to_json() for a in self.allocations]

    def excluded_for(self, ad_id: str, scope_id: str) -> list[Exclusion]:
        return [e for e in self.excluded if e.scope_id == scope_id and e.ad_id in (ad_id, None)]


def _num(x: float | int | Fraction) -> int | float:
    """int when whole, else float."""
    if isinstance(x, Fraction):
        return int(x) if x.denominator == 1 else float(x)
    return int(x) if float(x) == int(x) else float(x)


# --------------------------------------------------------------------------
# candidate + context
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Candidate:
    pair: PairMetrics
    unit_value: Fraction | None = None  # USD per qualifying outcome (before incentive)
    value_source: str = ""
    net_usd: Fraction | None = None  # historical net value (net_value objective)
    key: Fraction = Fraction(0)
    # block mode
    price: Fraction | None = None
    projected: int | None = None

    @property
    def ad_id(self) -> str:
        return self.pair.ad_id

    @property
    def scope_id(self) -> str:
        return self.pair.scope_id


@dataclass(slots=True)
class Context:
    request: Request
    constraints: RequestConstraints
    capacity: CapacityModel

    @property
    def incentive(self) -> Fraction:
        return Fraction(str(self.request.incentive_cost_usd or 0))


Rule = Callable[[Candidate, Context], "Exclusion | None"]


def _excl(c: Candidate, code: str, detail: str) -> Exclusion:
    return Exclusion(c.ad_id, c.scope_id, code, detail, tuple(c.pair.source_ids))


# --------------------------------------------------------------------------
# filter rules (each small, separately testable, returns the exclusion or None)
# --------------------------------------------------------------------------
def outcomes_confirmed(pair: PairMetrics, request: Request) -> bool:
    """Primary evidence settled (``plan_case`` feeds net_value a placeholder value when the request's
    is blank, so the status reflects the outcome reports only)."""
    return pair.primary.status == CONFIRMED


def rule_primary_confirmed(c: Candidate, ctx: Context) -> Exclusion | None:
    p = c.pair
    if not outcomes_confirmed(p, ctx.request):
        if p.qualifying_outcomes == 0:
            return _excl(c, ZERO_OUTCOMES, "no qualifying outcomes confirmed, so the primary metric is unavailable")
        return _excl(c, PRIMARY_NOT_CONFIRMED, f"primary metric status is {p.primary.status}, not confirmed")
    if not p.qualifying_outcomes:
        return _excl(c, ZERO_OUTCOMES, "zero confirmed qualifying outcomes")
    return None


def rule_secondary_ok(c: Candidate, ctx: Context) -> Exclusion | None:
    s = c.pair.secondary
    if s.status != CONFIRMED or s.meets_limit is None:
        return _excl(c, SECONDARY_NOT_SETTLED, f"secondary metric status is {s.status}; cannot establish the limit check")
    if not s.meets_limit:
        return _excl(c, SECONDARY_FAILS_LIMIT,
                     f"{s.name} {s.value}% fails the limit {s.operator} {s.limit}%")
    return None


def rule_min_confirmed_outcomes(c: Candidate, ctx: Context) -> Exclusion | None:
    n = ctx.constraints.min_confirmed_outcomes
    if n is not None and (c.pair.qualifying_outcomes or 0) < n:
        have = c.pair.qualifying_outcomes or 0
        ex = _excl(c, BELOW_MIN_OUTCOMES,
                   f"{have} confirmed outcomes < required minimum {n} (unproven option)")
        ex.extra.update(outcomes=have, minimum=n)
        return ex
    return None


def _limit_contribution(ctx: Context, scope_id: str, ad_id: str) -> tuple[Fraction | None, str]:
    row = ctx.capacity.effective_limit(scope_id, ad_id)
    if row is not None:
        v = parse_limit_row(row).get("contribution_per_order_usd")
        if v is not None:
            return Fraction(str(v)), row.limit_id
    return None, ""


def resolve_unit_value(ctx: Context, scope_id: str, ad_id: str) -> tuple[Fraction | None, str]:
    """USD per qualifying outcome (before incentive) and where it came from.

    Precedence: question ``value_terms`` (only when effective at ``as_of``) >
    ``request.outcome_value_usd`` > signed contribution on the effective ad-limit row.
    """
    cons, req = ctx.constraints, ctx.request
    eff = cons.value_terms_effective_on
    if ad_id in cons.value_terms and (eff is None or eff <= req.as_of):
        return Fraction(str(cons.value_terms[ad_id])), "question_value_terms"
    if req.outcome_value_usd is not None:
        return Fraction(str(req.outcome_value_usd)), "request_outcome_value_usd"
    v, src = _limit_contribution(ctx, scope_id, ad_id)
    if v is not None:
        return v, f"ad_limit:{src}"
    return None, ""


def rule_value_basis(c: Candidate, ctx: Context) -> Exclusion | None:
    if ctx.request.objective != "net_value":
        return None
    c.unit_value, c.value_source = resolve_unit_value(ctx, c.scope_id, c.ad_id)
    if c.unit_value is None:
        return _excl(c, NO_VALUE_BASIS, "no value per qualifying outcome in the request, the question or the signed limits")
    return None


def historical_net(c: Candidate, ctx: Context) -> Fraction:
    assert c.unit_value is not None and c.pair.qualifying_outcomes is not None
    return c.pair.qualifying_outcomes * (c.unit_value - ctx.incentive) - Fraction(str(c.pair.spend_usd))


def rule_positive_net(c: Candidate, ctx: Context) -> Exclusion | None:
    if ctx.request.objective != "net_value" or c.unit_value is None:
        return None
    c.net_usd = historical_net(c, ctx)
    if c.net_usd <= 0:
        return _excl(c, NONPOSITIVE_NET, f"historical net value {float(c.net_usd):.2f} USD is not positive")
    return None


FILTER_RULES: tuple[Rule, ...] = (
    rule_primary_confirmed,
    rule_secondary_ok,
    rule_min_confirmed_outcomes,
    rule_value_basis,
    rule_positive_net,
)


def apply_rules(c: Candidate, ctx: Context, rules: tuple[Rule, ...] = FILTER_RULES) -> Exclusion | None:
    for r in rules:
        ex = r(c, ctx)
        if ex is not None:
            return ex
    return None


# --------------------------------------------------------------------------
# ranking
# --------------------------------------------------------------------------
def rank_key(c: Candidate, ctx: Context) -> Fraction:
    """Lower is better."""
    p = c.pair
    obj = ctx.request.objective
    if obj == "cost_per_outcome":
        return Fraction(str(p.spend_usd)) / p.qualifying_outcomes
    if obj == "net_value":
        spend = Fraction(str(p.spend_usd))
        return -(c.net_usd if c.net_usd is not None else historical_net(c, ctx)) / spend if spend else Fraction(0)
    if obj == "max_confirmed_outcomes":
        return -Fraction(p.qualifying_outcomes)
    raise ValueError(f"unsupported objective {obj!r}")


def _sort_key(c: Candidate) -> tuple[Any, ...]:
    return (c.key, c.scope_id, c.ad_id)


def _is_block_mode(cons: RequestConstraints) -> bool:
    return bool(cons.blocks_indivisible and cons.projection_rule)


def _is_option_menu(cons: RequestConstraints) -> bool:
    return bool(cons.blocks_indivisible and not cons.projection_rule
                and any(o.get("components") for o in cons.block_options))


# --------------------------------------------------------------------------
# planning
# --------------------------------------------------------------------------
def _floor_usd(x: float | None) -> int | None:
    return None if x is None else int(math.floor(x + 1e-9))


def plan_case(store: DataStore, request: Request, constraints: RequestConstraints | None = None
              ) -> tuple[AllocationPlan, list[PairMetrics]]:
    """Plan one request.  Returns the plan and the (net_value-completed) per-pair metrics."""
    if constraints is None:
        constraints = extract_constraints(request.question, asdict(request))
    blank_value = request.objective == "net_value" and request.outcome_value_usd is None
    # With a blank outcome value the metrics layer reports the primary as unavailable; run it with a
    # placeholder so that confirmation status is visible, then rebuild the primary from the resolved value.
    pairs = compute_case_metrics(store, request, outcome_value_usd=1.0 if blank_value else None)
    capacity = build_capacity(store, request, constraints)
    ctx = Context(request, constraints, capacity)

    mode = "block" if _is_block_mode(constraints) else "greedy"
    if _is_option_menu(constraints) and request.objective == "max_confirmed_outcomes":
        mode = "options"
    plan = AllocationPlan(request.case_id, _num(request.budget_usd), mode=mode)
    plan.notes.extend(capacity.notes)
    for s in store.scopes(request.case_id):
        if not s.eligible:
            plan.excluded.append(Exclusion(None, s.scope_id, INELIGIBLE_SCOPE,
                                           "scope is not eligible for this campaign", (s.scope_id,)))

    cands: list[Candidate] = []
    for p in pairs:
        c = Candidate(p)
        ex = apply_rules(c, ctx, (rule_primary_confirmed, rule_secondary_ok, rule_min_confirmed_outcomes))
        if ex is None and plan.mode == "greedy":
            ex = apply_rules(c, ctx, (rule_value_basis, rule_positive_net))
        elif ex is None and request.objective == "net_value":
            ex = rule_value_basis(c, ctx)
        if ex is not None:
            n_min = constraints.min_confirmed_outcomes
            if n_min is not None and ex.reason_code in (PRIMARY_NOT_CONFIRMED, ZERO_OUTCOMES):
                # pending / missing outcomes are not confirmed ones, so they cannot meet the minimum either
                ex = replace(ex, detail=f"{ex.detail}; unconfirmed outcomes do not count toward the "
                                        f"required minimum of {n_min}")
                ex.extra.update(minimum=n_min)
            plan.excluded.append(ex)
        else:
            cands.append(c)
    plan.min_confirmed_outcomes = constraints.min_confirmed_outcomes

    budget = _floor_usd(request.budget_usd) or 0
    if budget < request.budget_usd - 1e-9:
        plan.notes.append(f"fractional budget {request.budget_usd} floored to whole dollars")
    if plan.mode == "block":
        plan_blocks(plan, cands, ctx, budget)
    elif plan.mode == "options":
        plan_fixed_options(plan, ctx, store.scopes(request.case_id), budget)
    else:
        plan_greedy(plan, cands, ctx, budget)
    if constraints.blocks_indivisible and plan.mode == "greedy":
        plan.notes.append("unsupported: fixed multi-option booking menu for this objective (issue #16); planned by plain greedy")
    plan.shared_cap = _shared_cap_facts(plan, ctx, store.scopes(request.case_id), budget)
    if budget == 0:
        plan.notes.append("zero budget: nothing to allocate")
    if not plan.allocations and budget > 0:
        plan.notes.append("no placement qualifies; the whole budget is left unallocated")

    return plan, _complete_primaries(pairs, ctx, blank_value)


def shared_cap_info(constraints: RequestConstraints, as_of: str) -> dict[str, Any] | None:
    """The question-stated shared cap in force at ``as_of`` and the history around it.

    ``{"cap_usd", "effective_on", "ads", "superseded": [{effective_on, cap_usd}], "future": [...]}``
    or ``None`` when the question states no shared cap.  The controlling cap is the latest one with
    ``effective_on <= as_of``; earlier ones are superseded, later ones are not yet effective.
    """
    ads = list(constraints.shared_cap_ads or [])
    hist = sorted(constraints.shared_cap_history or [], key=lambda h: h["effective_on"])
    if not ads or not (hist or constraints.shared_cap_usd is not None):
        return None
    cap, eff = _shared_cap_in_force(constraints, as_of)
    if not hist and cap is not None:
        hist = [{"effective_on": eff, "cap_usd": cap}]
    return {
        "cap_usd": cap, "effective_on": eff, "ads": ads,
        "superseded": [{"effective_on": h["effective_on"], "cap_usd": h["cap_usd"]}
                       for h in hist if h["effective_on"] <= as_of and h["effective_on"] != eff],
        "future": [{"effective_on": h["effective_on"], "cap_usd": h["cap_usd"]}
                   for h in hist if h["effective_on"] > as_of],
    }


def _shared_cap_facts(plan: AllocationPlan, ctx: Context, scopes: list[Any], budget: int) -> dict[str, Any] | None:
    info = shared_cap_info(ctx.constraints, ctx.request.as_of)
    if info is None:
        return None
    named = set(info["ads"])
    used = sum(a.amount_usd for a in plan.allocations if a.ad_id in named)
    cap = info["cap_usd"]
    info["allocated_usd"] = _num(used)
    # binding: the cap, not the budget or the per-ad limits alone, kept dollars unspent
    info["binding"] = (cap is not None and cap < budget - 1e-9 and used >= cap - 1e-9 and any(
        a.limited_by == "cap" and any(src.kind == "question_shared_cap" for src in a.cap_sources)
        for a in plan.allocations))
    info["source_id"] = plan.case_id
    return info


def plan_greedy(plan: AllocationPlan, cands: list[Candidate], ctx: Context, budget: int) -> None:
    for c in cands:
        c.key = rank_key(c, ctx)
    cands.sort(key=_sort_key)
    cap = ctx.capacity
    remaining = budget
    for i, c in enumerate(cands, 1):
        avail = cap.available(c.scope_id, c.ad_id)
        room = remaining if avail is None else min(_floor_usd(avail) or 0, remaining)
        if room <= 0:
            if remaining <= 0:
                plan.excluded.append(_excl(c, BUDGET_EXHAUSTED, "no budget left after higher-ranked placements"))
            else:
                srcs = ", ".join(f"{s.kind}:{s.source_id}" for s in cap.binding_sources(c.scope_id, c.ad_id))
                plan.excluded.append(Exclusion(c.ad_id, c.scope_id, NO_CAPACITY,
                                               f"no cap room left ({srcs})",
                                               tuple(s.source_id for s in cap.binding_sources(c.scope_id, c.ad_id))))
            continue
        cap_limited = avail is not None and (_floor_usd(avail) or 0) <= remaining
        srcs = tuple(cap.binding_sources(c.scope_id, c.ad_id)) if cap_limited else ()
        cap.consume(c.scope_id, c.ad_id, room)
        remaining -= room
        plan.allocations.append(Allocation(
            c.ad_id, c.scope_id, room, (float(c.key), c.scope_id, c.ad_id), srcs,
            "cap" if cap_limited else "budget", i))
    plan.unallocated_budget_usd = _num(budget - sum(a.amount_usd for a in plan.allocations))


# -- block mode -------------------------------------------------------------
def block_price(ctx: Context, scope_id: str, ad_id: str) -> Fraction | None:
    """Signed block / full-booking price from the effective ad-limit row."""
    row = ctx.capacity.effective_limit(scope_id, ad_id)
    if row is None:
        return None
    parsed = parse_limit_row(row)
    v = parsed.get("block_price_usd") or parsed.get("booking_usd")
    return None if v is None else Fraction(str(v))


def project_outcomes(price: Fraction, spend: float, outcomes: int) -> int:
    """floor(price / historical_spend * historical_outcomes), exact."""
    s = Fraction(str(spend))
    return 0 if s == 0 else math.floor(price / s * outcomes)


def plan_blocks(plan: AllocationPlan, cands: list[Candidate], ctx: Context, budget: int) -> None:
    obj = ctx.request.objective
    cap = ctx.capacity
    valid: list[Candidate] = []
    for c in cands:
        price = block_price(ctx, c.scope_id, c.ad_id)
        if price is None:
            plan.excluded.append(_excl(c, NO_BLOCK_PRICE, "no signed block / booking price in the effective ad limit"))
            continue
        c.price = price
        if price > budget:
            plan.excluded.append(_excl(c, BLOCK_EXCEEDS_BUDGET, f"block price {float(price):g} exceeds budget {budget}"))
            continue
        avail = cap.available(c.scope_id, c.ad_id)
        if avail is not None and price > Fraction(str(avail)):
            plan.excluded.append(Exclusion(c.ad_id, c.scope_id, BLOCK_EXCEEDS_CAPACITY,
                                           f"block price {float(price):g} exceeds cap room {avail:g}",
                                           tuple(s.source_id for s in cap.sources(c.scope_id, c.ad_id))))
            continue
        c.projected = project_outcomes(price, c.pair.spend_usd, c.pair.qualifying_outcomes or 0)
        if c.projected <= 0:
            plan.excluded.append(_excl(c, PROJECTED_ZERO, "projected outcomes for the block round down to zero"))
            continue
        rec: dict[str, Any] = {"ad_id": c.ad_id, "scope_id": c.scope_id, "price_usd": _num(price),
                               "projected_outcomes": c.projected, "net_usd": None, "booked": False}
        plan.blocks.append(rec)
        if obj == "net_value":
            net = c.projected * (c.unit_value - ctx.incentive) - price
            c.net_usd = net
            rec["net_usd"] = round(float(net), 2) + 0.0
            if net <= 0:
                plan.excluded.append(_excl(c, NONPOSITIVE_NET,
                                           f"projected net value {float(net):.2f} USD after the reservation price is not positive"))
                continue
            c.key = -net
        elif obj == "cost_per_outcome":
            c.key = price / c.projected
        else:
            c.key = Fraction(-c.projected)
        valid.append(c)
    valid.sort(key=lambda c: (c.key, c.price, c.scope_id, c.ad_id))
    max_blocks = ctx.constraints.max_blocks or 1
    remaining = budget
    booked = 0
    for i, c in enumerate(valid, 1):
        assert c.price is not None
        if booked >= max_blocks:
            plan.excluded.append(_excl(c, BLOCK_NOT_SELECTED, f"at most {max_blocks} block(s) may be booked; a higher-ranked block was chosen"))
            continue
        if c.price > remaining or (cap.available(c.scope_id, c.ad_id) is not None
                                   and c.price > Fraction(str(cap.available(c.scope_id, c.ad_id)))):
            plan.excluded.append(_excl(c, BUDGET_EXHAUSTED, "block no longer fits the remaining budget / capacity"))
            continue
        amount = int(c.price)
        for rec in plan.blocks:
            if (rec["ad_id"], rec["scope_id"]) == (c.ad_id, c.scope_id):
                rec["booked"] = True
        srcs = tuple(cap.sources(c.scope_id, c.ad_id))
        cap.consume(c.scope_id, c.ad_id, amount)
        remaining -= amount
        booked += 1
        plan.allocations.append(Allocation(
            c.ad_id, c.scope_id, amount, (float(c.key), c.scope_id, c.ad_id), srcs, "block", i,
            f"projected {c.projected} outcomes" + (f", net {float(c.net_usd):.2f} USD" if c.net_usd is not None else "")))
    if not plan.allocations and ctx.constraints.leave_unallocated_if_nonpositive:
        plan.notes.append("no block offers positive net value; budget left unallocated as the question instructs")
    plan.unallocated_budget_usd = _num(budget - sum(a.amount_usd for a in plan.allocations))


# -- fixed option menus ------------------------------------------------------
def _norm(x: str | None) -> str:
    return (x or "").strip().lower()


def _fixed_options_feasible(ctx: Context, scopes: list[Any], budget: int, notes: list[str]
                            ) -> list[dict[str, Any]]:
    """Options whose components map to a scope each; adds ``_parts`` = [(component, scope_id)]."""
    out: list[dict[str, Any]] = []
    for o in ctx.constraints.block_options:
        parts = []
        for comp in o.get("components", []):
            sc = [s for s in scopes if s.eligible and _norm(comp.get("market")) in {_norm(s.region), _norm(s.country)}]
            if len(sc) != 1:
                notes.append(f"option {o.get('label')!r}: market {comp.get('market')!r} matches {len(sc)} eligible scopes")
                parts = []
                break
            parts.append((comp, sc[0].scope_id))
        if parts:
            out.append({**o, "_parts": parts})
    return out


def plan_fixed_options(plan: AllocationPlan, ctx: Context, scopes: list[Any], budget: int) -> None:
    """Choose the best non-overlapping subset of the question's fixed booking options."""
    from itertools import combinations

    req, cons = ctx.request, ctx.constraints
    opts = _fixed_options_feasible(ctx, scopes, budget, plan.notes)

    def keys(o: dict[str, Any]) -> set[tuple[str, str]]:
        return {(c["ad_id"], sid) for c, sid in o["_parts"]}

    def conflicts(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return bool(keys(a) & keys(b))  # bundles overlap the standalone buys they contain

    limit = Fraction(str(cons.rollout_secondary_limit_pct if cons.rollout_secondary_limit_pct is not None
                         else req.secondary_limit_pct))
    op = req.secondary_operator
    market_cap = None if cons.per_market_secondary_cap_pct is None else Fraction(str(cons.per_market_secondary_cap_pct))

    def ok_rate(events: int, installs: int, lim: Fraction) -> bool:
        if installs == 0:
            return False
        rate = Fraction(100 * events, installs)
        return rate <= lim if op in ("<=", "<") else rate >= lim

    best: tuple[Any, ...] | None = None
    best_set: tuple[dict[str, Any], ...] = ()
    for n in range(1, len(opts) + 1):
        for combo in combinations(opts, n):
            if any(conflicts(a, b) for a, b in combinations(combo, 2)):
                continue
            total = sum(Fraction(str(o["total_usd"])) for o in combo)
            if total > budget:
                continue
            events = sum(c.get("expected_secondary_events", 0) for o in combo for c, _ in o["_parts"])
            installs = sum(c.get("installs", 0) for o in combo for c, _ in o["_parts"])
            if not ok_rate(events, installs, limit):
                continue
            if market_cap is not None:
                by_mkt: dict[str, list[int]] = {}
                for o in combo:
                    for c, sid in o["_parts"]:
                        e = by_mkt.setdefault(sid, [0, 0])
                        e[0] += c.get("expected_secondary_events", 0)
                        e[1] += c.get("installs", 0)
                if not all(ok_rate(e, i, market_cap) for e, i in by_mkt.values()):
                    continue
            trial = ctx.capacity.clone()
            try:
                for o in combo:
                    for c, sid in o["_parts"]:
                        trial.consume(sid, c["ad_id"], c["spend_usd"])
            except ValueError:
                continue
            outcomes = sum(c.get("qualifying_outcomes", 0) for o in combo for c, _ in o["_parts"])
            key = (-outcomes, total, tuple(sorted(o["label"] for o in combo)))
            if best is None or key < best:
                best, best_set = key, combo
    if best is None:
        plan.notes.append("no fixed booking option (or combination) satisfies the budget, caps and secondary limits")
    else:
        for o in best_set:
            for c, sid in o["_parts"]:
                amount = int(math.floor(c["spend_usd"] + 1e-9))
                srcs = tuple(ctx.capacity.sources(sid, c["ad_id"]))
                ctx.capacity.consume(sid, c["ad_id"], amount)
                plan.allocations.append(Allocation(
                    c["ad_id"], sid, amount, (float(best[0]), sid, c["ad_id"]), srcs, "block", 0,
                    f"option {o['label']!r}: projected {c.get('qualifying_outcomes')} outcomes"))
        plan.allocations.sort(key=lambda a: (a.scope_id, a.ad_id))
        plan.notes.append("booked options: " + ", ".join(sorted(o["label"] for o in best_set)))
    plan.unallocated_budget_usd = _num(budget - sum(a.amount_usd for a in plan.allocations))


# -- metrics completion -------------------------------------------------------
def _complete_primaries(pairs: list[PairMetrics], ctx: Context, blank_value: bool) -> list[PairMetrics]:
    """net_value: rebuild each pair's primary from the resolved per-outcome value (question terms,
    request value or signed contribution), so decision metrics never carry the placeholder value."""
    if ctx.request.objective != "net_value":
        return pairs
    out: list[PairMetrics] = []
    for p in pairs:
        unit, _ = resolve_unit_value(ctx, p.scope_id, p.ad_id)
        if p.qualifying_outcomes is not None and unit is not None:
            val = p.qualifying_outcomes * (unit - ctx.incentive) - Fraction(str(p.spend_usd))
            prim = PrimaryMetric("net_value", round(float(val), 2) + 0.0, PRIMARY_UNITS["net_value"], p.primary.status)
        elif blank_value:
            status = "unavailable" if p.primary.status == CONFIRMED else p.primary.status
            prim = PrimaryMetric("net_value", None, PRIMARY_UNITS["net_value"], status)
        else:
            prim = p.primary
        out.append(replace(p, primary=prim))
    return out
