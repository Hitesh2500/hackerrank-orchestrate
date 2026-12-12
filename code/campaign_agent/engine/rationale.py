"""Deterministic rationale (2-4 sentences) templated from the plan.

``build_rationale(store, request, plan, pairs, comparisons=()) -> str`` states

1. what is funded and why (the objective metric and the secondary limit; the budget),
2. what was held back and why (limit failures, pending reports with their settle date, minimum
   outcomes, binding caps, ineligible scopes),
3. what happens to the unallocated amount and what would change the plan, and
4. (only when a priced test was proposed) whether it fits the budget.

Only numbers that already exist in the plan / metrics are quoted, so a later LLM stage can
rewrite the prose without touching any figure (``PipelineHooks.rationale_fn``).
"""

from __future__ import annotations

from typing import Iterable, Sequence

from campaign_agent.data import DataStore
from campaign_agent.data.models import Request, Scope
from campaign_agent.engine import allocator as al
from campaign_agent.engine.allocator import AllocationPlan, Exclusion
from campaign_agent.engine.evidence import fmt_date, fmt_usd, place_in
from campaign_agent.engine.metrics import PairMetrics
from campaign_agent.engine.snapshots import PENDING

MAX_NAMED = 3  # placements named in a list before "and N more"

_OP_WORDS = {"<=": "at or below", "<": "below", ">=": "at least", ">": "above"}


def words(snake: str) -> str:
    return snake.replace("_", " ")


def limit_phrase(request: Request) -> str:
    return f"{_OP_WORDS.get(request.secondary_operator, request.secondary_operator)} {request.secondary_limit_pct:g}%"


def num(x: float | int | None) -> str:
    if x is None:
        return "n/a"
    r = round(float(x), 2)
    return f"{int(r)}" if r == int(r) else f"{r:.2f}".rstrip("0")


def _join(items: Sequence[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _capped(items: Sequence[str]) -> str:
    if len(items) <= MAX_NAMED:
        return _join(items)
    rest = len(items) - MAX_NAMED
    return ", ".join(items[:MAX_NAMED]) + f" and {rest} more"


def _unit_phrase(request: Request, pair: PairMetrics | None) -> str:
    """Primary value as a short phrase ('$9 per outcome', 'net value $120')."""
    if pair is None or pair.primary.value is None:
        return ""
    v = pair.primary.value
    if request.objective == "cost_per_outcome":
        return f"{fmt_usd(v)} per outcome"
    if request.objective == "net_value":
        return f"net value {fmt_usd(v)}"
    return f"{int(v)} confirmed outcomes"


def _objective_clause(request: Request) -> str:
    if request.objective == "cost_per_outcome":
        return "lowest cost per qualifying outcome"
    if request.objective == "net_value":
        return "highest net value"
    return "most confirmed qualifying outcomes"


def _pending_date_iso(pair: PairMetrics | None) -> str | None:
    """Latest ``settles_on`` among the pair's pending reports (ISO), if any."""
    if pair is None:
        return None
    dates = [s.settles_on for s in (*pair.secondary_snapshots, *pair.outcome_snapshots)
             if s.status == PENDING and s.settles_on]
    return max(dates) if dates else None


def _primary_sort(request: Request, pair: PairMetrics | None) -> float:
    """Lower sorts first = better on the objective; pairs without a value last."""
    if pair is None or pair.primary.value is None:
        return float("inf")
    return pair.primary.value if request.objective == "cost_per_outcome" else -pair.primary.value


class _Names:
    def __init__(self, scopes: Iterable[Scope], pairs: Iterable[PairMetrics]):
        self.scopes = {s.scope_id: s for s in scopes}
        self.pairs = {(p.ad_id, p.scope_id): p for p in pairs}

    def place(self, scope_id: str) -> str:
        return place_in(self.scopes.get(scope_id))

    def where(self, ad_id: str | None, scope_id: str) -> str:
        return f"{ad_id} in {self.place(scope_id)}" if ad_id else self.place(scope_id)


_FAILS, _PENDING = "fails", "pending"
# other reason codes: (singular template, plural template); {ex} = best-ranked example, {n} = count
_OTHER: dict[str, tuple[str, str]] = {
    al.BELOW_MIN_OUTCOMES: ("{ex} has too few confirmed outcomes",
                            "{n} placements have too few confirmed outcomes (such as {ex})"),
    al.NONPOSITIVE_NET: ("{ex} has non-positive net value",
                         "{n} placements have non-positive net value (such as {ex})"),
    al.NO_VALUE_BASIS: ("{ex} has no stated value per outcome",
                        "{n} placements have no stated value per outcome (such as {ex})"),
    al.PROJECTED_ZERO: ("{ex} projects no outcomes", "{n} placements project no outcomes (such as {ex})"),
    al.NO_CAPACITY: ("{ex} has no cap room left", "{n} placements have no cap room left (such as {ex})"),
    al.BUDGET_EXHAUSTED: ("{ex} is outranked once the budget is used",
                          "{n} placements are outranked once the budget is used (such as {ex})"),
    al.NO_BLOCK_PRICE: ("{ex} has no signed block price", "{n} placements have no signed block price (such as {ex})"),
    al.BLOCK_EXCEEDS_BUDGET: ("{ex} costs more than the budget", "{n} placements cost more than the budget (such as {ex})"),
    al.BLOCK_EXCEEDS_CAPACITY: ("{ex} is larger than its cap room",
                                "{n} placements are larger than their cap room (such as {ex})"),
    al.BLOCK_NOT_SELECTED: ("{ex} is outside the block limit", "{n} placements are outside the block limit (such as {ex})"),
}


def _group_key(code: str) -> str:
    if code == al.SECONDARY_FAILS_LIMIT:
        return _FAILS
    if code in (al.SECONDARY_NOT_SETTLED, al.PRIMARY_NOT_CONFIRMED, al.ZERO_OUTCOMES):
        return _PENDING
    return code


def _funded_sentence(request: Request, plan: AllocationPlan, names: _Names, zero_budget: bool) -> str:
    budget = fmt_usd(plan.budget_usd)
    if zero_budget:
        return f"The budget is {budget}, so nothing can be funded."
    if not plan.allocations and plan.mode == "block" and plan.blocks:
        return _block_sentence(request, plan, names, [], "", "")
    if not plan.allocations:
        return f"No placement qualifies for the {budget} budget."
    items: list[str] = []
    for a in plan.allocations:
        pair = names.pairs.get((a.ad_id, a.scope_id))
        extra = _unit_phrase(request, pair) if plan.mode == "greedy" else ("" if plan.blocks else a.detail)
        items.append(f"{a.ad_id} in {names.place(a.scope_id)} ({fmt_usd(a.amount_usd)}" + (f", {extra}" if extra else "") + ")")
    if plan.unallocated_budget_usd <= 0:
        spent = f"the whole {budget} budget"
    else:
        spent = f"{fmt_usd(plan.allocated_usd)} of the {budget} budget"
    lim = f"{words(request.secondary_metric)} {limit_phrase(request)}"
    if plan.mode == "block" and plan.blocks:
        return _block_sentence(request, plan, names, items, spent, lim)
    if plan.mode == "greedy":
        return (f"Fund {_capped(items)}, using {spent}: the {_objective_clause(request)} among placements "
                f"with a settled {lim}.")
    return (f"Book {_capped(items)}, using {spent}; each has a settled {lim} and the booking fits the stated "
            "caps and indivisible blocks.")


def _block_metric(request: Request, b: dict) -> str:
    """'11 projected outcomes' / '21 projected outcomes, net $46.65'."""
    out = f"{b['projected_outcomes']} projected outcomes"
    if request.objective == "net_value" and b.get("net_usd") is not None:
        out += f", net {fmt_usd(b['net_usd'])}"
    return out


def _block_sentence(request: Request, plan: AllocationPlan, names: _Names, items: list[str], spent: str, lim: str) -> str:
    """Block booking: the booked block versus every other priced block (projected outcomes / net)."""
    booked = [b for b in plan.blocks if b["booked"]]
    others = [b for b in plan.blocks if not b["booked"]]
    key = (lambda b: -(b["net_usd"] if request.objective == "net_value" else b["projected_outcomes"]))
    others.sort(key=lambda b: (key(b), b["scope_id"], b["ad_id"]))

    def blk(b: dict) -> str:
        return f"{b['ad_id']} in {names.place(b['scope_id'])} at {fmt_usd(b['price_usd'])}: {_block_metric(request, b)}"

    if not booked:
        why = "positive net value" if request.objective == "net_value" else "a valid projection"
        return (f"Book nothing from the {fmt_usd(plan.budget_usd)} budget: no whole block offers {why} "
                f"({_capped([blk(b) for b in others])}).")
    rest = f"; other blocks: {_capped([blk(b) for b in others])}" if others else ""
    best = "net value" if request.objective == "net_value" else "projected outcomes"
    return (f"Book {_capped(items)}, using {spent}: the single whole block with the highest {best} "
            f"({_block_metric(request, booked[0])}{rest}), with a settled {lim}. Blocks cannot be split.")


def _shared_cap_sentence(plan: AllocationPlan, names: _Names) -> str:
    info = plan.shared_cap
    if not info:
        return ""
    out = ""
    if info["cap_usd"] is not None:
        sup = info.get("superseded") or []
        replaced = (", superseding " + _join([f"{fmt_usd(h['cap_usd'])} of {fmt_date(h['effective_on'])}" for h in sup])
                    ) if sup else ""
        verb = "binds" if info["binding"] else "is respected"
        out = (f"The shared cap of {fmt_usd(info['cap_usd'])} (effective {fmt_date(info['effective_on'])}{replaced}) "
               f"{verb}: {_join(info['ads'])} together get {fmt_usd(info['allocated_usd'])}.")
    for h in info.get("future") or []:
        out += (" " if out else "") + (f"A {fmt_usd(h['cap_usd'])} cap starting {fmt_date(h['effective_on'])} is after "
                                       "the cutoff and not applied.")
    return out


def _held_back_sentence(request: Request, plan: AllocationPlan, names: _Names, zero_budget: bool) -> str:
    funded = {(a.ad_id, a.scope_id) for a in plan.allocations}
    sec = words(request.secondary_metric)
    groups: dict[str, list[Exclusion]] = {}
    for e in plan.excluded:
        if e.ad_id is None or (e.ad_id, e.scope_id) in funded:
            continue
        if zero_budget and e.reason_code == al.BUDGET_EXHAUSTED:
            continue
        if plan.mode == "block" and plan.blocks and e.reason_code in (al.BLOCK_NOT_SELECTED, al.NONPOSITIVE_NET):
            continue  # shown in the block comparison
        groups.setdefault(_group_key(e.reason_code), []).append(e)

    def best(exs: list[Exclusion]) -> Exclusion:
        return min(exs, key=lambda e: (_primary_sort(request, names.pairs.get((e.ad_id or "", e.scope_id))),
                                       e.scope_id, e.ad_id or ""))

    parts: list[str] = []
    if _FAILS in groups:
        exs = groups[_FAILS]
        b = best(exs)
        pair = names.pairs.get((b.ad_id or "", b.scope_id))
        val = f" ({num(pair.secondary.value)}%)" if pair is not None and pair.secondary.value is not None else ""
        ex = names.where(b.ad_id, b.scope_id)
        parts.append(f"{ex} misses the limit{val}" if len(exs) == 1 else
                     f"{len(exs)} placements miss the limit (best on the objective: {ex}{val})")
    if _PENDING in groups:
        exs = groups[_PENDING]
        b = best(exs)
        pair = names.pairs.get((b.ad_id or "", b.scope_id))
        dates = [d for e in exs if (d := _pending_date_iso(names.pairs.get((e.ad_id or "", e.scope_id))))]
        d = min(dates) if dates else None
        when = (f", expected {fmt_date(d)}" if len(exs) == 1 else f", earliest {fmt_date(d)}") if d else ""
        ex = names.where(b.ad_id, b.scope_id)
        if b.reason_code != al.SECONDARY_NOT_SETTLED:
            what = "outcomes are not confirmed"
        elif pair is not None and pair.secondary.status != PENDING:
            what = f"{sec} is unavailable"
        else:
            what = f"{sec} is not settled"
        need = ""
        if plan.min_confirmed_outcomes is not None:
            need = f" (pending outcomes do not count toward the required {plan.min_confirmed_outcomes} confirmed)"
        parts.append(f"{ex}: {what}{when}{need}" if len(exs) == 1 else
                     f"{len(exs)} placements have unsettled results{when}{need} (such as {ex})")
    for code, exs in groups.items():
        if code in (_FAILS, _PENDING):
            continue
        b = best(exs)
        ex = names.where(b.ad_id, b.scope_id)
        if code == al.BELOW_MIN_OUTCOMES:
            ex_ = b.extra
            n_, have = ex_.get("minimum", plan.min_confirmed_outcomes), ex_.get("outcomes")
            lead = f"{ex} has only {have} confirmed outcomes" if len(exs) == 1 else \
                f"{len(exs)} placements fall short (best: {ex} with {have} confirmed outcomes)"
            parts.append(f"{lead}, below the required minimum of {n_}")
            continue
        single, plural = _OTHER.get(code, ("{ex} was excluded", "{n} placements were excluded (such as {ex})"))
        parts.append(single.format(ex=ex) if len(exs) == 1 else plural.format(n=len(exs), ex=ex))
    out = ("Not funded: " + "; ".join(parts) + ".") if parts else ""
    scope_level = sorted({e.scope_id for e in plan.excluded if e.ad_id is None})
    if scope_level:
        out = (out + " " if out else "") + (
            f"{_capped(scope_level)} {'is' if len(scope_level) == 1 else 'are'} ineligible and skipped.")
    return out


def _tail_sentence(request: Request, plan: AllocationPlan, names: _Names) -> str:
    unalloc = plan.unallocated_budget_usd
    if unalloc <= 0:
        return ""
    budget = fmt_usd(plan.budget_usd)
    pend = [names.pairs.get((e.ad_id or "", e.scope_id)) for e in plan.excluded
            if e.ad_id and e.reason_code in (al.SECONDARY_NOT_SETTLED, al.PRIMARY_NOT_CONFIRMED, al.ZERO_OUTCOMES)]
    dates = sorted(d for p in pend if (d := _pending_date_iso(p)))
    if not plan.allocations and plan.mode == "block" and plan.blocks:
        reason = "no whole block can be booked"
    elif not plan.allocations:
        reason = "nothing qualifies at the cutoff"
    elif plan.mode in ("block", "options"):
        reason = "the remainder cannot buy another whole block or option"
    elif any(a.limited_by == "cap" for a in plan.allocations):
        reason = "the qualifying placements are at their spend caps"
    else:
        reason = "no further placement qualifies"
    amount = f"The full {budget} budget" if not plan.allocations else f"{fmt_usd(unalloc)} of the {budget} budget"
    out = f"{amount} stays unallocated because {reason}."
    if dates:
        deadline = request.decision_deadline
        if deadline and dates[0] > deadline:
            out += (f" Pending results settle from {fmt_date(dates[0])}, after the {fmt_date(deadline)} decision "
                    "deadline, so they cannot change this booking.")
        else:
            out += f" Pending results (earliest {fmt_date(dates[0])}) could change this once they settle and pass the limit."
    else:
        out += " Only higher caps or new qualifying evidence would place more."
    return out


def build_rationale(
    store: DataStore,
    request: Request,
    plan: AllocationPlan,
    pairs: Sequence[PairMetrics],
    comparisons: Sequence[dict] = (),
) -> str:
    """Deterministic 2-4 sentence rationale for one case."""
    names = _Names(store.scopes(request.case_id), pairs)
    zero = plan.budget_usd <= 0
    parts = [
        _funded_sentence(request, plan, names, zero),
        _shared_cap_sentence(plan, names),
        _held_back_sentence(request, plan, names, zero),
        _tail_sentence(request, plan, names) if not zero else "",
    ]
    proposed = [c for c in comparisons if c.get("status") == "proposed" and "fits_budget" in c]
    if proposed:
        c = proposed[0]
        fits = "fits" if c["fits_budget"] else "does not fit"
        cost = f" at {fmt_usd(c['estimated_cost_usd'])}" if "estimated_cost_usd" in c else ""
        room = f" against {fmt_usd(c['available_for_test_usd'])} left after rollout" if "available_for_test_usd" in c else ""
        parts.append(f"The proposed test{cost} {fits} the budget{room}.")
    return " ".join(p for p in parts if p)
