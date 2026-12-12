"""Independent fact derivation for the evaluator.

Nothing here calls the allocator, the pipeline or ``engine.metrics``.  Only
low-level fact lookups are reused: the data store, ``as_of`` snapshot selection,
effective-limit resolution / capacity model, and the question constraint
extractor.  Pair metrics are recomputed with plain sums over the visible
deliveries so that a bug in the metrics engine would be caught by the checks.
"""

from __future__ import annotations

import operator as _op
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Any

from campaign_agent.constraints import extract_constraints
from campaign_agent.constraints.models import RequestConstraints
from campaign_agent.data import DataStore, Request
from campaign_agent.engine.limits import (
    CapacityModel,
    build_capacity,
    parse_limit_row,
    resolve_effective_limits,
)
from campaign_agent.engine.snapshots import select_outcome, select_secondary

CONFIRMED, PENDING, UNAVAILABLE, PARTIAL = "confirmed", "pending", "unavailable", "partial_window"
_OPS = {"<=": _op.le, ">=": _op.ge, "<": _op.lt, ">": _op.gt}
UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}


def frac(x: float | int | str) -> Fraction:
    return Fraction(str(x))


def pool_status(statuses: list[str]) -> str:
    for s in (PENDING, UNAVAILABLE, PARTIAL):
        if s in statuses:
            return s
    return CONFIRMED


@dataclass(frozen=True, slots=True)
class PairFact:
    """Recomputed metrics of one (scope, ad) pair from the as_of-visible records."""

    scope_id: str
    ad_id: str
    scope_eligible: bool
    delivery_ids: tuple[str, ...]
    spend: Fraction
    outcomes: int | None  # pooled count; None unless every delivery is confirmed
    outcome_status: str
    primary_status: str
    primary_value: float | None
    net: Fraction | None  # net_value objective only (None if no per-outcome value is known)
    unit_value_known: bool
    secondary_status: str
    numerator: int | None
    denominator: int | None
    rate: float | None
    meets: bool | None
    outcome_report_ids: tuple[str, ...]
    secondary_report_ids: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str]:
        return (self.scope_id, self.ad_id)

    @property
    def primary_settled(self) -> bool:
        return self.primary_status == CONFIRMED and bool(self.outcomes)

    @property
    def report_ids(self) -> tuple[str, ...]:
        return self.outcome_report_ids + self.secondary_report_ids


def _r2(x: Fraction | float) -> float:
    return round(float(x) + 0.0, 2)


class CaseFacts:
    """Everything the checks need to know about one case, derived from raw data."""

    def __init__(self, store: DataStore, request: Request, constraints: RequestConstraints | None = None):
        self.store = store
        self.request = request
        self.constraints = constraints or extract_constraints(request.question, asdict(request))
        self.bundle = store.case_bundle(request.case_id)
        self.scopes = {s.scope_id: s for s in self.bundle.scopes}
        self.campaign_ads = {a.ad_id for a in store.ads(request.campaign_id, include_peer=False)}
        self.effective_limits = resolve_effective_limits(self.bundle.ad_limits, request.as_of)

    # -- unit value (net_value objective) ------------------------------------
    def unit_value(self, scope_id: str, ad_id: str) -> Fraction | None:
        """USD per qualifying outcome net of incentive: question terms > request value > signed contribution."""
        r, c = self.request, self.constraints
        value: Fraction | None = None
        eff = c.value_terms_effective_on
        if ad_id in c.value_terms and (eff is None or eff <= r.as_of):
            value = frac(c.value_terms[ad_id])
        elif r.outcome_value_usd is not None:
            value = frac(r.outcome_value_usd)
        else:
            row = self.effective_limits.get((scope_id, ad_id))
            if row is not None:
                v = parse_limit_row(row).get("contribution_per_order_usd")
                if v is not None:
                    value = frac(v)
        if value is None:
            return None
        return value - frac(r.incentive_cost_usd or 0)

    # -- pairs ----------------------------------------------------------------
    @cached_property
    def pairs(self) -> dict[tuple[str, str], PairFact]:
        r, b = self.request, self.bundle
        by_pair: dict[tuple[str, str], list] = {}
        for d in b.deliveries:
            if d.delivery_date <= r.as_of:
                by_pair.setdefault((d.scope_id, d.ad_id), []).append(d)
        out: dict[tuple[str, str], PairFact] = {}
        for (sid, ad), dels in sorted(by_pair.items()):
            out[(sid, ad)] = self._pair(sid, ad, dels)
        return out

    def _pair(self, sid: str, ad: str, dels: list) -> PairFact:
        r, b = self.request, self.bundle
        osn = [select_outcome(b.outcome_reports, d.delivery_id, r.success_event, r.as_of) for d in dels]
        ssn = [select_secondary(b.secondary_reports, d.delivery_id, r.secondary_metric, r.as_of) for d in dels]
        spend = sum((frac(d.spend_usd) for d in dels), Fraction(0))

        ostat = pool_status([o.status for o in osn])
        outcomes = sum((o.value or 0) for o in osn) if ostat in (CONFIRMED, PARTIAL) else None
        unit = self.unit_value(sid, ad) if r.objective == "net_value" else None
        net: Fraction | None = None
        pstat, pval = ostat, None
        if ostat in (CONFIRMED, PARTIAL):
            if r.objective == "cost_per_outcome":
                if outcomes == 0:
                    pstat = UNAVAILABLE
                else:
                    pval = _r2(spend / outcomes)
            elif r.objective == "max_confirmed_outcomes":
                pval = outcomes
            elif r.objective == "net_value" and unit is not None:
                net = outcomes * unit - spend
                pval = _r2(net)
            # net_value with no known per-outcome value: status from the reports only, value unknown

        sstat = pool_status([s.status for s in ssn])
        num = den = None
        rate = meets = None
        if sstat == CONFIRMED:
            num = sum(s.numerator or 0 for s in ssn)
            den = sum(s.denominator or 0 for s in ssn)
            if den == 0:
                sstat, num, den = UNAVAILABLE, None, None
            else:
                rate = _r2(Fraction(100 * num, den))
                meets = _OPS[r.secondary_operator](Fraction(100 * num, den), frac(r.secondary_limit_pct))
        scope = self.scopes.get(sid)
        return PairFact(
            sid, ad, bool(scope and scope.eligible), tuple(d.delivery_id for d in dels), spend, outcomes,
            ostat, pstat, pval, net, unit is not None or r.objective != "net_value", sstat, num, den, rate, meets,
            tuple(o.report_id for o in osn if o.report_id), tuple(s.report_id for s in ssn if s.report_id),
        )

    # -- candidates ----------------------------------------------------------
    def passes(self, p: PairFact) -> bool:
        """Eligible scope, campaign ad, settled primary, settled secondary within limit, min outcomes, value > 0."""
        if not p.scope_eligible or p.ad_id not in self.campaign_ads:
            return False
        if not p.primary_settled or p.secondary_status != CONFIRMED or p.meets is not True:
            return False
        n = self.constraints.min_confirmed_outcomes
        if n is not None and (p.outcomes or 0) < n:
            return False
        if self.request.objective == "net_value" and (p.net is None or p.net <= 0):
            return False
        return True

    def rank_key(self, p: PairFact) -> Fraction:
        """Lower is better."""
        obj = self.request.objective
        if obj == "cost_per_outcome":
            return p.spend / p.outcomes
        if obj == "net_value":
            return -(p.net or Fraction(0)) / p.spend if p.spend else Fraction(0)
        return -Fraction(p.outcomes or 0)

    def fresh_capacity(self) -> CapacityModel:
        return build_capacity(self.store, self.request, self.constraints)


# ---------------------------------------------------------------- A/B arms
@dataclass(frozen=True, slots=True)
class ArmFact:
    arm_id: str
    delivery_ids: tuple[str, ...]
    primary_value: float | None
    primary_status: str
    outcomes: int | None
    spend: Fraction
    rate: float | None
    secondary_status: str
    ads: tuple[str, ...] = field(default=())


def arm_facts(facts: CaseFacts, comparison_rows: list) -> dict[str, ArmFact]:
    """Pooled primary / secondary per arm of a recorded comparison (visible at as_of)."""
    r, store = facts.request, facts.store
    by_arm: dict[str, list[str]] = {}
    for row in comparison_rows:
        by_arm.setdefault(row.arm_id, []).append(row.delivery_id)
    out: dict[str, ArmFact] = {}
    for arm, dids in sorted(by_arm.items()):
        dels = [d for d in (store.delivery(x) for x in dids) if d is not None and d.delivery_date <= r.as_of]
        if not dels:
            out[arm] = ArmFact(arm, tuple(dids), None, UNAVAILABLE, None, Fraction(0), None, UNAVAILABLE)
            continue
        oreps = store.outcome_reports([d.delivery_id for d in dels])
        sreps = store.secondary_reports([d.delivery_id for d in dels])
        osn = [select_outcome(oreps, d.delivery_id, r.success_event, r.as_of) for d in dels]
        ssn = [select_secondary(sreps, d.delivery_id, r.secondary_metric, r.as_of) for d in dels]
        spend = sum((frac(d.spend_usd) for d in dels), Fraction(0))
        ostat = pool_status([o.status for o in osn])
        outcomes = sum((o.value or 0) for o in osn) if ostat in (CONFIRMED, PARTIAL) else None
        val: float | None = None
        if outcomes is not None:
            if r.objective == "cost_per_outcome":
                val = _r2(spend / outcomes) if outcomes else None
            elif r.objective == "max_confirmed_outcomes":
                val = outcomes
            elif r.objective == "net_value":
                u = facts.unit_value(dels[0].scope_id, dels[0].ad_id)
                val = None if u is None else _r2(outcomes * u - spend)
        sstat = pool_status([s.status for s in ssn])
        rate = None
        if sstat == CONFIRMED:
            den = sum(s.denominator or 0 for s in ssn)
            rate = _r2(Fraction(100 * sum(s.numerator or 0 for s in ssn), den)) if den else None
        out[arm] = ArmFact(arm, tuple(d.delivery_id for d in dels), val, ostat, outcomes, spend, rate, sstat,
                           tuple(sorted({d.ad_id for d in dels})))
    return out


def as_dict(x: Any) -> dict:
    return x if isinstance(x, dict) else {}
