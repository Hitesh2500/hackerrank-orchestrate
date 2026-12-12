"""Base metrics calculator (issue #8): per (scope, ad) primary + secondary metrics.

All deliveries of a (scope_id, ad_id) pair are pooled (10 pairs have two).
Report values come from :mod:`campaign_agent.engine.snapshots`, i.e. only
evidence visible at ``request.as_of``.

Primary (``request.objective``)
    ``cost_per_outcome``       sum(spend) / sum(outcomes), unit USD; 0 outcomes -> ``unavailable``/null
    ``net_value``              outcomes * (outcome_value_usd - incentive_cost_usd or 0) - spend, unit USD
    ``max_confirmed_outcomes`` sum(outcomes), unit count
    any pooled delivery pending -> primary ``pending`` (value null); no visible report -> ``unavailable``.

Secondary: ``100 * sum(numerator) / sum(denominator)`` (percent).  Any pending
numerator -> ``pending`` / null / ``meets_limit`` null; pooled denominator 0 or
missing report -> ``unavailable``.  ``<=`` / ``>=`` are inclusive (checked with
exact rational arithmetic, so a value equal to the limit passes).

This layer deliberately knows nothing about question text (minimum outcome
thresholds, restated limits, projections, value terms from the question...);
callers layer those on top of :class:`PairMetrics`, which exposes the raw sums
and the provenance ids.

Pair selection: every *eligible* client scope of the case x every ad delivered
in it (peer scopes belong to no case and are never included; ineligible scopes
are skipped; scopes with ``eligible`` NULL are skipped as well).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

from campaign_agent.data import DataStore
from campaign_agent.data.models import Delivery, Request

from .snapshots import (
    CONFIRMED,
    PARTIAL_WINDOW,
    PENDING,
    UNAVAILABLE,
    CaseSnapshots,
    OutcomeSnapshot,
    SecondarySnapshot,
    select_case_snapshots,
)

PRIMARY_UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}


def _r2(x: float) -> float:
    return round(x + 0.0, 2)


@dataclass(frozen=True, slots=True)
class PrimaryMetric:
    name: str
    value: float | int | None
    unit: str
    status: str

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "unit": self.unit, "status": self.status}


@dataclass(frozen=True, slots=True)
class SecondaryMetric:
    name: str
    value: float | None
    unit: str
    status: str
    operator: str
    limit: float
    meets_limit: bool | None
    numerator: int | None = None  # pooled; None unless all pooled numerators are known
    denominator: int | None = None

    def to_json(self, include_counts: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "value": self.value, "unit": self.unit, "status": self.status}
        if include_counts:
            d["numerator"] = self.numerator
            d["denominator"] = self.denominator
        d.update({"limit": self.limit, "operator": self.operator, "meets_limit": self.meets_limit})
        return d


@dataclass(frozen=True, slots=True)
class PairMetrics:
    ad_id: str
    scope_id: str
    spend_usd: float  # pooled spend of the visible deliveries
    qualifying_outcomes: int | None  # pooled count; None when any delivery is not confirmed
    primary: PrimaryMetric
    secondary: SecondaryMetric
    # ---- provenance (Python only; not part of the JSON) ----
    delivery_ids: tuple[str, ...] = ()
    outcome_report_ids: tuple[str, ...] = ()  # reports actually used
    secondary_report_ids: tuple[str, ...] = ()
    outcome_snapshots: tuple[OutcomeSnapshot, ...] = ()
    secondary_snapshots: tuple[SecondarySnapshot, ...] = ()
    flags: tuple[str, ...] = field(default=())  # union of snapshot flags + pooling notes
    include_counts: bool = False  # default for to_json(): emit numerator/denominator

    @property
    def key(self) -> tuple[str, str]:
        return (self.ad_id, self.scope_id)

    @property
    def source_ids(self) -> tuple[str, ...]:
        """All ids a citation may reference for this pair."""
        return self.delivery_ids + self.outcome_report_ids + self.secondary_report_ids

    def to_json(self, include_counts: bool | None = None) -> dict[str, Any]:
        if include_counts is None:
            include_counts = self.include_counts
        return {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": _r2(self.spend_usd),
            "qualifying_outcomes": self.qualifying_outcomes,
            "primary": self.primary.to_json(),
            "secondary": self.secondary.to_json(include_counts),
        }


# --------------------------------------------------------------------------
def _meets(num: int, den: int, op: str, limit: float) -> bool:
    rate = Fraction(100 * num, den)
    lim = Fraction(str(limit))
    if op == "<=":
        return rate <= lim
    if op == ">=":
        return rate >= lim
    if op == "<":
        return rate < lim
    if op == ">":
        return rate > lim
    raise ValueError(f"unsupported operator {op!r}")


def _pool_status(statuses: list[str]) -> str:
    if PENDING in statuses:
        return PENDING
    if UNAVAILABLE in statuses:
        return UNAVAILABLE
    if PARTIAL_WINDOW in statuses:
        return PARTIAL_WINDOW
    return CONFIRMED


def compute_pair(
    request: Request,
    ad_id: str,
    scope_id: str,
    deliveries: list[Delivery],
    snaps: CaseSnapshots,
    *,
    include_counts: bool = False,
) -> PairMetrics:
    """Metrics for one (scope, ad) pair from its (already as_of-visible) deliveries."""
    spend = sum(d.spend_usd for d in deliveries)
    osn = tuple(snaps.outcomes[d.delivery_id] for d in deliveries)
    ssn = tuple(snaps.secondaries[d.delivery_id] for d in deliveries)

    # ---- primary ----
    pstatus = _pool_status([o.status for o in osn])
    outcomes: int | None = None
    value: float | int | None = None
    if pstatus in (CONFIRMED, PARTIAL_WINDOW):
        outcomes = sum(o.value or 0 for o in osn)
        obj = request.objective
        if obj == "cost_per_outcome":
            if outcomes == 0:
                pstatus, value = UNAVAILABLE, None
            else:
                value = _r2(spend / outcomes)
        elif obj == "net_value":
            if request.outcome_value_usd is None:
                pstatus, value = UNAVAILABLE, None
            else:
                unit_value = request.outcome_value_usd - (request.incentive_cost_usd or 0.0)
                value = _r2(outcomes * unit_value - spend)
        elif obj == "max_confirmed_outcomes":
            value = outcomes
        else:
            raise ValueError(f"unsupported objective {obj!r}")
    primary = PrimaryMetric(
        request.objective, value, PRIMARY_UNITS.get(request.objective, "USD"), pstatus
    )

    # ---- secondary ----
    sstatus = _pool_status([s.status for s in ssn])
    num = den = None
    rate: float | None = None
    meets: bool | None = None
    if sstatus == CONFIRMED:
        num = sum(s.numerator or 0 for s in ssn)
        den = sum(s.denominator or 0 for s in ssn)
        if den == 0:
            sstatus, num, den = UNAVAILABLE, None, None
        else:
            rate = _r2(100 * num / den)
            meets = _meets(num, den, request.secondary_operator, request.secondary_limit_pct)
    secondary = SecondaryMetric(
        request.secondary_metric, rate, "percent", sstatus, request.secondary_operator,
        request.secondary_limit_pct, meets, num, den,
    )

    flags: list[str] = []
    for s in (*osn, *ssn):
        for f in s.flags:
            if f not in flags:
                flags.append(f)
    if len(deliveries) > 1:
        flags.append("pooled_deliveries")
    return PairMetrics(
        ad_id=ad_id,
        scope_id=scope_id,
        spend_usd=_r2(spend),
        qualifying_outcomes=outcomes,
        primary=primary,
        secondary=secondary,
        delivery_ids=tuple(d.delivery_id for d in deliveries),
        outcome_report_ids=tuple(i for o in osn for i in o.used_report_ids),
        secondary_report_ids=tuple(i for s in ssn for i in s.used_report_ids),
        outcome_snapshots=osn,
        secondary_snapshots=ssn,
        flags=tuple(flags),
        include_counts=include_counts,
    )


def compute_case_metrics(
    store: DataStore,
    request: Request,
    *,
    include_counts: bool = False,
    outcome_value_usd: float | None = None,
) -> list[PairMetrics]:
    """Metrics for every (eligible client scope, delivered ad) pair of the case.

    ``include_counts`` makes ``PairMetrics.to_json()`` emit the pooled
    ``numerator``/``denominator`` in ``secondary`` (counts are always kept on the
    Python object).  ``outcome_value_usd`` overrides ``request.outcome_value_usd``
    for ``net_value`` (16 scored net_value requests leave it blank and state the
    value elsewhere - brief/question/limits - so the caller layers it in; without
    any value the primary is ``unavailable``).  Order: scopes by id, ads in
    first-delivery order.
    """
    if outcome_value_usd is not None:
        request = replace(request, outcome_value_usd=outcome_value_usd)
    b = store.case_bundle(request.case_id)
    snaps = select_case_snapshots(request, b.deliveries, b.outcome_reports, b.secondary_reports)
    eligible = [s.scope_id for s in b.scopes if s.eligible]
    visible = set(snaps.outcomes)
    out: list[PairMetrics] = []
    for sid in eligible:
        by_ad: dict[str, list[Delivery]] = {}
        for d in b.deliveries:
            if d.scope_id == sid and d.delivery_id in visible:
                by_ad.setdefault(d.ad_id, []).append(d)
        for ad_id, dels in by_ad.items():
            out.append(compute_pair(request, ad_id, sid, dels, snaps, include_counts=include_counts))
    return out


def metrics_to_json(pairs: list[PairMetrics], *, include_counts: bool | None = None) -> list[dict[str, Any]]:
    """``decision_metrics_json`` array for the given pairs."""
    return [p.to_json(include_counts) for p in pairs]
