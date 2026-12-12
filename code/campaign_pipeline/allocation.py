from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Any, Callable, Iterable

from .metrics import calculate_decision_metrics
from .models import CaseEvidence


_CENT = Decimal("0.01")
_INVALID_OUTCOME_DEFINITIONS = (
    "dashboard placeholder",
    "operational dashboard export",
)


@dataclass(frozen=True)
class EvidenceReference:
    source_id: str
    detail: str


@dataclass(frozen=True)
class Allocation:
    ad_variant_id: str
    scope_id: str
    allocation_usd: Decimal
    evidence_refs: tuple[EvidenceReference, ...]

    def to_output_record(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": float(self.allocation_usd),
        }


@dataclass(frozen=True)
class AllocationPlan:
    request_budget_usd: Decimal
    allocations: tuple[Allocation, ...]
    unallocated_budget_usd: Decimal

    def __post_init__(self) -> None:
        allocated = sum(
            (allocation.allocation_usd for allocation in self.allocations),
            start=Decimal(0),
        )
        if self.request_budget_usd < 0:
            raise ValueError("Request budget cannot be negative")
        if allocated + self.unallocated_budget_usd != self.request_budget_usd:
            raise ValueError("Allocation plan does not reconcile to request budget")
        if self.unallocated_budget_usd < 0:
            raise ValueError("Unallocated budget cannot be negative")
        if any(allocation.allocation_usd < 0 for allocation in self.allocations):
            raise ValueError("Allocation amounts cannot be negative")

    @property
    def allocations_json(self) -> list[dict[str, Any]]:
        return [allocation.to_output_record() for allocation in self.allocations]

    @property
    def evidence_refs_json(self) -> list[dict[str, str]]:
        references: list[dict[str, str]] = []
        for allocation in self.allocations:
            placement = (
                f"${allocation.allocation_usd:.2f} to {allocation.ad_variant_id} "
                f"in {allocation.scope_id}"
            )
            references.extend(
                {
                    "source_id": reference.source_id,
                    "detail": f"Supports allocation of {placement}: {reference.detail}",
                }
                for reference in allocation.evidence_refs
            )
        return references

    def to_output_fields(self) -> dict[str, Any]:
        return {
            "allocations_json": self.allocations_json,
            "unallocated_budget_usd": float(self.unallocated_budget_usd),
            "evidence_refs_json": self.evidence_refs_json,
        }


@dataclass(frozen=True)
class _Candidate:
    ad_variant_id: str
    scope_id: str
    delivery_ids: tuple[str, ...]
    rank_value: Decimal
    reservation_price_usd: Decimal | None = None
    booking_limit_id: str | None = None


def _decimal(value: Any, *, field: str, allow_none: bool = False) -> Decimal | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"Expected a numeric value in {field}, got {value!r}")
    if isinstance(value, bool):
        raise ValueError(f"Expected a numeric value in {field}, got {value!r}")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric value in {field}: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Non-finite numeric value in {field}: {value!r}")
    return result


def _visible_by(value: Any, *, field: str, cutoff: date) -> bool:
    if not isinstance(value, str):
        raise ValueError(f"Expected ISO date in {field}, got {value!r}")
    try:
        return date.fromisoformat(value) <= cutoff
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in {field}: {value!r}") from exc


def _latest_reports(
    rows: Iterable[dict[str, Any]],
    *,
    delivery_ids: set[str],
    cutoff: date,
    predicate: Callable[[dict[str, Any]], bool],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["delivery_id"] not in delivery_ids:
            continue
        if not _visible_by(row["reported_on"], field="reported_on", cutoff=cutoff):
            continue
        if not predicate(row):
            continue
        grouped.setdefault(row["delivery_id"], []).append(row)

    return {
        delivery_id: max(
            reports,
            key=lambda row: (row["reported_on"], str(row["report_id"])),
        )
        for delivery_id, reports in sorted(grouped.items())
    }


def _report_is_usable(row: dict[str, Any]) -> bool:
    definition = str(row.get("measurement_definition") or "").casefold()
    return not any(marker in definition for marker in _INVALID_OUTCOME_DEFINITIONS)


def _candidate_evidence_refs(
    evidence: CaseEvidence,
    candidate: _Candidate,
    *,
    delivery_rows: tuple[dict[str, Any], ...],
    scope_row: dict[str, Any],
    active_limits: tuple[dict[str, Any], ...],
) -> tuple[EvidenceReference, ...]:
    request = evidence.request
    delivery_ids = set(candidate.delivery_ids)
    refs: list[EvidenceReference] = []

    refs.append(
        EvidenceReference(
            source_id=request.case_id,
            detail=(
                f"Request sets the total available budget to ${request.budget_usd}."
                + (
                    f" The signed booking calculation uses a "
                    f"${request.incentive_cost_usd} per-order incentive."
                    if candidate.reservation_price_usd is not None
                    else ""
                )
            ),
        )
    )
    for delivery in delivery_rows:
        refs.append(
            EvidenceReference(
                source_id=delivery["delivery_id"],
                detail=(
                    f"Observed spend ${delivery['spend_usd']} on "
                    f"{delivery['delivery_date']} in the allocated placement."
                ),
            )
        )

    outcome_reports = _latest_reports(
        evidence.outcome_reports,
        delivery_ids=delivery_ids,
        cutoff=request.as_of,
        predicate=lambda row: (
            row["event"] == request.success_event
            and row["stage"] == "outcome"
            and _report_is_usable(row)
        ),
    )
    for row in outcome_reports.values():
        refs.append(
            EvidenceReference(
                source_id=row["report_id"],
                detail=(
                    f"Confirmed {row['count']} qualifying outcomes for "
                    f"{request.success_event}, reported {row['reported_on']}."
                ),
            )
        )

    secondary_reports = _latest_reports(
        evidence.secondary_reports,
        delivery_ids=delivery_ids,
        cutoff=request.as_of,
        predicate=lambda row: row["metric"] == request.secondary_metric,
    )
    for row in secondary_reports.values():
        refs.append(
            EvidenceReference(
                source_id=row["report_id"],
                detail=(
                    f"Confirmed {row['numerator']} of {row['denominator']} for "
                    f"{request.secondary_metric} over {row['window_days']} days."
                ),
            )
        )

    scope_cap = _decimal(
        scope_row["max_spend_usd"],
        field="case_scopes.max_spend_usd",
        allow_none=True,
    )
    scope_detail = (
        f"Eligible scope with a ${scope_cap} dollar spend cap."
        if scope_cap is not None
        else "Eligible scope; no dollar spend cap is recorded."
    )
    refs.append(EvidenceReference(source_id=candidate.scope_id, detail=scope_detail))

    for row in active_limits:
        cap = _decimal(
            row["max_spend_usd"],
            field="ad_limits.max_spend_usd",
            allow_none=True,
        )
        if row["limit_id"] == candidate.booking_limit_id:
            detail = (
                f"Active signed booking terms and dollar cap: {row['reason']} "
                f"The projected net contribution is ${candidate.rank_value:.2f} "
                f"on a ${candidate.reservation_price_usd:.2f} reservation."
            )
        else:
            detail = (
                f"Active ad/scope dollar cap is ${cap}."
                if cap is not None
                else "No dollar cap is recorded; remaining_capacity is not converted."
            )
        refs.append(EvidenceReference(source_id=row["limit_id"], detail=detail))

    return tuple(refs)


def _candidate_rank(
    metric: dict[str, Any],
    *,
    objective: str,
    delivery_ids: tuple[str, ...],
    question: str,
) -> _Candidate | None:
    primary = metric["primary"]
    secondary = metric["secondary"]
    booking_projection = metric.get("booking_projection")
    is_signed_booking = (
        objective == "net_value"
        and primary["status"] == "projected"
        and isinstance(booking_projection, dict)
    )
    if (
        (primary["status"] != "confirmed" and not is_signed_booking)
        or secondary["status"] != "confirmed"
        or secondary["meets_limit"] is not True
    ):
        return None

    outcomes = metric["qualifying_outcomes"]
    if outcomes is None or outcomes <= 0:
        return None
    spend = _decimal(metric["spend_usd"], field="decision_metrics.spend_usd")
    if spend is None or spend <= 0:
        return None

    value = _decimal(primary["value"], field="decision_metrics.primary.value")
    if value is None:
        return None
    if objective == "cost_per_outcome":
        rank_value = spend / Decimal(outcomes)
    elif objective == "max_confirmed_outcomes":
        rank_value = Decimal(outcomes) / spend
    elif objective == "net_value":
        if value <= 0:
            return None
        if is_signed_booking:
            rank_value = value
            reservation_price = _decimal(
                booking_projection["reservation_price_usd"],
                field="booking_projection.reservation_price_usd",
            )
            booking_limit_id = str(booking_projection["source_limit_id"])
        elif _net_value_per_dollar_requested(question):
            rank_value = value / spend
            reservation_price = None
            booking_limit_id = None
        else:
            rank_value = value
            reservation_price = None
            booking_limit_id = None
    else:
        raise ValueError(f"Unsupported primary objective: {objective!r}")

    return _Candidate(
        ad_variant_id=metric["ad_variant_id"],
        scope_id=metric["scope"]["scope_id"],
        delivery_ids=delivery_ids,
        rank_value=rank_value,
        reservation_price_usd=(
            reservation_price if objective == "net_value" else None
        ),
        booking_limit_id=(booking_limit_id if objective == "net_value" else None),
    )


def _net_value_per_dollar_requested(question: str) -> bool:
    normalized = " ".join(question.casefold().split())
    return (
        "per dollar" in normalized
        and any(
            phrase in normalized
            for phrase in ("contribution", "net value", "net contribution")
        )
    ) or (
        "most efficient" in normalized and "net contribution" in normalized
    )


def allocate_budget(evidence: CaseEvidence) -> AllocationPlan:
    """Allocate budget to supported eligible placements by objective rank."""
    request = evidence.request
    budget = _decimal(request.budget_usd, field="request.budget_usd")
    if budget is None or budget < 0:
        raise ValueError("Request budget must be a non-negative dollar amount")

    scope_rows = {row["scope_id"]: row for row in evidence.case_scopes}
    eligible_scope_ids = {
        scope_id
        for scope_id, row in scope_rows.items()
        if row["eligible"] == 1
    }
    scope_remaining: dict[str, Decimal | None] = {}
    for scope_id in eligible_scope_ids:
        cap = _decimal(
            scope_rows[scope_id]["max_spend_usd"],
            field="case_scopes.max_spend_usd",
            allow_none=True,
        )
        if cap is not None and cap < 0:
            raise ValueError(f"Negative scope cap for {scope_id}")
        scope_remaining[scope_id] = cap

    active_limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in evidence.ad_limits:
        if not row.get("is_current"):
            continue
        if not _visible_by(
            row["effective_on"], field="ad_limits.effective_on", cutoff=request.as_of
        ) or not _visible_by(
            row["reported_on"], field="ad_limits.reported_on", cutoff=request.as_of
        ):
            continue
        cap = _decimal(
            row["max_spend_usd"],
            field="ad_limits.max_spend_usd",
            allow_none=True,
        )
        if cap is not None and cap < 0:
            raise ValueError(
                f"Negative ad limit for {row['ad_id']} in {row['scope_id']}"
            )
        active_limits_by_pair.setdefault(
            (row["ad_id"], row["scope_id"]), []
        ).append(row)

    case_delivery_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in evidence.deliveries:
        if "case_scope" not in row.get("evidence_roles", ()):
            continue
        if row["scope_id"] not in eligible_scope_ids:
            continue
        if not _visible_by(
            row["delivery_date"],
            field="delivery_report.delivery_date",
            cutoff=request.as_of,
        ):
            continue
        case_delivery_rows.setdefault((row["ad_id"], row["scope_id"]), []).append(row)

    candidates: list[_Candidate] = []
    for metric in calculate_decision_metrics(evidence):
        key = (metric["ad_variant_id"], metric["scope"]["scope_id"])
        if key[1] not in scope_rows or key not in case_delivery_rows:
            continue
        candidate = _candidate_rank(
            metric,
            objective=request.objective,
            delivery_ids=tuple(
                sorted({row["delivery_id"] for row in case_delivery_rows[key]})
            ),
            question=request.question,
        )
        if candidate is None:
            continue
        candidates.append(candidate)

    reverse = request.objective != "cost_per_outcome"
    candidates.sort(
        key=lambda candidate: (
            -candidate.rank_value if reverse else candidate.rank_value,
            candidate.ad_variant_id,
            candidate.scope_id,
        )
    )

    remaining_budget = budget
    allocations: list[Allocation] = []
    for candidate in candidates:
        if remaining_budget <= 0:
            break
        scope_cap = scope_remaining[candidate.scope_id]
        if scope_cap is not None and scope_cap <= 0:
            continue

        limits = active_limits_by_pair.get(
            (candidate.ad_variant_id, candidate.scope_id), []
        )
        ad_caps = [
            cap
            for row in limits
            if (cap := _decimal(
                row["max_spend_usd"],
                field="ad_limits.max_spend_usd",
                allow_none=True,
            ))
            is not None
        ]
        ad_cap = min(ad_caps) if ad_caps else None
        if ad_cap is not None and ad_cap <= 0:
            continue

        if candidate.reservation_price_usd is not None:
            if (
                remaining_budget < candidate.reservation_price_usd
                or (scope_cap is not None and scope_cap < candidate.reservation_price_usd)
                or (ad_cap is not None and ad_cap < candidate.reservation_price_usd)
            ):
                continue
            amount = candidate.reservation_price_usd.quantize(
                _CENT, rounding=ROUND_DOWN
            )
        else:
            available = [remaining_budget]
            if scope_cap is not None:
                available.append(scope_cap)
            if ad_cap is not None:
                available.append(ad_cap)
            amount = min(available).quantize(_CENT, rounding=ROUND_DOWN)
        if amount <= 0:
            continue

        scope_row = scope_rows[candidate.scope_id]
        delivery_rows = tuple(
            sorted(
                (
                    row
                    for row in case_delivery_rows[
                        (candidate.ad_variant_id, candidate.scope_id)
                    ]
                    if row["delivery_id"] in candidate.delivery_ids
                ),
                key=lambda row: row["delivery_id"],
            )
        )
        active_limits = tuple(
            sorted(
                (
                    row
                    for row in limits
                    if row.get("is_current")
                    and _visible_by(
                        row["effective_on"],
                        field="ad_limits.effective_on",
                        cutoff=request.as_of,
                    )
                    and _visible_by(
                        row["reported_on"],
                        field="ad_limits.reported_on",
                        cutoff=request.as_of,
                    )
                ),
                key=lambda row: row["limit_id"],
            )
        )
        refs = _candidate_evidence_refs(
            evidence,
            candidate,
            delivery_rows=delivery_rows,
            scope_row=scope_row,
            active_limits=active_limits,
        )
        allocations.append(
            Allocation(
                ad_variant_id=candidate.ad_variant_id,
                scope_id=candidate.scope_id,
                allocation_usd=amount,
                evidence_refs=refs,
            )
        )
        remaining_budget -= amount
        if scope_cap is not None:
            scope_remaining[candidate.scope_id] = scope_cap - amount
        if candidate.reservation_price_usd is not None:
            break

    return AllocationPlan(
        request_budget_usd=budget,
        allocations=tuple(allocations),
        unallocated_budget_usd=remaining_budget,
    )
