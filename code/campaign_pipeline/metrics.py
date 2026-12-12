from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_EVEN
from typing import Any, Iterable

from .models import CaseEvidence


_CENT = Decimal("0.01")
_PER_AD_VALUE = re.compile(
    r"\$(\d+(?:\.\d{1,2})?)\s+(?:per qualifying unit\s+)?for\s+(ad_[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_SIGNED_BOOKING_TERMS = re.compile(
    r"Signed account finance terms for this full "
    r"\$([0-9]+(?:\.[0-9]{1,2})?) booking\.\s*"
    r"Contribution is \$([0-9]+(?:\.[0-9]{1,2})?) per qualifying order, "
    r"after merchandise and fulfillment costs and before the per-order "
    r"incentive\.\s*Use these terms for this reservation only\.",
    re.IGNORECASE,
)
_LIMIT_OPERATORS = {
    "<": lambda value, limit: value < limit,
    "<=": lambda value, limit: value <= limit,
    "==": lambda value, limit: value == limit,
    "!=": lambda value, limit: value != limit,
    ">": lambda value, limit: value > limit,
    ">=": lambda value, limit: value >= limit,
}


def _decimal(value: Any, *, field: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Expected a numeric value in {field}, got {value!r}")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric value in {field}: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Non-finite numeric value in {field}: {value!r}")
    return result


def _as_of(value: Any, *, field: str, cutoff: date) -> bool:
    if not isinstance(value, str):
        raise ValueError(f"Expected ISO date in {field}, got {value!r}")
    try:
        record_date = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in {field}: {value!r}") from exc
    return record_date <= cutoff


def _latest_by(
    rows: Iterable[dict[str, Any]],
    *,
    group_fields: tuple[str, ...],
    cutoff: date,
    table: str,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not _as_of(row["reported_on"], field=f"{table}.reported_on", cutoff=cutoff):
            continue
        key = tuple(row[field] for field in group_fields)
        grouped[key].append(row)

    return {
        key: max(
            candidates,
            key=lambda row: (row["reported_on"], str(row["report_id"])),
        )
        for key, candidates in grouped.items()
    }


def _usable_outcome_reports(
    reports: Iterable[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    # These exports explicitly include duplicates or pending checks and are not
    # the reconciled outcome measurement used for campaign decisions.
    return tuple(
        row
        for row in reports
        if not any(
            marker in str(row.get("measurement_definition") or "").casefold()
            for marker in ("dashboard placeholder", "operational dashboard export")
        )
    )


def _aggregate_outcomes(
    delivery_ids: tuple[str, ...],
    latest_reports: dict[tuple[Any, ...], dict[str, Any]],
) -> tuple[int | None, str]:
    reports = [
        latest_reports.get(("outcome", delivery_id))
        for delivery_id in delivery_ids
    ]
    present = [report for report in reports if report is not None]
    if any(report["count"] is None for report in present):
        return None, "pending"
    if len(present) != len(delivery_ids):
        return None, "unavailable"

    count = 0
    partial_window = False
    for report in present:
        value = _decimal(report["count"], field="outcome_reports.count")
        if value != value.to_integral_value():
            raise ValueError(f"Expected integer outcome count, got {value}")
        count += int(value)
        definition = str(report.get("measurement_definition") or "").casefold()
        partial_window = partial_window or "final day is incomplete" in definition

    return count, "partial_window" if partial_window else "confirmed"


def _aggregate_secondary(
    delivery_ids: tuple[str, ...],
    latest_reports: dict[tuple[Any, ...], dict[str, Any]],
) -> tuple[int | None, int | None, str]:
    reports = [
        latest_reports.get((delivery_id,))
        for delivery_id in delivery_ids
    ]
    present = [report for report in reports if report is not None]
    if any(report["numerator"] is None for report in present):
        return None, None, "pending"
    if len(present) != len(delivery_ids):
        return None, None, "unavailable"
    if any(
        report["denominator"] is None
        or _decimal(report["denominator"], field="secondary_reports.denominator") == 0
        for report in present
    ):
        return None, None, "unavailable"

    windows = {report["window_days"] for report in present}
    if len(windows) > 1:
        return None, None, "unavailable"

    numerator = 0
    denominator = 0
    for report in present:
        numerator_value = _decimal(
            report["numerator"], field="secondary_reports.numerator"
        )
        denominator_value = _decimal(
            report["denominator"], field="secondary_reports.denominator"
        )
        if (
            numerator_value != numerator_value.to_integral_value()
            or denominator_value != denominator_value.to_integral_value()
        ):
            raise ValueError("Secondary report counts must be integers")
        numerator += int(numerator_value)
        denominator += int(denominator_value)

    return numerator, denominator, "confirmed"


def _request_value_for_ad(evidence: CaseEvidence, ad_id: str) -> Decimal | None:
    request = evidence.request
    if request.outcome_value_usd is not None:
        return request.outcome_value_usd

    values = {
        Decimal(value)
        for value, matched_ad in _PER_AD_VALUE.findall(request.question)
        if matched_ad.casefold() == ad_id.casefold()
    }
    return next(iter(values)) if len(values) == 1 else None


def _uses_full_booking_projection(question: str) -> bool:
    normalized = " ".join(question.casefold().split())
    return all(
        phrase in normalized
        for phrase in (
            "reservations are full-budget alternatives",
            "project whole qualifying outcomes",
            "historical outcomes per historical ad dollar",
        )
    )


def _signed_booking_projection(
    evidence: CaseEvidence,
    *,
    ad_id: str,
    scope_id: str,
    outcome_count: int | None,
    outcome_status: str,
    spend: Decimal | None,
) -> dict[str, Any] | None:
    request = evidence.request
    incentive = request.incentive_cost_usd
    if (
        outcome_status != "confirmed"
        or outcome_count is None
        or spend is None
        or spend <= 0
        or incentive is None
        or incentive < 0
    ):
        return None

    terms: list[tuple[dict[str, Any], Decimal, Decimal]] = []
    for row in evidence.ad_limits:
        if (
            row.get("ad_id") != ad_id
            or row.get("scope_id") != scope_id
            or row.get("is_current") is not True
        ):
            continue
        if not _as_of(
            row["effective_on"],
            field="ad_limits.effective_on",
            cutoff=request.as_of,
        ) or not _as_of(
            row["reported_on"],
            field="ad_limits.reported_on",
            cutoff=request.as_of,
        ):
            continue

        match = _SIGNED_BOOKING_TERMS.fullmatch(
            str(row.get("reason") or "").strip()
        )
        if match is None:
            continue
        stated_price = Decimal(match.group(1))
        contribution = Decimal(match.group(2))
        reservation_price = _decimal(
            row["max_spend_usd"],
            field="ad_limits.max_spend_usd",
        )
        if reservation_price != stated_price:
            raise ValueError(
                f"Signed booking price for {row['limit_id']} does not match "
                "its active dollar limit"
            )
        if reservation_price <= 0:
            raise ValueError(
                f"Signed booking price for {row['limit_id']} must be positive"
            )
        terms.append((row, reservation_price, contribution))

    if not terms:
        return None
    if len(terms) != 1:
        raise ValueError(
            f"Multiple active signed booking terms found for {ad_id}/{scope_id}"
        )

    row, reservation_price, contribution = terms[0]
    projected_outcomes = int(
        (reservation_price * Decimal(outcome_count) / spend).to_integral_value(
            rounding=ROUND_DOWN
        )
    )
    net_contribution = (
        Decimal(projected_outcomes) * (contribution - incentive)
        - reservation_price
    )
    return {
        "reservation_price_usd": float(reservation_price),
        "historical_spend_usd": _rounded(spend),
        "historical_qualifying_outcomes": outcome_count,
        "projected_qualifying_outcomes": projected_outcomes,
        "signed_contribution_per_outcome_usd": _rounded(contribution),
        "incentive_cost_per_outcome_usd": _rounded(incentive),
        "projected_net_contribution_usd": _rounded(net_contribution),
        "source_limit_id": row["limit_id"],
    }


def _rounded(value: Decimal) -> float:
    return float(value.quantize(_CENT, rounding=ROUND_HALF_EVEN))


def calculate_decision_metrics(evidence: CaseEvidence) -> list[dict[str, Any]]:
    """Calculate historical primary and secondary metrics from cutoff evidence."""
    request = evidence.request
    if request.objective not in {
        "cost_per_outcome",
        "max_confirmed_outcomes",
        "net_value",
    }:
        raise ValueError(f"Unsupported primary objective: {request.objective!r}")
    try:
        compare_limit = _LIMIT_OPERATORS[request.secondary_operator]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported secondary operator: {request.secondary_operator!r}"
        ) from exc

    cutoff = request.as_of
    client_ad_ids = {
        row["ad_id"] for row in evidence.ads if row.get("ad_source") != "peer"
    }
    eligible_scope_ids = {
        row["scope_id"] for row in evidence.case_scopes if row["eligible"] == 1
    }
    deliveries_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for delivery in evidence.deliveries:
        if "case_scope" not in delivery.get("evidence_roles", ()):
            continue
        if delivery["ad_id"] not in client_ad_ids:
            continue
        if delivery["scope_id"] not in eligible_scope_ids:
            continue
        if not _as_of(
            delivery["delivery_date"],
            field="delivery_report.delivery_date",
            cutoff=cutoff,
        ):
            continue
        deliveries_by_pair[(delivery["ad_id"], delivery["scope_id"])].append(delivery)

    outcome_rows = []
    for row in _usable_outcome_reports(evidence.outcome_reports):
        if row["event"] != request.success_event or row["stage"] != "outcome":
            continue
        if _as_of(
            row["reported_on"],
            field="outcome_reports.reported_on",
            cutoff=cutoff,
        ):
            outcome_rows.append(row)
    latest_outcomes = _latest_by(
        outcome_rows,
        group_fields=("stage", "delivery_id"),
        cutoff=cutoff,
        table="outcome_reports",
    )

    secondary_rows = [
        row
        for row in evidence.secondary_reports
        if row["metric"] == request.secondary_metric
        and _as_of(
            row["reported_on"],
            field="secondary_reports.reported_on",
            cutoff=cutoff,
        )
    ]
    latest_secondary = _latest_by(
        secondary_rows,
        group_fields=("delivery_id",),
        cutoff=cutoff,
        table="secondary_reports",
    )

    metrics: list[dict[str, Any]] = []
    for (ad_id, scope_id), deliveries in sorted(deliveries_by_pair.items()):
        delivery_ids = tuple(sorted({row["delivery_id"] for row in deliveries}))
        spend_values = [
            _decimal(row["spend_usd"], field="delivery_report.spend_usd")
            for row in deliveries
            if row["spend_usd"] is not None
        ]
        spend = (
            sum(spend_values, start=Decimal(0))
            if len(spend_values) == len(deliveries)
            else None
        )
        outcome_count, outcome_status = _aggregate_outcomes(
            delivery_ids, latest_outcomes
        )

        primary_value: float | int | None
        primary_status = outcome_status
        booking_projection: dict[str, Any] | None = None
        if outcome_count is None:
            primary_value = None
        elif request.objective == "max_confirmed_outcomes":
            primary_value = outcome_count
        elif request.objective == "cost_per_outcome":
            if outcome_count == 0 or spend is None:
                primary_value = None
                primary_status = "unavailable"
            else:
                primary_value = _rounded(spend / Decimal(outcome_count))
        elif _uses_full_booking_projection(request.question):
            booking_projection = _signed_booking_projection(
                evidence,
                ad_id=ad_id,
                scope_id=scope_id,
                outcome_count=outcome_count,
                outcome_status=outcome_status,
                spend=spend,
            )
            if booking_projection is None:
                primary_value = None
                primary_status = "unavailable"
            else:
                primary_value = booking_projection[
                    "projected_net_contribution_usd"
                ]
                primary_status = "projected"
        else:
            booking_projection = None
            unit_value = _request_value_for_ad(evidence, ad_id)
            if unit_value is None or spend is None:
                primary_value = None
                primary_status = "unavailable"
            else:
                incentive = request.incentive_cost_usd or Decimal(0)
                primary_value = _rounded(
                    Decimal(outcome_count) * (unit_value - incentive) - spend
                )

        numerator, denominator, secondary_status = _aggregate_secondary(
            delivery_ids, latest_secondary
        )
        if numerator is None or denominator is None:
            secondary_value = None
            meets_limit: bool | None = None
        else:
            raw_rate = Decimal(numerator) * Decimal(100) / Decimal(denominator)
            secondary_value = _rounded(raw_rate)
            meets_limit = (
                compare_limit(raw_rate, request.secondary_limit_pct)
                if secondary_status == "confirmed"
                else None
            )

        primary: dict[str, Any] = {
            "name": request.objective,
            "value": primary_value,
            "unit": (
                "count"
                if request.objective == "max_confirmed_outcomes"
                else "USD"
            ),
            "status": primary_status,
        }
        secondary: dict[str, Any] = {
            "name": request.secondary_metric,
            "value": secondary_value,
            "unit": "percent",
            "status": secondary_status,
            "operator": request.secondary_operator,
            "limit": float(request.secondary_limit_pct),
            "meets_limit": meets_limit,
        }
        if numerator is not None and denominator is not None:
            secondary["numerator"] = numerator
            secondary["denominator"] = denominator

        metric: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "primary": primary,
            "secondary": secondary,
            "spend_usd": _rounded(spend) if spend is not None else None,
            "qualifying_outcomes": outcome_count,
        }
        if request.objective == "net_value" and _uses_full_booking_projection(
            request.question
        ):
            if booking_projection is not None:
                metric["booking_projection"] = booking_projection
        metrics.append(metric)

    return metrics
