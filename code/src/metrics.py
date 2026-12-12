from __future__ import annotations

from collections import defaultdict
from typing import Any


def latest_by_delivery(reports: list[dict[str, Any]], as_of: str) -> dict[str, dict[str, Any]]:
    visible: dict[str, dict[str, Any]] = {}
    for report in reports:
        if report["reported_on"] <= as_of:
            current = visible.get(report["delivery_id"])
            if current is None or (report["reported_on"], report["report_id"]) >= (
                current["reported_on"], current["report_id"]
            ):
                visible[report["delivery_id"]] = report
    return visible


def funnel_summary(reports: list[dict[str, Any]], as_of: str) -> tuple[list[dict[str, Any]], list[str]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for report in reports:
        if report["stage"] == "funnel":
            grouped[report["event"]].append(report)
    results: list[dict[str, Any]] = []
    refs: list[str] = []
    for event, event_reports in sorted(grouped.items()):
        latest = latest_by_delivery(event_reports, as_of)
        expected = len({row["delivery_id"] for row in event_reports})
        known = [
            row for row in latest.values()
            if row["count"] is not None and not (row["settles_on"] and row["settles_on"] > as_of)
        ]
        if len(known) == expected:
            status = "confirmed"
            count = sum(int(row["count"]) for row in known)
        elif known:
            status = "partial_window"
            count = sum(int(row["count"]) for row in known)
        else:
            status = "pending" if any(
                row["reported_on"] > as_of
                or (row["settles_on"] is not None and row["settles_on"] > as_of)
                for row in event_reports
            ) else "unavailable"
            count = None
        refs.extend(row["report_id"] for row in known)
        results.append({"event": event, "count": count, "status": status})
    return results, refs


def aggregate_placement(
    deliveries: list[dict[str, Any]],
    outcome_reports: list[dict[str, Any]],
    secondary_reports: list[dict[str, Any]],
    *,
    request: Any,
) -> dict[str, Any]:
    as_of = request.as_of
    outcome_by_id = latest_by_delivery(outcome_reports, as_of)
    secondary_by_id = latest_by_delivery(secondary_reports, as_of)
    spend = sum(float(row["spend_usd"]) for row in deliveries)
    known_outcomes = 0
    outcome_state = "confirmed"
    outcome_refs: list[str] = []
    for delivery in deliveries:
        report = outcome_by_id.get(delivery["delivery_id"])
        if report is None:
            future = any(
                item["delivery_id"] == delivery["delivery_id"] and item["reported_on"] > as_of
                for item in outcome_reports
            )
            outcome_state = _worse_state(outcome_state, "pending" if future else "unavailable")
            continue
        outcome_refs.append(report["report_id"])
        if report["count"] is None:
            outcome_state = _worse_state(outcome_state, "pending" if report["settles_on"] else "unavailable")
        elif report["settles_on"] and report["settles_on"] > as_of:
            outcome_state = _worse_state(outcome_state, "partial_window")
        else:
            known_outcomes += int(report["count"])

    numerators = 0
    denominators = 0
    secondary_state = "confirmed"
    secondary_refs: list[str] = []
    for delivery in deliveries:
        report = secondary_by_id.get(delivery["delivery_id"])
        if report is None:
            future = any(
                item["delivery_id"] == delivery["delivery_id"] and item["reported_on"] > as_of
                for item in secondary_reports
            )
            secondary_state = _worse_state(secondary_state, "pending" if future else "unavailable")
            continue
        secondary_refs.append(report["report_id"])
        if report["numerator"] is None or report["denominator"] is None:
            secondary_state = _worse_state(secondary_state, "pending" if report["settles_on"] else "unavailable")
        elif report["settles_on"] and report["settles_on"] > as_of:
            secondary_state = _worse_state(secondary_state, "partial_window")
        else:
            numerators += int(report["numerator"])
            denominators += int(report["denominator"])

    if denominators <= 0:
        secondary_value = None
        if secondary_state == "confirmed":
            secondary_state = "unavailable"
    else:
        secondary_value = numerators * 100.0 / denominators
    meets_limit: bool | None = None
    if secondary_state == "confirmed" and secondary_value is not None:
        if request.secondary_operator == "<=":
            meets_limit = secondary_value <= request.secondary_limit_pct
        else:
            meets_limit = secondary_value >= request.secondary_limit_pct

    primary_value: float | None = None
    primary_name = request.objective
    primary_state = outcome_state
    if outcome_state == "confirmed":
        if request.objective == "cost_per_outcome":
            primary_name = "cost_per_outcome"
            if known_outcomes > 0:
                primary_value = spend / known_outcomes
            else:
                primary_state = "unavailable"
        elif request.objective == "net_value":
            primary_name = "net_contribution_usd"
            if request.outcome_value_usd is not None:
                primary_value = known_outcomes * (
                    request.outcome_value_usd - (request.incentive_cost_usd or 0.0)
                ) - spend
            else:
                primary_state = "unavailable"
        else:
            primary_name = "confirmed_outcomes"
            primary_value = float(known_outcomes)
    return {
        "spend": spend,
        "outcomes": known_outcomes if outcome_state != "unavailable" else None,
        "outcome_state": outcome_state,
        "outcome_refs": outcome_refs,
        "primary_name": primary_name,
        "primary_value": primary_value,
        "primary_state": primary_state,
        "secondary_value": secondary_value,
        "secondary_state": secondary_state,
        "secondary_numerator": numerators if denominators else None,
        "secondary_denominator": denominators if denominators else None,
        "meets_limit": meets_limit,
        "secondary_refs": secondary_refs,
    }


def _worse_state(current: str, new: str) -> str:
    order = {"confirmed": 0, "partial_window": 1, "pending": 2, "unavailable": 3}
    return new if order[new] > order[current] else current
