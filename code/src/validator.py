from __future__ import annotations

import json
from typing import Any


OUTPUT_FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_FIELDS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def validate_plan(plan: dict[str, Any], request: Any) -> list[str]:
    errors: list[str] = []
    if plan.get("case_id") != request.case_id:
        errors.append("case_id does not match request")
    for field in JSON_FIELDS:
        value = plan.get(field)
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            errors.append(f"{field} must be an array of objects")
    allocations = plan.get("allocations_json", [])
    total = 0.0
    for item in allocations:
        amount = item.get("allocation_usd")
        if not isinstance(amount, (int, float)) or amount < 0:
            errors.append("allocation amount must be a nonnegative number")
        else:
            total += amount
        if not item.get("ad_variant_id") or not item.get("scope", {}).get("scope_id"):
            errors.append("allocation must identify an ad and scope")
    if total - request.budget_usd > 0.001:
        errors.append("allocations exceed request budget")
    try:
        unallocated = float(plan["unallocated_budget_usd"])
        if abs(total + unallocated - request.budget_usd) > 0.011:
            errors.append("allocations and unallocated budget do not reconcile")
    except (KeyError, TypeError, ValueError):
        errors.append("unallocated_budget_usd must be numeric")
    for item in plan.get("decision_metrics_json", []):
        secondary = item.get("secondary", {})
        if secondary.get("status") != "confirmed" and secondary.get("meets_limit") is not None:
            errors.append("non-confirmed secondary metric must have meets_limit=null")
        if secondary.get("status") == "confirmed" and secondary.get("value") is None:
            errors.append("confirmed secondary metric cannot have a null value")
    if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
        errors.append("rationale must be nonempty")
    return errors


def parse_json_cell(value: str, field: str) -> list[dict[str, Any]]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise ValueError(f"{field} must contain a JSON array of objects")
    return parsed
