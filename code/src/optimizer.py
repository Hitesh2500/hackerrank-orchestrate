from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from .creative_analyzer import assess_local_creative, resolve_creative_handoff
from .metrics import aggregate_placement, funnel_summary


def build_candidates(database: Any, request: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    scopes = database.scopes(request.case_id)
    scope_ids = [scope["scope_id"] for scope in scopes]
    deliveries = database.deliveries(scope_ids, request.as_of)
    ads = database.ads()
    limits = database.limits(scope_ids, request.as_of)
    latest_limits: dict[tuple[str, str], dict[str, Any]] = {}
    limits_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for limit in limits:
        latest_limits[(limit["scope_id"], limit["ad_id"])] = limit
        limits_by_scope[limit["scope_id"]].append(limit)

    scopes_by_id = {scope["scope_id"]: scope for scope in scopes}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for delivery in deliveries:
        ad = ads.get(delivery["ad_id"])
        if delivery["scope_id"] in scopes_by_id and ad and ad["campaign_id"] == request.campaign_id and ad["ad_source"] == "campaign":
            grouped[(delivery["scope_id"], delivery["ad_id"])].append(delivery)

    candidates: list[dict[str, Any]] = []
    for (scope_id, ad_id), group in grouped.items():
        ids = [row["delivery_id"] for row in group]
        all_outcome_reports = database.all_outcome_reports(ids)
        funnel_steps, funnel_refs = funnel_summary(all_outcome_reports, request.as_of)
        outcome_reports = [
            row for row in all_outcome_reports
            if row["event"] == request.success_event
        ]
        secondary_reports = database.secondary_reports(ids, request.secondary_metric)
        metric = aggregate_placement(group, outcome_reports, secondary_reports, request=request)
        metric["funnel_steps"] = funnel_steps
        metric["funnel_refs"] = funnel_refs
        cap_row = latest_limits.get((scope_id, ad_id))
        scope_cap = scopes_by_id[scope_id]["max_spend_usd"]
        caps = [float(x) for x in (scope_cap, cap_row["max_spend_usd"] if cap_row else None) if x is not None]
        capacity_spend_cap = None
        if cap_row and cap_row["remaining_capacity"] is not None:
            if metric["outcomes"] and metric["spend"] > 0:
                capacity_spend_cap = int(cap_row["remaining_capacity"]) * metric["spend"] / metric["outcomes"]
            else:
                capacity_spend_cap = 0.0
        ad_caps = [
            float(cap_row["max_spend_usd"]) if cap_row and cap_row["max_spend_usd"] is not None else None,
            capacity_spend_cap,
        ]
        ad_caps = [value for value in ad_caps if value is not None]
        ad_cap = min(ad_caps) if ad_caps else None
        cap = min([*caps, *ad_caps]) if caps or ad_caps else None
        metric.update({
            "scope_id": scope_id,
            "ad_id": ad_id,
            "deliveries": group,
            "ad": ads[ad_id],
            "scope": scopes_by_id[scope_id],
            "scope_eligible": scopes_by_id[scope_id]["eligible"] == 1,
            "limit": cap_row,
            "cap": cap,
            "scope_cap": float(scope_cap) if scope_cap is not None else None,
            "ad_cap": ad_cap,
            "capacity_spend_cap": capacity_spend_cap,
        })
        creative_handoff = resolve_creative_handoff(cap_row, limits_by_scope[scope_id])
        metric["creative_handoff"] = creative_handoff
        metric["creative_clearance"] = assess_local_creative({**metric, "limit": creative_handoff})
        candidates.append(metric)

    candidates.sort(key=lambda item: (item["scope_id"], item["ad_id"]))
    return scopes, deliveries, candidates


def allocate(request: Any, candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    ranked: list[tuple[float, dict[str, Any]]] = []
    for candidate in candidates:
        clearance = candidate.get("creative_clearance", {})
        if clearance.get("status") == "rejected" or (
            clearance.get("requires_clearance") and clearance.get("status") != "approved"
        ):
            continue
        if not candidate["scope_eligible"]:
            continue
        if candidate["primary_state"] != "confirmed" or candidate["outcome_state"] != "confirmed":
            continue
        if candidate["secondary_state"] != "confirmed" or candidate["meets_limit"] is not True:
            continue
        spend = candidate["spend"]
        outcomes = candidate["outcomes"] or 0
        if spend <= 0 or outcomes <= 0:
            continue
        if request.objective == "net_value":
            score = (candidate["primary_value"] or 0.0) / spend
            if score <= 0:
                continue
        else:
            score = outcomes / spend
        ranked.append((score, candidate))

    ranked.sort(key=lambda item: (-item[0], item[1]["scope_id"], item[1]["ad_id"]))
    remaining = round(request.budget_usd, 2)
    scope_spend: dict[str, float] = defaultdict(float)
    placement_spend: dict[tuple[str, str], float] = defaultdict(float)
    allocations: list[dict[str, Any]] = []
    for _, candidate in ranked:
        if remaining <= 0:
            break
        scope_cap = candidate["scope_cap"]
        ad_cap = candidate["ad_cap"]
        scope_room = max(0.0, scope_cap - scope_spend[candidate["scope_id"]]) if scope_cap is not None else remaining
        pair = (candidate["scope_id"], candidate["ad_id"])
        ad_room = max(0.0, ad_cap - placement_spend[pair]) if ad_cap is not None else remaining
        amount = min(remaining, scope_room, ad_room)
        amount = round(amount, 2)
        if amount <= 0:
            continue
        allocations.append({
            "ad_variant_id": candidate["ad_id"],
            "scope": {"scope_id": candidate["scope_id"]},
            "allocation_usd": amount,
        })
        remaining = round(remaining - amount, 2)
        scope_spend[candidate["scope_id"]] += amount
        placement_spend[pair] += amount
    allocations.sort(key=lambda item: (item["scope"]["scope_id"], item["ad_variant_id"]))
    return allocations, remaining


def decision_metrics(candidates: list[dict[str, Any]], request: Any) -> list[dict[str, Any]]:
    entries = []
    for candidate in candidates:
        primary = {
            "name": candidate["primary_name"],
            "value": _round(candidate["primary_value"]),
            "unit": "USD" if candidate["primary_name"] in {"cost_per_outcome", "net_contribution_usd"} else "count",
            "status": candidate["primary_state"],
        }
        if candidate["primary_name"] == "cost_per_outcome":
            primary["spend_usd"] = _round(candidate["spend"])
            primary["qualifying_outcomes"] = (
                None if candidate["outcome_state"] == "pending" else candidate["outcomes"]
            )
            primary["cost_per_outcome_usd"] = (
                _round(candidate["primary_value"])
                if candidate["outcome_state"] == "confirmed" else None
            )
            primary["outcomes_per_100_spend"] = (
                _round((candidate["outcomes"] or 0) * 100 / candidate["spend"])
                if candidate["outcome_state"] == "confirmed" and candidate["spend"] > 0 else None
            )
        elif candidate["primary_name"] == "net_contribution_usd":
            primary["observed_spend_usd"] = _round(candidate["spend"])
            primary["qualifying_outcomes"] = (
                None if candidate["outcome_state"] == "pending" else candidate["outcomes"]
            )
            primary["cost_per_outcome_usd"] = (
                _round(candidate["spend"] / candidate["outcomes"])
                if candidate["outcome_state"] == "confirmed" and candidate["outcomes"] else None
            )
            primary["net_contribution_per_dollar"] = (
                _round((candidate["primary_value"] or 0) / candidate["spend"])
                if candidate["primary_state"] == "confirmed" and candidate["spend"] > 0 else None
            )
        else:
            primary["cost_per_outcome_usd"] = (
                _round(candidate["spend"] / candidate["outcomes"])
                if candidate["outcome_state"] == "confirmed" and candidate["outcomes"] and candidate["spend"] > 0 else None
            )
        if candidate["funnel_steps"]:
            primary["funnel_steps"] = candidate["funnel_steps"]
        if candidate["limit"] and candidate["limit"]["remaining_capacity"] is not None:
            primary["remaining_capacity_outcomes"] = candidate["limit"]["remaining_capacity"]
            primary["capacity_implied_spend_cap_usd"] = _round(candidate["capacity_spend_cap"])
        secondary = {
            "name": request.secondary_metric,
            "value": _round(candidate["secondary_value"]) if candidate["secondary_state"] != "pending" else None,
            "unit": "percent",
            "status": candidate["secondary_state"],
            "operator": request.secondary_operator,
            "limit": request.secondary_limit_pct,
            "meets_limit": candidate["meets_limit"],
        }
        if candidate["secondary_state"] != "pending" and candidate["secondary_numerator"] is not None:
            secondary["numerator"] = candidate["secondary_numerator"]
            secondary["denominator"] = candidate["secondary_denominator"]
            denominator = candidate["secondary_denominator"]
            threshold_count = request.secondary_limit_pct * denominator / 100
            if request.secondary_operator == "<=":
                secondary["maximum_numerator_at_limit"] = math.floor(threshold_count + 1e-10)
                if any(term in request.question.casefold() for term in ("one additional", "one more", "second ", "extra ")):
                    stressed = candidate["secondary_numerator"] + 1
                    secondary["one_additional_event_value"] = round(stressed * 100 / denominator, 2)
                    secondary["one_additional_event_meets_limit"] = stressed <= secondary["maximum_numerator_at_limit"]
            else:
                secondary["minimum_numerator_at_limit"] = math.ceil(threshold_count - 1e-10)
        entries.append({
            "ad_variant_id": candidate["ad_id"],
            "scope": {"scope_id": candidate["scope_id"]},
            "primary": primary,
            "secondary": secondary,
            "creative_clearance": candidate.get("creative_clearance"),
        })
    return entries


def _round(value: float | None) -> float | None:
    return round(value, 2) if value is not None else None
