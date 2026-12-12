from __future__ import annotations

import math
import re
from typing import Any

from src.creative_analyzer import assess_local_creative, resolve_creative_handoff


_VISUAL_REQUEST_MARKERS = (
    "actual image",
    "actual product image",
    "actual shoe still",
    "actual still",
    "image as served",
    "which image",
    "visual cue",
    "delivered artwork",
    "delivered safety artwork",
    "delivered cut",
    "served cut",
    "actual cut",
    "clip itself",
    "video viewers received",
    "playback window",
    "what actually played",
    "what actually ran",
    "portion that actually ran",
    "portion viewers saw",
    "what the two delivered",
    "thumbnails",
    "cover",
    "screen that actually",
    "opening frame",
    "actual frame",
    "actual visual",
)


def assess_case(
    request: Any,
    output: dict[str, Any],
    scopes: dict[str, dict[str, Any]],
    ads: dict[str, dict[str, Any]],
    limits: dict[tuple[str, str], dict[str, Any]],
    source_ids: set[str],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    scope_ids = {scope_id for scope_id, row in scopes.items() if row.get("case_id") == request.case_id}
    request_metrics = {
        (row.get("ad_variant_id"), row.get("scope", {}).get("scope_id")): row
        for row in output.get("decision_metrics_json", [])
    }
    total = 0.0
    by_scope: dict[str, float] = {}
    by_pair: dict[tuple[str, str], float] = {}
    for allocation in output.get("allocations_json", []):
        ad_id = allocation.get("ad_variant_id")
        scope_id = allocation.get("scope", {}).get("scope_id")
        amount = allocation.get("allocation_usd")
        total += amount if isinstance(amount, (int, float)) else 0
        if isinstance(amount, (int, float)) and scope_id:
            by_scope[scope_id] = by_scope.get(scope_id, 0.0) + amount
            pair = (scope_id, ad_id)
            by_pair[pair] = by_pair.get(pair, 0.0) + amount
        if scope_id not in scope_ids or scopes[scope_id].get("eligible") != 1:
            reasons.append(f"FAIL: allocation references noneligible or out-of-case scope {scope_id}")
        if not ads.get(ad_id) or ads[ad_id].get("campaign_id") != request.campaign_id or ads[ad_id].get("ad_source") != "campaign":
            reasons.append(f"FAIL: ad {ad_id} is not a client ad for {request.campaign_id}")
        metric = request_metrics.get((ad_id, scope_id))
        if not metric:
            reasons.append(f"FAIL: allocation {ad_id}/{scope_id} has no decision metrics")
        else:
            primary = metric.get("primary", {})
            secondary = metric.get("secondary", {})
            if primary.get("status") != "confirmed":
                reasons.append(f"FAIL: allocation {ad_id}/{scope_id} lacks confirmed primary evidence")
            if secondary.get("status") != "confirmed" or secondary.get("meets_limit") is not True:
                reasons.append(f"FAIL: allocation {ad_id}/{scope_id} does not prove the secondary limit")
            elif secondary.get("value") is not None:
                meets = (
                    secondary["value"] <= request.secondary_limit_pct
                    if request.secondary_operator == "<="
                    else secondary["value"] >= request.secondary_limit_pct
                )
                if meets is not True:
                    reasons.append(f"FAIL: secondary metric for {ad_id}/{scope_id} contradicts its limit check")
        pair_limit = limits.get((scope_id, ad_id))
        if metric and ads.get(ad_id):
            scope_limits = [row for (limit_scope, _), row in limits.items() if limit_scope == scope_id]
            handoff = resolve_creative_handoff(pair_limit, scope_limits)
            reviewed = assess_local_creative({"ad": ads[ad_id], "limit": handoff})
            saved_review = metric.get("creative_clearance") or {}
            if reviewed["status"] == "rejected" or (
                reviewed.get("requires_clearance") and reviewed["status"] != "approved"
            ):
                reasons.append(f"FAIL: allocation {ad_id}/{scope_id} lacks verified clearance for a constrained creative")
            if (
                saved_review.get("status") != reviewed["status"]
                or saved_review.get("asset") != reviewed["asset"]
                or saved_review.get("requires_clearance") != reviewed.get("requires_clearance")
                or saved_review.get("approval_source_id") != reviewed["approval_source_id"]
            ):
                reasons.append(f"FAIL: creative-clearance evidence for {ad_id}/{scope_id} is inconsistent")
        if pair_limit and pair_limit.get("max_spend_usd") is not None and by_pair.get((scope_id, ad_id), 0.0) - pair_limit["max_spend_usd"] > 0.011:
            reasons.append(f"FAIL: allocation {ad_id}/{scope_id} exceeds its ad-specific cap")
        if pair_limit and pair_limit.get("remaining_capacity") is not None and metric:
            capacity_cap = metric.get("primary", {}).get("capacity_implied_spend_cap_usd")
            if capacity_cap is not None and by_pair.get((scope_id, ad_id), 0.0) - capacity_cap > 0.011:
                reasons.append(f"FAIL: allocation {ad_id}/{scope_id} exceeds its capacity-implied spend cap")
    for scope_id, amount in by_scope.items():
        scope_cap = scopes[scope_id].get("max_spend_usd")
        if scope_cap is not None and amount - scope_cap > 0.011:
            reasons.append(f"FAIL: allocations exceed scope cap for {scope_id}")
    if total - request.budget_usd > 0.011:
        reasons.append("FAIL: total allocations exceed request budget")
    if abs(total + float(output.get("unallocated_budget_usd", -1)) - request.budget_usd) > 0.011:
        reasons.append("FAIL: budget does not reconcile")
    for recommendation in output.get("creative_recommendations_json", []):
        pair = (recommendation.get("scope_id"), recommendation.get("ad_variant_id"))
        if output.get("allocations_json") and recommendation.get("scope_id") and by_pair.get(pair, 0.0) <= 0:
            reasons.append(f"FAIL: creative recommendation targets an unfunded placement {pair[1]}/{pair[0]}")
    if not output.get("evidence_refs_json"):
        reasons.append("FAIL: no evidence references")
    referenced = {item.get("source_id") for item in output.get("evidence_refs_json", [])}
    unknown = sorted(source_id for source_id in referenced if source_id not in source_ids)
    if unknown:
        reasons.append(f"FAIL: unknown evidence source IDs: {', '.join(unknown[:5])}")
    for metric in output.get("decision_metrics_json", []):
        primary = metric.get("primary", {})
        if primary.get("name") == "cost_per_outcome":
            spend = primary.get("spend_usd")
            outcomes = primary.get("qualifying_outcomes")
            expected = spend / outcomes if isinstance(spend, (int, float)) and isinstance(outcomes, (int, float)) and outcomes > 0 else None
            actual = primary.get("cost_per_outcome_usd")
            if expected is None and actual is not None:
                reasons.append("FAIL: cost-per-outcome metric should be null without positive qualifying outcomes")
            elif expected is not None and (not isinstance(actual, (int, float)) or not math.isclose(actual, expected, abs_tol=0.011)):
                reasons.append("FAIL: cost-per-outcome metric does not reconcile to spend and outcomes")
        secondary = metric.get("secondary", {})
        numerator = secondary.get("numerator")
        denominator = secondary.get("denominator")
        if isinstance(numerator, (int, float)) and isinstance(denominator, (int, float)) and denominator > 0:
            expected_value = numerator * 100 / denominator
            value = secondary.get("value")
            if not isinstance(value, (int, float)) or not math.isclose(value, expected_value, abs_tol=0.011):
                reasons.append("FAIL: secondary percentage does not reconcile to its numerator and denominator")
            expected_meets = (
                expected_value <= request.secondary_limit_pct
                if request.secondary_operator == "<="
                else expected_value >= request.secondary_limit_pct
            )
            if secondary.get("status") == "confirmed" and secondary.get("meets_limit") is not expected_meets:
                reasons.append("FAIL: secondary-limit result does not follow from its evidence counts")
    for comparison in output.get("comparisons_json", []):
        if comparison.get("status") == "analyzed":
            if comparison.get("comparison_id") not in source_ids or len(comparison.get("arms", [])) < 2:
                reasons.append("FAIL: analyzed comparison lacks a recorded comparison ID or two arms")
        elif comparison.get("status") == "proposed":
            if comparison.get("comparison_id") is not None or len(comparison.get("arms", [])) < 2 or not comparison.get("decision_rule"):
                reasons.append("FAIL: proposed comparison lacks a decision rule or valid arms")
        else:
            reasons.append("FAIL: comparison has an unsupported status")
    if reasons:
        return "FAIL", reasons
    if requires_unimplemented_visual_review(request, output):
        return "REVIEW", [
            "The request asks for interpretation of an actual image/video asset, but the available creative recommendation does not contain locally reviewed visual evidence for that asset.",
            f"Evidence IDs reviewed: {', '.join(sorted(referenced)[:8])}.",
        ]
    if not output.get("allocations_json"):
        reasons.append("No placement was funded; the plan preserves the full budget rather than spending on unsupported or ineligible evidence.")
    else:
        reasons.append(
            f"{len(output['allocations_json'])} allocation(s) use client-owned ads in eligible scopes; "
            "funded placements have confirmed primary results and a confirmed passing secondary check."
        )
    refs = ", ".join(sorted(referenced)[:8])
    reasons.append(f"Evidence IDs reviewed: {refs}. Budget: ${total:.2f} allocated and ${float(output['unallocated_budget_usd']):.2f} unallocated.")
    return "PASS", reasons


def requires_unimplemented_visual_review(request: Any, output: dict[str, Any]) -> bool:
    question = re.sub(r"\s+", " ", request.question.casefold())
    if not any(marker in question for marker in _VISUAL_REQUEST_MARKERS):
        return False
    return not any(
        item.get("visual_evidence_status") == "local_asset_review"
        for item in output.get("creative_recommendations_json", [])
    )
