from __future__ import annotations

import re
from typing import Any

from .comparison import analyze_comparisons
from .creative_analyzer import recommend_creative
from .optimizer import allocate, build_candidates, decision_metrics


def plan_request(database: Any, request: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    database.campaign_brief(request.campaign_id)
    scopes, deliveries, candidates = build_candidates(database, request)
    allocations, unallocated = allocate(request, candidates)
    scope_ids = {row["scope_id"] for row in scopes}
    comparisons, comparison_refs = analyze_comparisons(database, request, scope_ids, deliveries)
    creatives, creative_refs = recommend_creative(database, request, candidates, deliveries, allocations)
    if _asks_for_test(request.question) and not any(item["status"] == "proposed" for item in comparisons):
        proposed = _proposed_test(request, candidates, allocations, unallocated)
        if proposed:
            comparisons.append(proposed)

    refs = [{"source_id": request.case_id, "detail": f"Request budget ${request.budget_usd:.2f}; cutoff {request.as_of}; secondary limit {request.secondary_operator} {request.secondary_limit_pct:g}%"}]
    refs.append({"source_id": request.campaign_id, "detail": "Shared campaign brief supplies the qualifying outcome and campaign context"})
    for candidate in candidates:
        eligibility = "eligible" if candidate["scope_eligible"] else "not eligible"
        refs.append({"source_id": candidate["scope_id"], "detail": f"{eligibility} placement: {candidate['scope'].get('region') or candidate['scope']['country']}, {candidate['scope']['platform']}/{candidate['scope']['channel']}"})
        refs.append({"source_id": candidate["ad_id"], "detail": f"Client ad from {candidate['ad'].get('brand')}; copy/CTA and media catalog"})
        if candidate["creative_clearance"]["status"] in {"approved", "rejected"}:
            refs.append({
                "source_id": candidate["ad_id"],
                "detail": f"Local visual review {candidate['creative_clearance']['status']}: {candidate['creative_clearance']['observed']}",
            })
        if candidate.get("creative_handoff"):
            refs.append({
                "source_id": candidate["creative_handoff"]["limit_id"],
                "detail": candidate["creative_handoff"]["reason"],
            })
        refs.extend({"source_id": delivery["delivery_id"], "detail": f"Delivery on {delivery['delivery_date']}: spend ${delivery['spend_usd']:.2f}, {delivery['impressions']} impressions, {delivery['clicks']} clicks"} for delivery in candidate["deliveries"])
        refs.extend({"source_id": source, "detail": f"Qualifying outcome evidence for {candidate['ad_id']} in {candidate['scope_id']}"} for source in candidate["outcome_refs"])
        refs.extend({"source_id": source, "detail": f"Secondary-metric evidence for {candidate['ad_id']} in {candidate['scope_id']}"} for source in candidate["secondary_refs"])
        refs.extend({"source_id": source, "detail": f"Funnel evidence for {candidate['ad_id']} in {candidate['scope_id']}"} for source in candidate["funnel_refs"])
        if candidate["limit"]:
            refs.append({"source_id": candidate["limit"]["limit_id"], "detail": candidate["limit"]["reason"]})
    refs.extend(comparison_refs)
    refs.extend(creative_refs)
    refs = _deduplicate_refs(refs)

    funded = len(allocations)
    if funded:
        rationale = (
            f"Fund {funded} eligible placement(s) using confirmed {request.objective} evidence and only where "
            f"the {request.secondary_metric} result meets {request.secondary_operator} {request.secondary_limit_pct:g}%. "
            f"Allocate ${request.budget_usd - unallocated:.2f} of ${request.budget_usd:.2f}; leave ${unallocated:.2f} "
            "unallocated where evidence or signed capacity does not support more spend."
        )
    else:
        rationale = (
            f"Hold the ${request.budget_usd:.2f} budget: no eligible placement has confirmed qualifying outcomes "
            f"and a confirmed {request.secondary_metric} result meeting {request.secondary_operator} "
            f"{request.secondary_limit_pct:g}%, or the available creative fails the locally checked signed handoff."
        )
    if "peer" in request.question.casefold():
        rationale += " Peer creative is used only as a test idea; its performance is not treated as a comparable benchmark."
    result = {
        "case_id": request.case_id,
        "allocations_json": allocations,
        "unallocated_budget_usd": round(unallocated, 2),
        "decision_metrics_json": decision_metrics(candidates, request),
        "creative_recommendations_json": creatives,
        "comparisons_json": comparisons,
        "evidence_refs_json": refs,
        "rationale": rationale,
    }
    trace = {
        "case_id": request.case_id,
        "as_of": request.as_of,
        "candidate_count": len(candidates),
        "eligible_scope_ids": [row["scope_id"] for row in scopes if row["eligible"] == 1],
        "candidate_decisions": [
            {
                "ad_id": candidate["ad_id"],
                "scope_id": candidate["scope_id"],
                "primary_status": candidate["primary_state"],
                "primary_value": candidate["primary_value"],
                "outcomes": candidate["outcomes"],
                "secondary_status": candidate["secondary_state"],
                "secondary_value_pct": candidate["secondary_value"],
                "meets_limit": candidate["meets_limit"],
                "cap_usd": candidate["cap"],
                "creative_clearance": candidate["creative_clearance"]["status"],
                "creative_clearance_reason": candidate["creative_clearance"]["reason"],
                "delivery_ids": [row["delivery_id"] for row in candidate["deliveries"]],
            }
            for candidate in candidates
        ],
        "allocation_total_usd": round(request.budget_usd - unallocated, 2),
        "unallocated_budget_usd": unallocated,
        "evidence_source_ids": [item["source_id"] for item in refs],
    }
    return result, trace


def _asks_for_test(question: str) -> bool:
    lowered = question.casefold()
    return any(word in lowered for word in ("test", "experiment", "compare", "variant", "opening", "creative"))


def _proposed_test(request: Any, candidates: list[dict[str, Any]], allocations: list[dict[str, Any]], unallocated: float) -> dict[str, Any] | None:
    if not candidates:
        return None
    funded_ids = {item["ad_variant_id"] for item in allocations}
    candidate = next((item for item in candidates if item["ad_id"] in funded_ids and item["meets_limit"] is True), None)
    if candidate is None:
        return None
    held = ["audience", "placement", "offer", "CTA", "measurement window"]
    result = {
        "status": "proposed",
        "comparison_id": None,
        "arms": ["current ad", "single-element variant"],
        "varied": ["one copy or opening element only"],
        "held_fixed": held,
        "decision_rule": (
            f"Adopt the variant only if its confirmed {request.objective} result improves on the current ad "
            f"and {request.secondary_metric} meets {request.secondary_operator} {request.secondary_limit_pct:g}%."
        ),
    }
    price = re.search(r"\$\s*([\d,]+(?:\.\d{1,2})?)\s*(?:of media\s*)?(?:for\s*)?each arm", request.question, re.IGNORECASE)
    if price:
        per_arm = float(price.group(1).replace(",", ""))
        estimate = round(per_arm * 2, 2)
        result.update({
            "estimated_cost_usd": estimate,
            "available_for_test_usd": round(unallocated, 2),
            "fits_budget": estimate <= unallocated,
        })
    return result


def _deduplicate_refs(refs: list[dict[str, str]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in refs:
        pair = (item["source_id"], item["detail"])
        if pair not in seen:
            seen.add(pair)
            result.append(item)
    return result
