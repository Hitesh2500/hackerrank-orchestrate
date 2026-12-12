from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from .allocation import AllocationPlan, allocate_budget
from .comparisons import analyze_comparisons
from .creative import recommend_creative
from .evidence import EvidenceRetriever
from .metrics import calculate_decision_metrics
from .models import CaseEvidence, Dataset


OUTPUT_FIELDS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)
_JSON_FIELDS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)
_INVALID_OUTCOME_DEFINITIONS = (
    "dashboard placeholder",
    "operational dashboard export",
)
_MONTHS = {
    name.casefold(): index
    for index, name in enumerate(
        (
            "",
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        )
    )
    if name
}
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _visible(value: str, *, cutoff: date) -> bool:
    try:
        return date.fromisoformat(value) <= cutoff
    except ValueError as exc:
        raise ValueError(f"Invalid evidence date: {value!r}") from exc


def _latest(
    rows: Iterable[dict[str, Any]],
    *,
    predicate: Any,
    cutoff: date,
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if _visible(row["reported_on"], cutoff=cutoff) and predicate(row)
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (row["reported_on"], str(row["report_id"])),
    )


def _metric_evidence_refs(
    evidence: CaseEvidence,
    metrics: list[dict[str, Any]],
) -> list[dict[str, str]]:
    request = evidence.request
    references: list[dict[str, str]] = [
        {
            "source_id": request.case_id,
            "detail": (
                f"Request sets the {request.objective} objective, "
                f"{request.secondary_metric} {request.secondary_operator} "
                f"{request.secondary_limit_pct}, and a ${request.budget_usd} budget "
                f"as of {request.as_of}."
                + (
                    f" The per-order incentive is "
                    f"${request.incentive_cost_usd}."
                    if request.incentive_cost_usd is not None
                    else ""
                )
            ),
        },
        {
            "source_id": evidence.brief.source_file,
            "detail": (
                "Campaign brief supplies the audience and qualifying-outcome "
                "definition used for this decision."
            ),
        },
    ]
    scopes = {row["scope_id"]: row for row in evidence.case_scopes}
    ads = {row["ad_id"]: row for row in evidence.ads}
    for metric in metrics:
        ad_id = metric["ad_variant_id"]
        scope_id = metric["scope"]["scope_id"]
        ad = ads.get(ad_id)
        scope = scopes.get(scope_id)
        if ad is None or scope is None:
            raise ValueError(
                f"Decision metric references unknown ad/scope {ad_id}/{scope_id}"
            )
        references.extend(
            (
                {
                    "source_id": ad_id,
                    "detail": (
                        f"Decision metrics use campaign ad copy {ad.get('ad_copy')!r} "
                        f"and CTA {ad.get('cta')!r}."
                    ),
                },
                {
                    "source_id": scope_id,
                    "detail": (
                        f"Decision metrics are for eligible {scope.get('region')} "
                        f"audience and {scope.get('channel')} placement."
                    ),
                },
            )
        )
        deliveries = [
            row
            for row in evidence.deliveries
            if row["ad_id"] == ad_id
            and row["scope_id"] == scope_id
            and "case_scope" in row.get("evidence_roles", ())
            and _visible(row["delivery_date"], cutoff=request.as_of)
        ]
        for delivery in deliveries:
            delivery_id = delivery["delivery_id"]
            references.append(
                {
                    "source_id": delivery_id,
                    "detail": (
                        f"Ad {ad_id} ran in {scope_id} on {delivery['delivery_date']} "
                        f"with ${delivery['spend_usd']} observed spend."
                    ),
                }
            )
            outcome = _latest(
                evidence.outcome_reports,
                cutoff=request.as_of,
                predicate=lambda row: (
                    row["delivery_id"] == delivery_id
                    and row["event"] == request.success_event
                    and row["stage"] == "outcome"
                    and not any(
                        marker
                        in str(row.get("measurement_definition") or "").casefold()
                        for marker in _INVALID_OUTCOME_DEFINITIONS
                    )
                ),
            )
            if outcome is not None:
                status = "pending" if outcome["count"] is None else "reported"
                references.append(
                    {
                        "source_id": outcome["report_id"],
                        "detail": (
                            f"{status.capitalize()} {request.success_event} outcome "
                            f"count {outcome['count']!r} for {delivery_id}, reported "
                            f"{outcome['reported_on']}."
                        ),
                    }
                )
            secondary = _latest(
                evidence.secondary_reports,
                cutoff=request.as_of,
                predicate=lambda row: (
                    row["delivery_id"] == delivery_id
                    and row["metric"] == request.secondary_metric
                ),
            )
            if secondary is not None:
                status = (
                    "pending"
                    if secondary["numerator"] is None
                    else "unavailable"
                    if secondary["denominator"] in (None, 0)
                    else "reported"
                )
                references.append(
                    {
                        "source_id": secondary["report_id"],
                        "detail": (
                            f"{status.capitalize()} {request.secondary_metric} "
                            f"counts {secondary['numerator']!r}/"
                            f"{secondary['denominator']!r} over "
                            f"{secondary['window_days']} days for {delivery_id}."
                        ),
                    }
                )
        projection = metric.get("booking_projection")
        if isinstance(projection, dict):
            limit_id = projection["source_limit_id"]
            signed_limit = next(
                (
                    row
                    for row in evidence.ad_limits
                    if row["limit_id"] == limit_id
                    and row["ad_id"] == ad_id
                    and row["scope_id"] == scope_id
                    and row.get("is_current")
                    and _visible(row["effective_on"], cutoff=request.as_of)
                    and _visible(row["reported_on"], cutoff=request.as_of)
                ),
                None,
            )
            if signed_limit is None:
                raise ValueError(
                    f"Booking projection references inactive signed terms {limit_id}"
                )
            references.append(
                {
                    "source_id": limit_id,
                    "detail": (
                        f"Signed booking economics: {signed_limit['reason']} "
                        f"Historical {metric['qualifying_outcomes']} qualifying "
                        f"outcomes on ${metric['spend_usd']} spend project to "
                        f"{projection['projected_qualifying_outcomes']} whole "
                        f"outcomes at the ${projection['reservation_price_usd']} "
                        f"reservation and ${projection['incentive_cost_per_outcome_usd']} "
                        f"per-order incentive, for projected net contribution "
                        f"${projection['projected_net_contribution_usd']}."
                    ),
                }
            )
    return references


def _normalise_text(value: str) -> str:
    return " ".join(
        value.casefold().replace("\u2013", "-").replace("\u2014", "-").split()
    )


def _test_scope(
    evidence: CaseEvidence,
    inventory_row: dict[str, Any] | None,
) -> dict[str, Any] | None:
    eligible_scopes = [
        row for row in evidence.case_scopes if row.get("eligible") == 1
    ]
    if inventory_row is not None:
        scope_id = inventory_row["scope_id"]
        scope = next(
            (row for row in eligible_scopes if row["scope_id"] == scope_id),
            None,
        )
        if scope is not None:
            return scope

    question = _normalise_text(evidence.request.question)
    slot_match = re.search(
        r"(?:separate )?test slot in (.+?)(?: using| for| at|;|\.|$)",
        question,
    )
    if slot_match:
        target = slot_match.group(1).strip()
        matches = [
            row
            for row in eligible_scopes
            if _normalise_text(str(row.get("region") or "")) in target
            or target in _normalise_text(str(row.get("region") or ""))
        ]
        if len(matches) == 1:
            return matches[0]
    matches = [
        row
        for row in eligible_scopes
        if _normalise_text(str(row.get("region") or "")) in question
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches and len(eligible_scopes) == 1:
        return eligible_scopes[0]
    return None


def _requested_test_intent(question: str) -> tuple[str, str] | None:
    normalized = _normalise_text(question)
    intents = (
        (
            ("text-only", "workspace prompt"),
            ("workspace prompt (text-only)", "Text-only workspace-prompt variant"),
        ),
        (
            ("size cue", "earlier"),
            ("placement of the size cue in ad copy", "Move the approved size cue earlier"),
        ),
        (
            ("larger product crop",),
            ("product crop size", "Test the same product image with a larger crop"),
        ),
        (
            ("cost-ownership example",),
            (
                "approved cost-ownership example in opening copy",
                "Test an approved cost-ownership example in the opening copy",
            ),
        ),
        (
            ("qualify them earlier",),
            ("early four-line eligibility cue", "Test an earlier four-line eligibility cue"),
        ),
        (
            ("leading with compatibility",),
            ("compatibility-first opening copy", "Lead with the compatibility check"),
        ),
        (
            ("clearer booking cue",),
            ("booking cue in the first line", "Test a clearer booking cue in the first line"),
        ),
        (
            ("poster instructions earlier",),
            (
                "placement of poster instructions in the booth cut",
                "Test the poster instructions earlier in the approved booth cut",
            ),
        ),
        (
            ("first line aimed at platform engineering leads",),
            (
                "first line for platform engineering leads",
                "Test a platform-engineering-lead first line",
            ),
        ),
    )
    for terms, intent in intents:
        if all(term in normalized for term in terms):
            return intent
    return None


def _requested_test_proposal(
    evidence: CaseEvidence,
    allocation: AllocationPlan,
    inventory_row: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, str]]] | None:
    request = evidence.request
    intent = _requested_test_intent(request.question)
    if intent is None:
        return None
    scope = _test_scope(evidence, inventory_row)
    if scope is None:
        return None
    element, treatment_description = intent
    inventory_ad_id = inventory_row.get("ad_id") if inventory_row else None
    allocated_ad_id = next(
        (
            row.ad_variant_id
            for row in allocation.allocations
            if row.scope_id == scope["scope_id"]
        ),
        None,
    )
    delivered_ad_ids = sorted(
        {
            row["ad_id"]
            for row in evidence.deliveries
            if row["scope_id"] == scope["scope_id"]
            and "case_scope" in row.get("evidence_roles", ())
        }
    )
    campaign_ads = {
        row["ad_id"]: row
        for row in evidence.ads
        if row.get("campaign_id") == request.campaign_id
        and row.get("ad_source") != "peer"
    }
    ad_id = next(
        (
            candidate
            for candidate in (inventory_ad_id, allocated_ad_id, *delivered_ad_ids)
            if candidate in campaign_ads
        ),
        next(iter(sorted(campaign_ads)), None),
    )
    if ad_id is None:
        return None
    ad = campaign_ads[ad_id]
    region = scope.get("region") or scope["scope_id"]
    audience = str(scope.get("audience") or "audience")
    if not audience.casefold().startswith("eligible "):
        audience = f"eligible {audience}"
    held_fixed = [
        f"{audience} in {region}",
        f"{scope.get('channel') or 'placement'} placement",
        "offer",
        "equal spend per arm",
    ]
    if ad.get("cta"):
        held_fixed.append(f"current CTA ({ad['cta']})")
    if scope.get("language"):
        held_fixed.append(f"audience language setting ({scope['language']})")
    question = request.question.casefold()
    if "general pdf" in question:
        held_fixed.append("general PDF")
    if "current cta" in question and not any(
        item.startswith("current CTA") for item in held_fixed
    ):
        held_fixed.append("current CTA")
    if "booth cut" in question:
        held_fixed.append("same approved booth footage; only instruction timing varies")
    if "product crop" in question:
        held_fixed.extend(("copy", "CTA", "offer"))

    proposal = {
        "status": "proposed",
        "comparison_id": None,
        "arms": [
            f"Current creative ({ad_id})",
            f"{treatment_description} ({ad_id})",
        ],
        "varied": [element],
        "held_fixed": list(dict.fromkeys(held_fixed)),
        "decision_rule": _test_decision_rule(evidence, region=region),
    }
    references = [
        {
            "source_id": request.case_id,
            "detail": (
                f"Request asks for a future test of {element}; the proposal does "
                "not claim an outcome or performance lift."
            ),
        },
        {
            "source_id": evidence.brief.source_file,
            "detail": (
                "Campaign brief supplies the qualifying outcome and secondary "
                "metric guardrail for the proposed test."
            ),
        },
        {
            "source_id": scope["scope_id"],
            "detail": (
                f"Use the eligible {region} scope for {scope.get('audience')} "
                f"in {scope.get('channel')}."
            ),
        },
        {
            "source_id": ad_id,
            "detail": (
                f"Use existing ad copy {ad.get('ad_copy')!r}, CTA "
                f"{ad.get('cta')!r}, and media {ad.get('media_path')!r} as "
                "the control."
            ),
        },
    ]
    return proposal, references


def _test_decision_rule(evidence: CaseEvidence, *, region: str) -> str:
    request = evidence.request
    success_event = request.success_event.replace("_", " ")
    secondary_metric = request.secondary_metric.replace("_", " ")
    if request.objective == "cost_per_outcome":
        primary = f"lower confirmed cost per {success_event} than the control"
    elif request.objective == "max_confirmed_outcomes":
        primary = (
            f"more confirmed {success_event} outcomes than the control "
            "at equal spend"
        )
    else:
        primary = "higher supported net value than the control"
    return (
        f"Randomly assign eligible people in {region} to one arm at equal spend. "
        f"Switch only if the treatment has {primary} and "
        f"{secondary_metric} meets {request.secondary_operator} "
        f"{request.secondary_limit_pct} after both arms settle; otherwise keep "
        "the control."
    )


def _test_inventory_row(
    evidence: CaseEvidence,
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in evidence.ad_limits
        if row.get("is_current")
        and any(
            marker in str(row.get("reason") or "").casefold()
            for marker in ("per arm", "slots attach", "test slot")
        )
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (row["effective_on"], row["reported_on"], row["limit_id"]),
    )


def _month_day(value: str, *, year: int) -> date:
    match = re.fullmatch(r"\s*([A-Za-z]+)\s+(\d{1,2})\s*", value)
    if not match or match.group(1).casefold() not in _MONTHS:
        raise ValueError(f"Invalid month/day date: {value!r}")
    return date(year, _MONTHS[match.group(1).casefold()], int(match.group(2)))


def _deadline_from_question(question: str, *, year: int) -> date | None:
    patterns = (
        r"review is on ([A-Za-z]+\s+\d{1,2})",
        r"(?:settled )?result by ([A-Za-z]+\s+\d{1,2})",
        r"have a result by ([A-Za-z]+\s+\d{1,2})",
        r"by that review",
    )
    for pattern in patterns:
        match = re.search(pattern, question, re.IGNORECASE)
        if not match:
            continue
        if match.lastindex:
            return _month_day(match.group(1), year=year)
        review_match = re.search(
            r"review is on ([A-Za-z]+\s+\d{1,2})", question, re.IGNORECASE
        )
        if review_match:
            return _month_day(review_match.group(1), year=year)
    return None


def _word_number(value: str) -> int:
    normalized = value.casefold()
    if normalized.isdigit():
        return int(normalized)
    try:
        return _NUMBER_WORDS[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported duration in test inventory: {value!r}") from exc


def _schedule_from_inventory(
    reason: str,
    *,
    year: int,
    deadline: date | None,
    available_budget: Decimal | None = None,
) -> dict[str, Any] | None:
    review_match = re.search(
        r"allow ([a-z0-9]+)(?: more)? days? after delivery",
        reason,
        re.IGNORECASE,
    )
    if not review_match:
        return None
    review_days = _word_number(review_match.group(1))
    start_match = re.search(
        r"start ([A-Za-z]+\s+\d{1,2})",
        reason,
        re.IGNORECASE,
    )
    if start_match:
        start_date = _month_day(start_match.group(1), year=year)
    else:
        start_match = re.search(
            r"(?:clearance|overlay) begins (\d{4}-\d{2}-\d{2})",
            reason,
            re.IGNORECASE,
        )
        if start_match:
            start_date = date.fromisoformat(start_match.group(1))
        else:
            return None

    slot_matches = list(
        re.finditer(
            r"(standard|accelerated) costs \$([0-9]+(?:\.[0-9]{1,2})?) total, "
            r"needs (\d+)(?: assigned users)? per arm",
            reason,
            re.IGNORECASE,
        )
    )
    if slot_matches:
        slots: list[dict[str, Any]] = []
        for index, match in enumerate(slot_matches):
            block_end = (
                slot_matches[index + 1].start()
                if index + 1 < len(slot_matches)
                else len(reason)
            )
            block = reason[match.end() : block_end]
            available_match = re.search(
                r"(?:has|with) (\d+)(?: approved unique users)? "
                r"(?:available )?per arm",
                block,
                re.IGNORECASE,
            )
            rate_match = re.search(
                r"(?:delivers|can deliver) (\d+) per arm per day",
                block,
                re.IGNORECASE,
            )
            if not available_match or not rate_match:
                continue
            required = int(match.group(3))
            available = int(available_match.group(1))
            per_day = int(rate_match.group(1))
            delivery_days = math.ceil(required / per_day)
            result_date = start_date + timedelta(days=delivery_days + review_days)
            slots.append(
                {
                    "slot_name": match.group(1).casefold(),
                    "total_cost": Decimal(match.group(2)),
                    "fits_budget": (
                        Decimal(match.group(2)) <= available_budget
                        if available_budget is not None
                        else True
                    ),
                    "required_per_arm": required,
                    "available_per_arm": available,
                    "per_day": per_day,
                    "delivery_days": delivery_days,
                    "review_days": review_days,
                    "start_date": start_date,
                    "result_date": result_date,
                    "fits_deadline": (
                        result_date <= deadline if deadline is not None else None
                    ),
                    "fits_inventory": required <= available,
                }
            )
        if not slots:
            return None
        feasible = [
            slot
            for slot in slots
            if slot["fits_inventory"]
            and slot["fits_deadline"] is not False
            and slot["fits_budget"]
        ]
        if feasible:
            selected = max(
                feasible,
                key=lambda slot: (slot["required_per_arm"], slot["slot_name"]),
            )
        else:
            time_feasible = [
                slot
                for slot in slots
                if slot["fits_inventory"] and slot["fits_deadline"] is not False
            ]
            if time_feasible:
                selected = min(
                    time_feasible,
                    key=lambda slot: (slot["total_cost"], -slot["required_per_arm"]),
                )
            else:
                inventory_feasible = [
                    slot for slot in slots if slot["fits_inventory"]
                ]
                selected = min(
                    inventory_feasible or slots,
                    key=lambda slot: (slot["result_date"], slot["total_cost"]),
                )
        if deadline is not None and feasible:
            alternatives = [
                slot for slot in slots if slot["slot_name"] != selected["slot_name"]
            ]
            selected["selection_note"] = "; ".join(
                f"Selected {selected['slot_name']} ({selected['required_per_arm']} "
                f"per arm); {slot['slot_name']} requires "
                f"{slot['delivery_days']} delivery days plus "
                f"{slot['review_days']} review days and reports "
                f"{slot['result_date']}, which "
                f"{'meets' if slot['fits_deadline'] else 'misses'} the "
                f"{deadline} deadline."
                for slot in alternatives
            )
        return selected

    required_match = re.search(
        r"slot takes (\d+) unique eligible people per arm",
        reason,
        re.IGNORECASE,
    )
    available_match = re.search(r"(\d+) available per arm", reason, re.IGNORECASE)
    rate_match = re.search(
        r"(\d+) per arm each day", reason, re.IGNORECASE
    )
    if not required_match or not available_match or not rate_match:
        return None
    cost_match = re.search(
        r"media is \$([0-9]+(?:\.[0-9]{1,2})?) per arm",
        reason,
        re.IGNORECASE,
    )
    start_match = re.search(
        r"(?:clearance|overlay) begins (\d{4}-\d{2}-\d{2})",
        reason,
        re.IGNORECASE,
    )
    if not cost_match or not start_match:
        return None
    required = int(required_match.group(1))
    available = int(available_match.group(1))
    per_day = int(rate_match.group(1))
    delivery_days = math.ceil(required / per_day)
    start_date = date.fromisoformat(start_match.group(1))
    result_date = start_date + timedelta(days=delivery_days + review_days)
    return {
        "total_cost": Decimal(cost_match.group(1)) * 2,
        "arm_cost": Decimal(cost_match.group(1)),
        "fees": Decimal(0)
        if "no setup charge" in reason.casefold()
        else None,
        "required_per_arm": required,
        "available_per_arm": available,
        "per_day": per_day,
        "delivery_days": delivery_days,
        "review_days": review_days,
        "start_date": start_date,
        "result_date": result_date,
        "fits_deadline": (
            result_date <= deadline if deadline is not None else None
        ),
        "fits_inventory": required <= available,
    }


def _request_price(question: str) -> tuple[Decimal | None, Decimal | None]:
    arm_match = re.search(
        r"(?:at least\s+)?\$([0-9]+(?:\.[0-9]{1,2})?)"
        r"(?: of media)?(?:\s+per arm|\s+for each arm|-per-arm)",
        question,
        re.IGNORECASE,
    )
    fee_match = re.search(
        r"one-time \$([0-9]+(?:\.[0-9]{1,2})?) setup fee",
        question,
        re.IGNORECASE,
    )
    return (
        Decimal(arm_match.group(1)) if arm_match else None,
        Decimal(fee_match.group(1)) if fee_match else None,
    )


def _add_test_feasibility(
    evidence: CaseEvidence,
    allocation: AllocationPlan,
    comparisons: list[dict[str, Any]],
    inventory_row: dict[str, Any] | None,
) -> list[dict[str, str]]:
    proposals = [row for row in comparisons if row.get("status") == "proposed"]
    if not proposals:
        return []
    request = evidence.request
    arm_price, request_fee = _request_price(request.question)
    inventory_reason = (
        str(inventory_row.get("reason") or "") if inventory_row else ""
    )
    deadline = _deadline_from_question(
        request.question, year=request.as_of.year
    )
    schedule = _schedule_from_inventory(
        inventory_reason,
        year=request.as_of.year,
        deadline=deadline,
        available_budget=allocation.unallocated_budget_usd,
    )
    if schedule is None and arm_price is None:
        return []

    if schedule and "total_cost" in schedule:
        total_cost = schedule["total_cost"]
        arm_cost = schedule.get("arm_cost")
        fees = schedule.get("fees")
        cost_basis = (
            f"Signed inventory total for the {schedule.get('slot_name', 'cleared')} slot."
        )
    elif arm_price is not None:
        if schedule and "arm_cost" in schedule:
            arm_price = max(arm_price, schedule["arm_cost"])
        fees = request_fee if request_fee is not None else (
            schedule.get("fees") if schedule else None
        )
        total_cost = arm_price * 2 + (fees or Decimal(0))
        cost_basis = (
            "Stated minimum media spend per arm"
            + (
                f" plus the stated ${fees} one-time fee."
                if fees is not None
                else "; no setup fee was specified."
            )
        )
        arm_cost = arm_price
    elif schedule and "arm_cost" in schedule:
        arm_cost = schedule["arm_cost"]
        fees = schedule.get("fees")
        total_cost = schedule["total_cost"]
        cost_basis = "Signed inventory media floor per arm."
    else:
        return []

    available = allocation.unallocated_budget_usd
    fits_budget = available >= total_cost
    for proposal in proposals:
        feasibility_notes: list[str] = []
        proposal["estimated_cost_usd"] = {
            "arm_1_usd": float(arm_cost) if arm_cost is not None else None,
            "arm_2_usd": float(arm_cost) if arm_cost is not None else None,
            "one_time_fees_usd": float(fees) if fees is not None else None,
            "total_usd": float(total_cost),
            "basis": cost_basis,
        }
        proposal["available_for_test_usd"] = float(available)
        proposal["fits_budget"] = fits_budget
        if not fits_budget:
            feasibility_notes.append(
                "The remaining budget does not cover the stated minimum test cost; "
                "increase the test budget or reduce rollout spend only if supported."
            )
        if schedule:
            for field in (
                "slot_name",
                "required_per_arm",
                "available_per_arm",
                "delivery_days",
                "review_days",
            ):
                if field in schedule:
                    proposal[field] = schedule[field]
            if "per_day" in schedule:
                proposal["per_arm_per_day"] = schedule["per_day"]
            proposal["start_date"] = schedule["start_date"].isoformat()
            proposal["result_date"] = schedule["result_date"].isoformat()
            proposal["fits_deadline"] = schedule["fits_deadline"]
            if deadline is not None:
                proposal["deadline_date"] = deadline.isoformat()
            if schedule.get("selection_note"):
                feasibility_notes.append(schedule["selection_note"])
            if not schedule["fits_inventory"]:
                proposal["fits_inventory"] = False
            if schedule["fits_deadline"] is False:
                feasibility_notes.append(
                    f"The signed slot's result date is {schedule['result_date']}, "
                    f"after the requested review date {deadline}; move the review "
                    "later or obtain earlier clearance."
                )
            elif schedule["fits_deadline"] is None and deadline is not None:
                feasibility_notes.append(
                    "No signed delivery and reporting duration was available to "
                    "verify the requested result date."
                )
        if feasibility_notes:
            proposal["feasibility_note"] = " ".join(feasibility_notes)

    references: list[dict[str, str]] = []
    if inventory_row is not None and schedule is not None:
        references.append(
            {
                "source_id": inventory_row["limit_id"],
                "detail": (
                    f"Signed test inventory supports the selected slot details: "
                    f"{inventory_reason}"
                ),
            }
        )
    if arm_price is not None:
        references.append(
            {
                "source_id": request.case_id,
                "detail": (
                    f"Request states a minimum of ${arm_price} media per test arm "
                    f"and a ${request_fee} setup fee when specified."
                ),
            }
        )
    references.append(
        {
            "source_id": request.case_id,
            "detail": (
                f"Rollout allocations leave ${available} available for a separate "
                f"test against an estimated minimum total of ${total_cost}."
            ),
        }
    )
    return references


def _rationale(
    evidence: CaseEvidence,
    allocation: AllocationPlan,
    metrics: list[dict[str, Any]],
) -> str:
    request = evidence.request
    allocated = request.budget_usd - allocation.unallocated_budget_usd
    secondary_metric = request.secondary_metric.replace("_", " ")
    if not allocation.allocations:
        booking_metrics = [
            metric
            for metric in metrics
            if isinstance(metric.get("booking_projection"), dict)
        ]
        if booking_metrics and not any(
            metric["primary"]["value"] > 0
            and metric["secondary"]["meets_limit"] is True
            for metric in booking_metrics
        ):
            return (
                "The signed full-booking alternatives do not project positive net "
                "contribution after incentives and reservation prices. "
                f"${allocation.unallocated_budget_usd:.2f} remains unallocated."
            )
        return (
            "No supported eligible placement could be funded within the request "
            f"budget after applying evidence, {secondary_metric} limit, "
            "and active-cap checks. "
            f"${allocation.unallocated_budget_usd:.2f} remains unallocated."
        )
    placements = "; ".join(
        f"{row.ad_variant_id} in {row.scope_id} "
        f"(${row.allocation_usd:.2f})"
        for row in allocation.allocations
    )
    objective = request.objective.replace("_", " ")
    allocated_pairs = {
        (row.ad_variant_id, row.scope_id) for row in allocation.allocations
    }
    uses_signed_booking_terms = any(
        metric["primary"]["status"] == "projected"
        and (metric["ad_variant_id"], metric["scope"]["scope_id"])
        in allocated_pairs
        for metric in metrics
    )
    primary_support = (
        "projected net contribution from signed booking terms"
        if uses_signed_booking_terms
        else "confirmed primary evidence"
    )
    return (
        f"Allocated ${allocated:.2f} across {len(allocation.allocations)} eligible "
        f"placement(s) ranked for {objective}: {placements}. Funded "
        f"placements have {primary_support} and meet "
        f"{secondary_metric} {request.secondary_operator} "
        f"{request.secondary_limit_pct}. ${allocation.unallocated_budget_usd:.2f} "
        "remains unallocated where evidence or active caps do not support more spend."
    )


def _deduplicate_references(
    references: Iterable[dict[str, str]],
) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    result: list[dict[str, str]] = []
    for reference in references:
        key = (reference["source_id"], reference["detail"])
        if key not in seen:
            seen.add(key)
            result.append(reference)
    return result


def build_case_output(evidence: CaseEvidence) -> dict[str, Any]:
    metrics = calculate_decision_metrics(evidence)
    allocation = allocate_budget(evidence)
    creative_plan = recommend_creative(evidence)
    comparison_plan = analyze_comparisons(evidence)
    comparisons = comparison_plan.comparisons_json
    comparison_refs = comparison_plan.evidence_refs_json
    inventory_row = _test_inventory_row(evidence)

    if not any(row.get("status") == "proposed" for row in comparisons):
        requested_test = _requested_test_proposal(
            evidence,
            allocation,
            inventory_row,
        )
        if requested_test is not None:
            proposal, refs = requested_test
            comparisons.append(proposal)
            comparison_refs.extend(refs)

    feasibility_refs = _add_test_feasibility(
        evidence,
        allocation,
        comparisons,
        inventory_row,
    )
    references = _deduplicate_references(
        (
            *allocation.evidence_refs_json,
            *_metric_evidence_refs(evidence, metrics),
            *creative_plan.evidence_refs_json,
            *comparison_refs,
            *feasibility_refs,
        )
    )
    return {
        "case_id": evidence.request.case_id,
        "allocations_json": allocation.allocations_json,
        "unallocated_budget_usd": float(allocation.unallocated_budget_usd),
        "decision_metrics_json": metrics,
        "creative_recommendations_json": creative_plan.creative_recommendations_json,
        "comparisons_json": comparisons,
        "evidence_refs_json": references,
        "rationale": _rationale(evidence, allocation, metrics),
    }


def _csv_record(record: dict[str, Any]) -> dict[str, str]:
    return {
        key: (
            json.dumps(
                record[key],
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            if key in _JSON_FIELDS
            else str(record[key])
        )
        for key in OUTPUT_FIELDS
    }


def write_output_csv(
    dataset: Dataset,
    output_path: Path | str,
) -> int:
    """Run every dataset request and atomically write its campaign plan CSV."""
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    retriever = EvidenceRetriever(dataset)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(
                stream,
                fieldnames=OUTPUT_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            row_count = 0
            for evidence in retriever.retrieve_all():
                writer.writerow(_csv_record(build_case_output(evidence)))
                row_count += 1
            if row_count != len(dataset.requests):
                raise ValueError(
                    f"Wrote {row_count} rows for {len(dataset.requests)} requests"
                )
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return row_count
