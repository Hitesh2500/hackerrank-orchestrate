"""Allocate a campaign budget using eligible deliveries and the client's booking terms."""

from collections import defaultdict
from fractions import Fraction

from booking_terms import booking_terms
from comparisons import analyzed_comparisons
from creative import placement_policy
from delivery_metrics import latest_report


def cents(amount):
    """Round a nonnegative USD ceiling down to whole cents."""
    exact = Fraction(str(amount)) * 100
    if exact < 0:
        raise ValueError("Budget and spend ceilings must be nonnegative.")
    return int(exact)


def current_limits(records, cutoff):
    limits = {}
    for row in records:
        key = (row["scope_id"], row["ad_id"])
        if row["effective_on"] > cutoff or row["reported_on"] > cutoff:
            continue
        version = (row["effective_on"], row["reported_on"])
        if key not in limits or limits[key][0] < version:
            limits[key] = (version, row)
        elif limits[key][0] == version and limits[key][1] != row:
            raise ValueError(f"Conflicting limit records with the same effective and report dates: {key}")
    return {key: row for key, (_, row) in limits.items()}


def exclusion(scope, ad, cohort, request, terms):
    if request["decision_deadline"] < request["as_of"]:
        return "The decision deadline has passed."
    if scope["case_id"] != request["case_id"] or scope["eligible"] != 1:
        return "This scope is ineligible for the request."
    if ad["ad_source"] != "campaign" or ad["campaign_id"] != request["campaign_id"]:
        return "Only the client's campaign ads can receive rollout spend."
    if any(row is None for row in cohort):
        return "At least one observed delivery lacks calculated metrics."
    for row in cohort:
        primary, secondary = row["primary"], row["secondary"]
        if (primary["name"] != request["objective"] or secondary["name"] != request["secondary_metric"]
                or secondary["operator"] != request["secondary_operator"]
                or Fraction(str(secondary["limit"])) != Fraction(str(request["secondary_limit_pct"]))):
            raise ValueError("Delivery metrics disagree with the objective or secondary rule.")
        if primary["status"] != "confirmed" or not row["qualifying_outcomes"] or row["spend_usd"] <= 0:
            return "Positive spend and settled qualifying outcomes are needed to price a rollout."
        if row["qualifying_outcomes"] < terms["min_confirmed_outcomes"]:
            return f"The request requires at least {terms['min_confirmed_outcomes']} confirmed outcomes."
        bounded_review = (secondary["status"] == "partial_window"
                          and secondary.get("worst_case_pct") is not None)
        if (secondary["status"] != "confirmed" and not bounded_review) or secondary["meets_limit"] is None:
            return f"The secondary metric is {secondary['status']}; the limit check is unresolved."
        if not secondary["meets_limit"]:
            return "The observed secondary metric breaches the client's limit."
    return None


def missing_clearance(request, limit):
    # An identified visual sign-off needs an inspection result. Monetary limits
    # with a signed price alone impose no creative-review requirement.
    question = request["question"].casefold()
    return (bool(placement_policy(question, [limit] if limit else []))
            or "rollout-ready creative" in question or "storefront" in question)


def reservation_price(terms, limit, budget):
    if terms["mode"] == "full_budget":
        return budget
    if terms["mode"] == "quoted_block":
        return cents(terms["fixed_price_usd"])
    if terms["mode"] == "signed_block":
        if limit and limit["max_spend_usd"] is not None:
            return cents(limit["max_spend_usd"])
        return None
    return None


def audited_arm_totals(evidence, metrics, placements):
    """Index only auditable multi-delivery arms whose counts can be pooled."""
    if not any(len(group) > 1 for group in placements.values()):
        return {}
    totals = {}
    for test in analyzed_comparisons(evidence, metrics):
        for arm in test["arm_results"]:
            if arm.get("pooled"):
                ids = frozenset(arm["delivery_ids"])
                totals[ids] = (test["comparison_id"], arm["pooled"])
    return totals


def allocate_budget(evidence, metrics):
    """Return budget allocations, the unallocated balance, and one audit row per placement.

    Rank divisible bookings by unrounded output or net contribution per dollar.
    Rank mutually exclusive full bookings by their projected total benefit. For a placement
    with multiple deliveries, require every delivery to pass. Use an arm total
    for the exact deliveries when the comparison audit verifies compatibility
    and separate subjects. Otherwise rank by the highest observed cost.
    Positive unit capacity implies a forecast spend ceiling at the lowest observed
    cost per outcome. Unit capacity is a planning estimate, not a delivery guarantee.
    """
    request = evidence["request"]
    objective = request["objective"]
    if objective not in ("cost_per_outcome", "max_confirmed_outcomes", "net_value"):
        raise ValueError(f"Unsupported rollout objective: {objective}")
    terms = booking_terms(request)
    budget = cents(request["budget_usd"])
    if Fraction(str(request["budget_usd"])) * 100 != budget:
        raise ValueError("The request budget must be expressible in whole cents.")
    scopes = {s["scope_id"]: s for s in evidence["scopes"]}
    ads = {a["ad_id"]: a for a in evidence["ads"]}
    limits = current_limits(evidence["ad_limits"], request["as_of"])
    scope_room = {
        key: cents(s["max_spend_usd"]) if s["max_spend_usd"] is not None else budget
        for key, s in scopes.items()
    }
    by_delivery = {}
    for row in metrics:
        delivery_id = row["delivery_id"]
        if delivery_id in by_delivery and by_delivery[delivery_id] != row:
            raise ValueError(f"Conflicting metric rows for {delivery_id}")
        by_delivery[delivery_id] = row

    placements = defaultdict(dict)
    for d in evidence["deliveries"]:
        if d["delivery_date"] <= request["as_of"]:
            placements[(d["scope_id"], d["ad_id"])][d["delivery_id"]] = d
    pooled = audited_arm_totals(evidence, list(by_delivery.values()), placements)

    decisions = []
    candidates = []
    for (scope_id, ad_id), deliveries in sorted(placements.items()):
        cohort = []
        source_ids = [scope_id]
        for delivery_id, d in sorted(deliveries.items()):
            row = by_delivery.get(delivery_id)
            source_ids.append(delivery_id)
            if row is not None:
                if (row["ad_variant_id"] != ad_id or row["scope"]["scope_id"] != scope_id
                        or row["spend_usd"] != d["spend_usd"]):
                    raise ValueError(f"Metrics do not match source delivery {delivery_id}")
                source_ids.extend(row["report_ids"])
            cohort.append(row)
        limit = limits.get((scope_id, ad_id))
        if limit:
            source_ids.append(limit["limit_id"])
        reason = exclusion(scopes[scope_id], ads[ad_id], cohort, request, terms)
        separate_checks = []
        if terms["zero_live_misroutes_required"]:
            for delivery_id in sorted(deliveries):
                review = latest_report(evidence["secondary_reports"], delivery_id, request["as_of"],
                                       metric="live_mode_misrouting_rate")
                confirmed = (review is not None and review["numerator"] == 0
                             and bool(review["denominator"]))
                separate_checks.append({"delivery_id": delivery_id, "metric": "live_mode_misrouting_rate",
                                        "numerator": review["numerator"] if review else None,
                                        "denominator": review["denominator"] if review else None,
                                        "report_id": review["report_id"] if review else None,
                                        "meets_limit": confirmed})
                if review:
                    source_ids.append(review["report_id"])
                if not reason and not confirmed:
                    reason = "The separate routing audit does not establish zero live-mode misroutes."
        clearance = evidence.get("placement_clearance", {}).get((scope_id, ad_id))
        if clearance is not None:
            source_ids.extend(clearance.get("source_ids", []))
            if not reason and clearance["approved"] is not True:
                reason = clearance["reason"]
        elif not reason and missing_clearance(request, limit):
            reason = "The required creative clearance has not been verified for this placement."
        decision = {"ad_variant_id": ad_id, "scope_id": scope_id,
                    "delivery_ids": sorted(deliveries), "source_ids": list(dict.fromkeys(source_ids)),
                    "allocation_usd": 0, "reason": reason}
        decisions.append(decision)
        if separate_checks:
            decision["additional_checks"] = separate_checks
        if reason:
            continue
        costs = [Fraction(str(r["spend_usd"])) / r["qualifying_outcomes"] for r in cohort]
        ad_room = budget
        if limit and limit["max_spend_usd"] is not None:
            ad_room = min(ad_room, cents(limit["max_spend_usd"]))
        if limit and limit["remaining_capacity"] is not None:
            ad_room = min(ad_room, int(limit["remaining_capacity"] * min(costs) * 100))
        # Use returns per incremental dollar, preserving exact precision for ranking.
        yield_per_dollar = 1 / max(costs)
        match = pooled.get(frozenset(deliveries))
        if match:
            comparison_id, total = match
            yield_per_dollar = total["qualifying_outcomes"] / Fraction(str(total["spend_usd"]))
            decision["source_ids"].append(comparison_id)
            decision["pooled_spend_usd"] = total["spend_usd"]
            decision["pooled_qualifying_outcomes"] = total["qualifying_outcomes"]
        price = reservation_price(terms, limit, budget)
        if terms["mode"] != "divisible":
            if not price:
                decision["reason"] = "No positive signed price for the complete reservation."
                continue
            decision["booking_price_usd"] = price / 100
            outcome_projection = int(Fraction(price, 100) * yield_per_dollar)
            decision["projected_qualifying_outcomes"] = outcome_projection
            benefit = Fraction(outcome_projection)
        else:
            benefit = yield_per_dollar
        if objective == "net_value":
            contributions = [r.get("unit_contribution_usd") for r in cohort]
            if any(v is None for v in contributions):
                decision["reason"] = "Signed unit economics are unavailable."
                continue
            unit = min(Fraction(str(v)) for v in contributions)
            benefit = benefit * unit - (Fraction(price, 100) if price is not None else 1)
            if price is not None:
                decision["projected_net_value_usd"] = float(benefit)
        if benefit <= 0:
            decision["reason"] = "The observed evidence projects no positive benefit for this booking."
            continue
        candidates.append((-benefit, scope_id, ad_id, ad_room, price, decision))

    remaining = budget
    shared_ads = set(terms["shared_ad_ids"])
    shared_room = cents(terms["shared_cap_usd"]) if terms["shared_cap_usd"] is not None else 0
    allocations = []
    for _, scope_id, ad_id, ad_room, price, decision in sorted(candidates, key=lambda c: c[:3]):
        room = min(remaining, scope_room[scope_id], ad_room)
        if ad_id in shared_ads:
            room = min(room, shared_room)
        if price is not None and (allocations or room < price):
            decision["reason"] = ("Another complete reservation received the booking." if allocations else
                                  "The complete signed booking exceeds the available budget or cap.")
            continue
        booked = price if price is not None else room
        if booked:
            allocations.append({"ad_variant_id": ad_id, "scope": {"scope_id": scope_id},
                                "allocation_usd": booked / 100})
            decision["allocation_usd"] = booked / 100
            decision["reason"] = ("Funded the complete booking on projected benefit." if price is not None
                                  else "Funded in objective-efficiency order within the available caps.")
            remaining -= booked
            scope_room[scope_id] -= booked
            if ad_id in shared_ads:
                shared_room -= booked
        else:
            decision["reason"] = "No budget, placement room, or operational capacity remains."
    return {"allocations": allocations, "unallocated_budget_usd": remaining / 100,
            "decisions": decisions, "booking_terms": terms}
