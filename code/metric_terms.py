"""Extract dated financial terms and fixed-cohort audit facts from client records."""

import re
from decimal import Decimal


def unit_economics(evidence, delivery):
    """Return the signed contribution per qualifying outcome and its source."""
    request = evidence["request"]
    ad_id = delivery["ad_id"]
    cutoff = request["as_of"]
    incentive = Decimal(request.get("incentive_cost_usd") or "0")
    limits = [r for r in evidence.get("ad_limits", ())
              if r["ad_id"] == ad_id and r["scope_id"] == delivery["scope_id"]
              and max(r["reported_on"], r["effective_on"]) <= cutoff]
    current = max(limits, key=lambda r: (r["effective_on"], r["reported_on"]), default=None)
    if current and re.search(r"\bsigned\b", current["reason"], re.I):
        amount = re.search(r"\bcontribution (?:is |of )?\$([\d.]+) per qualifying\b",
                           current["reason"], re.I)
        if amount:
            return Decimal(amount[1]), incentive, current["limit_id"]

    # A signed rate card embedded in a request applies from its dated release.
    rates = []
    for sentence in re.split(r"(?<=[.!?])\s+", request["question"]):
        if ("contribution" not in sentence.lower()
                or not re.search(r"per qualifying (?:unit|order|outcome)", sentence, re.I)):
            continue
        date = re.search(r"\b(?:effective|published) on (\d{4}-\d{2}-\d{2})", sentence, re.I)
        if date and date[1] > cutoff:
            continue
        for amount, variant in re.findall(
                r"\$(\d+(?:\.\d+)?)(?: per qualifying (?:unit|order|outcome))? for (ad_\w+)", sentence, re.I):
            if variant == ad_id:
                rates.append((date[1] if date else "", Decimal(amount)))
    if rates:
        included = re.search(r"(?:already reflect|inclusive of|net of)[^.]*\b(?:credits|incentives)\b",
                             request["question"], re.I)
        return max(rates, key=lambda item: item[0])[1], Decimal(0) if included else incentive, request["case_id"]
    value = request.get("outcome_value_usd")
    return (Decimal(value) if value not in (None, "") else None), incentive, request["case_id"]


def fixed_audit_bounds(question, report, limit):
    """Authorize on a worst-case bound only when the handoff fixes the denominator,
    gives the adjudicated tally, and caps the contribution of each unresolved item.
    """
    if not report or report["numerator"] is not None or "worst-case" not in question.lower():
        return None
    cohort = re.search(r"fixed ([\d,]+)[- ]\w+ cohort", question, re.I)
    reviewed = re.search(r"([\d,]+) have been adjudicated", question, re.I)
    adverse = re.search(r"records (\d+) \w+ among the [\d,]+ adjudicated", question, re.I)
    fixed = re.search(r"denominator stays ([\d,]+)", question, re.I)
    if not (cohort and reviewed and adverse and fixed and
            re.search(r"each unresolved \w+ can add at most (?:one|1) ", question, re.I)):
        return None
    size, adjudicated, observed, denominator = (int(m[1].replace(",", ""))
                                               for m in (cohort, reviewed, adverse, fixed))
    if not 0 <= observed <= adjudicated <= size or size != denominator or size != report["denominator"] or size == 0:
        return None
    pending = size - adjudicated
    worst = observed + pending
    max_adverse = int(limit * size / 100)
    return {
        "status": "partial_window", "value": None,
        "best_case_pct": round(100 * observed / size, 2),
        "worst_case_pct": round(100 * worst / size, 2),
        "fixed_denominator": size, "adjudicated_events": adjudicated,
        "observed_adverse_count": observed, "unresolved_events": pending,
        "max_additional_events": max(0, max_adverse - observed),
        "meets_limit": Decimal(100 * worst) <= limit * size,
    }
