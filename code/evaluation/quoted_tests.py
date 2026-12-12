"""Reconstruct test-slot obligations from the request and current signed quote records."""

import calendar
import math
import re
from datetime import date, timedelta
from decimal import Decimal


AMOUNT = r"\d+(?:\.\d+)?"
ARM_PRICE = re.compile(r"\$(" + AMOUNT + r")(?:\s+of media)?(?:[- ]per| for each)[- ]arm\b", re.I)
OPTION = re.compile(r"\b([\w-]+) costs \$(" + AMOUNT + r") total,\s*([^.]*)", re.I)
DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:" + "|".join(calendar.month_name[1:]) + r") \d{1,2}(?:, \d{4})?)\b", re.I
)
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen".split()


def quoted_date(label, year):
    if label[0].isdigit():
        return date.fromisoformat(label)
    parts = label.replace(",", "").split()
    month = [m.casefold() for m in calendar.month_name].index(parts[0].casefold())
    return date(int(parts[2]) if len(parts) > 2 else year, month, int(parts[1]))


def first_int(text, pattern):
    hit = re.search(pattern, text, re.I)
    return int(hit[1]) if hit else None


def signed_quotes(evidence):
    request = evidence["request"]
    current = {}
    for row in evidence["ad_limits"]:
        if max(row["effective_on"], row["reported_on"]) > request["as_of"]:
            continue
        key = (row["scope_id"], row["ad_id"])
        if key not in current or (row["effective_on"], row["reported_on"]) > (
            current[key]["effective_on"],
            current[key]["reported_on"],
        ):
            current[key] = row
    return {
        row["reason"]: row["limit_id"]
        for row in current.values()
        if (OPTION.search(row["reason"]) or ARM_PRICE.search(row["reason"]))
        and not re.search(r"provisional|not a per.arm test fee", row["reason"], re.I)
    }


def check_required_quotes(evidence, plan, proposals, audit):
    request = evidence["request"]
    question = request["question"]
    quotes = signed_quotes(evidence)
    # A signed test quote is only mandatory when the client asks about a future test or its readout.
    prospective = re.search(
        r"\b(test|experiment|inventory|slot|settle|readout|timeline)\b|have a result by", question, re.I
    )
    if not (ARM_PRICE.search(question) or (quotes and prospective)):
        return
    priced = [test for test in proposals if test.get("estimated_cost_usd") is not None]
    if not priced:
        audit.fail.append(
            "future experiment has explicit pricing but no priced two-arm proposal, including when infeasible"
        )
        return
    for terms, source in quotes.items():
        # The same quotation can be recorded against multiple approved rollout placements.
        sources = {
            r["limit_id"]
            for r in evidence["ad_limits"]
            if r["reason"] == terms and max(r["reported_on"], r["effective_on"]) <= request["as_of"]
        }
        test = next((p for p in priced if sources.intersection(p.get("source_ids", []))), None)
        if test is None:
            audit.fail.append(f"{source}: no proposal grounded in the current test quote")
            continue
        deadline_labels = set(DATE.findall(question))
        year = date.fromisoformat(request["as_of"]).year
        deadline = quoted_date(deadline_labels.pop(), year) if len(deadline_labels) == 1 else None
        start_date = DATE.search(terms)
        start = quoted_date(start_date[0], year) if start_date else None
        after = re.search(r"allow (\w+)(?: more)? days? after delivery", terms, re.I)
        review_days = None
        if after:
            token = after[1].lower()
            if token.isdigit():
                review_days = int(token)
            elif token in NUMBERS:
                review_days = NUMBERS.index(token)
        observed_balance = Decimal(str(plan["unallocated_budget_usd"]))
        signed = [(name, Decimal(price), conditions) for name, price, conditions in OPTION.findall(terms)]
        if signed:
            options = test.get("slot_options") or []
            actual = {str(o.get("slot", "")).casefold(): o for o in options}
            if len(actual) != len(options) or set(actual) != {name.casefold() for name, _, _ in signed}:
                audit.fail.append(
                    f"{source}: all mutually exclusive signed slots require separate feasibility figures"
                )
            candidates = [
                (label, actual[label.casefold()], price, cond)
                for label, price, cond in signed
                if label.casefold() in actual
            ]
        else:
            price = 2 * Decimal(ARM_PRICE.search(terms)[1])
            setup = re.search(r"setup (?:is |fee (?:is |of )?)?\$(" + AMOUNT + r")", terms, re.I)
            if setup:
                price += Decimal(setup[1])
            candidates = [("experiment", test, price, terms)]
        feasible = {}
        for label, option, price, conditions in candidates:
            needed = first_int(conditions, r"(?:needs|must book|slot takes) (\d+)")
            inventory = first_int(
                conditions, r"(?:has|with) (\d+) (?:approved unique users |available )?per arm"
            )
            capacity = first_int(
                conditions,
                r"(?:delivers|can deliver|room to assign|and) (\d+)(?: assigned)? per arm (?:per|each) day",
            )
            expected = {
                "estimated_cost_usd": price,
                "available_for_test_usd": observed_balance,
                "fits_budget": price <= observed_balance,
            }
            if needed is not None:
                expected["required_per_arm"] = needed
            if inventory is not None:
                expected["available_per_arm"] = inventory
            if capacity is not None:
                expected["daily_per_arm"] = capacity
            if needed is not None and inventory is not None:
                expected["fits_inventory"] = needed <= inventory
            if needed and capacity:
                delivery = math.ceil(needed / capacity)
                expected["delivery_days"] = delivery
                if start and review_days is not None:
                    readout = start + timedelta(days=delivery + review_days)
                    expected.update(
                        start_date=start.isoformat(),
                        review_days=review_days,
                        result_date=readout.isoformat(),
                    )
                    if deadline:
                        expected.update(
                            result_deadline=deadline.isoformat(), fits_deadline=readout <= deadline
                        )
            for key, value in expected.items():
                supplied = option.get(key)
                if isinstance(value, Decimal) and supplied is not None:
                    supplied = Decimal(str(supplied))
                if supplied != value:
                    audit.fail.append(
                        f"{source}/{label}: {key} must be {value} under the signed slot terms"
                    )
            if all(expected.get(flag, True) for flag in ("fits_budget", "fits_inventory", "fits_deadline")):
                feasible[label.casefold()] = needed or 0
        if signed:
            chosen = test.get("selected_slot")
            if not feasible:
                if chosen is not None:
                    audit.fail.append(
                        f"{source}: no mutually exclusive slot meets every feasibility condition"
                    )
            elif not isinstance(chosen, str) or chosen.casefold() not in feasible:
                audit.fail.append(f"{source}: selected slot is missing or infeasible")
            elif re.search(r"larger|largest", question, re.I) and feasible[chosen.casefold()] != max(
                feasible.values()
            ):
                audit.fail.append(f"{source}: larger eligible sample was requested")
