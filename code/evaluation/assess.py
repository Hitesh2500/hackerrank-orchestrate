"""Independent post-run audit of supported campaign evidence, arithmetic and decisions.

FAIL identifies a demonstrated contradiction or a missing mandatory output. REVIEW marks
claims or contextual constraints this checker cannot establish from the supplied records.
"""

import hashlib
import math
import re
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from case_evidence import DATASET
from .check_plan import COLUMNS, CENT, number
from .reference import compare_sample
from .quoted_tests import check_required_quotes

__all__ = ["assess", "compare_sample"]


def near(value, target):
    return (
        value is None and target is None
        if value is None or target is None
        else abs(number(value) - number(target)) <= Decimal(".00501")
    )


def latest(rows):
    return max(rows, key=lambda r: r["reported_on"], default=None)


def position(row):
    return row["ad_variant_id"], row["scope"]["scope_id"]


def matches_limit(value, req):
    limit = number(req["secondary_limit_pct"])
    return value <= limit if req["secondary_operator"] == "<=" else value >= limit


class Audit:
    def __init__(self):
        self.fail = []
        self.review = []
        self.checked = []

    def result(self):
        failures, reviews = list(dict.fromkeys(self.fail)), list(dict.fromkeys(self.review))
        return {
            "verdict": "FAIL" if failures else "REVIEW" if reviews else "PASS",
            "issues": failures + reviews,
            "failures": failures,
            "reviews": reviews,
            "checks": self.checked,
        }


@lru_cache(maxsize=200)
def file_digest(path, mtime_ns, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def available_unit_value(evidence, delivery):
    req = evidence["request"]
    aid, sid = delivery["ad_id"], delivery["scope_id"]
    terms = [
        (r["effective_on"], r["reported_on"], r["reason"])
        for r in evidence["ad_limits"]
        if (r["ad_id"], r["scope_id"]) == (aid, sid)
        and max(r["effective_on"], r["reported_on"]) <= req["as_of"]
    ]
    for _, _, reason in sorted(terms, reverse=True)[:1]:
        m = (
            re.search(r"contribution (?:is|of) \$([\d,.]+) per qualifying", reason, re.I)
            if "signed" in reason.lower()
            else None
        )
        if m:
            return number(m[1].replace(",", ""))
    card = []
    for sentence in re.split(r"(?<=[.!?])\s+", req["question"]):
        if (
            not re.search(r"per qualifying (unit|order|outcome)", sentence, re.I)
            or "contribution" not in sentence.lower()
        ):
            continue
        m = re.search(
            r"\$([\d,.]+)(?:\s+per qualifying (?:unit|order|outcome))? for " + re.escape(aid) + r"\b",
            sentence,
            re.I,
        )
        when = re.search(r"(?:effective|published) on (\d{4}-\d\d-\d\d)", sentence, re.I)
        if m and (not when or when[1] <= req["as_of"]):
            card.append((when[1] if when else "", number(m[1].replace(",", ""))))
    if card:
        return max(card)[1]
    return number(req["outcome_value_usd"]) if req["outcome_value_usd"] else None


def raw_sources(evidence):
    req = evidence["request"]
    tables = {
        "ads": "ad_id",
        "scopes": "scope_id",
        "deliveries": "delivery_id",
        "outcome_reports": "report_id",
        "secondary_reports": "report_id",
        "ad_limits": "limit_id",
        "ab_tests": "comparison_id",
        "video_segment_metrics": "segment_report_id",
    }
    allowed = {req["case_id"], req["campaign_id"], evidence["brief"]["path"]}
    late = []
    for table, id_name in tables.items():
        for row in [*evidence.get(table, []), *evidence.get("peer_" + table, [])]:
            if (
                max(row.get("delivery_date", ""), row.get("effective_on", ""), row.get("reported_on", ""))
                > req["as_of"]
            ):
                late.append(str(row[id_name]))
            else:
                allowed.add(row[id_name])
                if row.get("arm_id"):
                    allowed.add(row["arm_id"])
                if row.get("media_path"):
                    allowed.update(str(row["media_path"]).splitlines())
    return allowed, late


def verify_metrics(ev, plan, audit):
    req, metrics = ev["request"], plan["decision_metrics_json"]
    registry = {d["delivery_id"]: d for d in [*ev["deliveries"], *ev.get("peer_deliveries", [])]}
    by_key = defaultdict(list)
    for d in registry.values():
        by_key[(d["ad_id"], d["scope_id"])].append(d["delivery_id"])
    orders, guards = defaultdict(list), defaultdict(list)
    for r in [*ev["outcome_reports"], *ev.get("peer_outcome_reports", [])]:
        if (
            r["event"] == req["success_event"]
            and r["stage"] == "outcome"
            and r["reported_on"] <= req["as_of"]
        ):
            orders[r["delivery_id"]].append(r)
    for r in [*ev["secondary_reports"], *ev.get("peer_secondary_reports", [])]:
        if r["metric"] == req["secondary_metric"] and r["reported_on"] <= req["as_of"]:
            guards[r["delivery_id"]].append(r)
    result = {}
    for metric in metrics:
        pair = position(metric)
        ds = by_key.get(pair, [])
        did = metric.get("delivery_id") or (ds[0] if len(ds) == 1 else None)
        if did not in ds or did in result:
            audit.fail.append(f"{pair}: metric does not map to one distinct retrieved delivery")
            continue
        d = registry[did]
        p, s = metric["primary"], metric["secondary"]
        records = orders[did]
        if "signed seven-day reconciliation" in req["question"].casefold():
            records = [
                r for r in records if "signed seven-day" in (r["measurement_definition"] or "").lower()
            ]
        order, review = latest(records), latest(guards[did])
        count = order["count"] if order else None
        spend = number(d["spend_usd"])
        amount = None
        want = req["objective"]
        if count is not None:
            if want == "max_confirmed_outcomes":
                amount = Decimal(count)
            elif want == "cost_per_outcome":
                amount = spend / count if count else None
            elif want == "net_value":
                unit = available_unit_value(ev, d)
                if unit is None:
                    bookable = next(
                        (sc["eligible"] for sc in ev["scopes"] if sc["scope_id"] == d["scope_id"]), False
                    )
                    if p.get("value") is not None or p.get("status") != "unavailable":
                        audit.fail.append(f"{did}: attributed net value without published unit economics")
                    elif bookable:
                        audit.review.append(f"{did}: eligible history lacks a signed per-unit contribution")
                else:
                    already_net = re.search(
                        r"(?:already reflect|inclusive of|net of)[^.]*\b(?:credits|incentives)\b",
                        req["question"],
                        re.I,
                    )
                    incentive = number(req["incentive_cost_usd"] or 0) if not already_net else 0
                    amount = count * (unit - incentive) - spend
        if p.get("name") != want or p.get("unit") != (
            "count" if want == "max_confirmed_outcomes" else "USD"
        ):
            audit.fail.append(f"{did}: wrong primary metric or unit")
        if "spend_usd" in metric and not near(metric["spend_usd"], spend):
            audit.fail.append(f"{did}: historical spend differs from delivery")
        if "qualifying_outcomes" in metric and metric["qualifying_outcomes"] != count:
            audit.fail.append(f"{did}: qualifying count differs from latest applicable outcome")
        if amount is not None or want != "net_value" or count is None:
            expected_status = (
                "confirmed"
                if amount is not None
                else ("pending" if order and order["settles_on"] else "unavailable")
            )
            if not near(p["value"], amount) or p["status"] != expected_status:
                audit.fail.append(
                    f"{did}: primary {p['value']}/{p['status']} differs from observed {amount}/{expected_status}"
                )
        numerator, denominator = (review["numerator"], review["denominator"]) if review else (None, None)
        observed = Decimal(numerator) * 100 / denominator if numerator is not None and denominator else None
        if (
            s["name"] != req["secondary_metric"]
            or s["unit"] != "percent"
            or s["operator"] != req["secondary_operator"]
            or number(s["limit"]) != number(req["secondary_limit_pct"])
        ):
            audit.fail.append(f"{did}: wrong protected metric, units, operator or client limit")
        if review and (
            "secondary_window_days" in metric and metric["secondary_window_days"] != review["window_days"]
        ):
            audit.fail.append(f"{did}: observation window disagrees with the report")
        for k, v in (("secondary_numerator", numerator), ("secondary_denominator", denominator)):
            if k in metric and metric[k] != v:
                audit.fail.append(f"{did}: {k} disagrees with the reported counts")
        bounds = s.get("worst_case_pct") is not None
        if bounds:
            fixed = int(s["fixed_denominator"])
            a = int(s["observed_adverse_count"])
            unresolved = int(s["unresolved_events"])
            best, worst = Decimal(100) * a / fixed, Decimal(100) * (a + unresolved) / fixed
            if (
                fixed != denominator
                or fixed <= 0
                or unresolved < 0
                or a < 0
                or a + unresolved > fixed
                or not near(best, s.get("best_case_pct"))
                or not near(worst, s["worst_case_pct"])
                or s["meets_limit"] is not matches_limit(worst, req)
            ):
                audit.fail.append(
                    f"{did}: fixed-cohort uncertainty calculation or guardrail decision is inconsistent"
                )
        else:
            permitted = bool(observed is not None and matches_limit(observed, req))
            if observed is None:
                if (
                    s["value"] is not None
                    or s["meets_limit"] is not None
                    or s["status"] not in ("pending", "unavailable")
                ):
                    audit.fail.append(f"{did}: missing guardrail became a measurement or decision")
                elif review and review["settles_on"] and denominator != 0 and s["status"] != "pending":
                    audit.fail.append(f"{did}: a scheduled guardrail count was marked unavailable")
            elif s["status"] == "confirmed":
                if not near(s["value"], observed) or s["meets_limit"] is not permitted:
                    audit.fail.append(
                        f"{did}: protected metric or limit check disagrees with raw numerator/denominator"
                    )
                if req["secondary_metric"] == "seven_day_uninstall_rate" and review["window_days"] != 7:
                    audit.fail.append(f"{did}: incomplete uninstall window treated as confirmed")
            elif s["status"] == "partial_window":
                if not near(s["value"], observed) or s["meets_limit"] is not None:
                    audit.fail.append(f"{did}: partial window was misrepresented")
            elif s["status"] != "unavailable" or s["value"] is not None or s["meets_limit"] is not None:
                audit.fail.append(f"{did}: invalid guardrail observation status")
            elif req["secondary_metric"] != "seven_day_uninstall_rate":
                audit.review.append(
                    f"{did}: measured guardrail unavailable; verify requested measurement window"
                )
        sources = {r["report_id"] for r in (order, review) if r}
        if "report_ids" in metric and not sources.issubset(metric["report_ids"]):
            audit.fail.append(f"{did}: metric omits its latest applicable report IDs")
        result[did] = dict(
            metric=metric,
            sources=sources,
            cost=spend / count if count else None,
            count=count,
            numerator=numerator,
            denominator=denominator,
            window=review["window_days"] if review else None,
            definition=order.get("measurement_definition") if order else None,
            spend=spend,
            significant=amount,
        )
    if not result:
        audit.fail.append("no delivery metrics were checked")
    audit.checked.append(f"checked {len(result)} historical delivery metric pairs against source counts")
    return result


def verify_spend(ev, plan, raw, trace, cited, audit):
    req = ev["request"]
    budget = number(req["budget_usd"])
    left = number(plan["unallocated_budget_usd"])
    alloc = plan["allocations_json"]
    total = Decimal(0)
    by_scope = defaultdict(Decimal)
    booked = set()
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    own = {
        a["ad_id"]
        for a in ev["ads"]
        if a["campaign_id"] == req["campaign_id"] and a["ad_source"] == "campaign"
    }
    groups = defaultdict(list)
    for d in ev["deliveries"]:
        groups[(d["ad_id"], d["scope_id"])].append(d["delivery_id"])
    cutoff = req["as_of"]
    active = {}
    for r in sorted(ev["ad_limits"], key=lambda r: (r["effective_on"], r["reported_on"])):
        if max(r["effective_on"], r["reported_on"]) <= cutoff:
            active[(r["ad_id"], r["scope_id"])] = r
    for booking in alloc:
        pair = position(booking)
        aid, sid = pair
        amount = number(booking["allocation_usd"])
        total += amount
        by_scope[sid] += amount
        ds = groups.get(pair, [])
        if (
            pair in booked
            or amount <= 0
            or amount != amount.quantize(CENT)
            or aid not in own
            or sid not in scopes
            or scopes[sid]["eligible"] != 1
            or scopes[sid]["case_id"] != req["case_id"]
            or not ds
        ):
            audit.fail.append(f"{pair}: duplicate, ineligible or invalid allocation")
        booked.add(pair)
        if not ds or not any(did in raw for did in ds):
            audit.fail.append(f"{pair}: no historical delivery metrics for funded placement")
        used = [raw[did] for did in ds if did in raw]
        if used and not any(
            r["metric"]["secondary"]["meets_limit"] is True
            and r["count"]
            and r["spend"] > 0
            and r["metric"]["primary"]["status"] in ("confirmed", "projected")
            for r in used
        ):
            audit.fail.append(f"{pair}: no funded cohort with usable outcomes and a passing guardrail")
        if any(r["metric"]["secondary"]["meets_limit"] is not True for r in used):
            if len(ds) == 1:
                audit.fail.append(f"{pair}: funded a failed or unresolved guardrail")
            else:
                audit.review.append(f"{pair}: mixed cohort guardrails; verify exclusive cohort selection")
        if used and not any(r["sources"] <= cited for r in used):
            audit.fail.append(f"{pair}: no underlying outcome/guardrail citations for its spend")
        cap = active.get(pair)
        if cap:
            if cap["max_spend_usd"] is not None and amount > number(cap["max_spend_usd"]):
                audit.fail.append(f"{pair}: allocation exceeds effective ad cap")
            if cap["remaining_capacity"] == 0:
                audit.fail.append(f"{pair}: no operating capacity remains")
            if cap["remaining_capacity"] and used and all(r["cost"] for r in used):
                historical_max = max(r["cost"] for r in used) * cap["remaining_capacity"]
                if amount > historical_max + CENT and "whole" not in req["question"].lower():
                    audit.review.append(
                        f"{pair}: spend implies more units than documented capacity at observed costs"
                    )
    if total + left != budget or left < 0 or left != left.quantize(CENT):
        audit.fail.append("funded amounts and nonnegative unallocated cents do not reconcile")
    for sid, spend in by_scope.items():
        cap = scopes.get(sid, {}).get("max_spend_usd")
        if cap is not None and spend > number(cap):
            audit.fail.append(f"{sid}: combined funded amount exceeds the scope cap")
    q = req["question"].lower()
    if "at most one" in q or "no partial blocks" in q:
        if len(booked) > 1:
            audit.fail.append("more than one mutually exclusive reservation booked")
        if "full-budget alternatives" in q and total and total != budget:
            audit.fail.append("full-budget reservation booked partially")
        if "no partial blocks" in q and any(
            active.get(k, {}).get("max_spend_usd") is not None
            and number(active[k]["max_spend_usd"]) != number(row["allocation_usd"])
            for row in alloc
            for k in [position(row)]
        ):
            audit.fail.append("fixed block differs from its signed booking price")
    match = re.search(r"at least (\d+) confirmed outcomes before funding", q)
    if match:
        for pair in booked:
            if not any((raw.get(d, {}).get("count") or 0) >= int(match[1]) for d in groups[pair]):
                audit.fail.append(f"{pair}: funded below stated minimum confirmed outcomes")
    if "shared cap" in q:
        grouped = re.search(r"shared cap covers (ad_\d+) and (ad_\d+)", q)
        history = re.findall(
            r"shared cap published and effective on (\d{4}-\d\d-\d\d) (?:was|is) \$([\d.]+\d|\d+)", q
        )
        limits = [(when, number(value)) for when, value in history if when <= cutoff]
        if grouped and limits:
            if (
                sum(number(r["allocation_usd"]) for r in alloc if r["ad_variant_id"] in grouped.groups())
                > max(limits)[1]
            ):
                audit.fail.append("shared cap exceeded")
        else:
            audit.review.append("verify the shared cap across the named placements")
    decisions = trace.get("allocation", {}).get("decisions", [])
    if not decisions:
        audit.review.append("missing placement decision trace")
    if alloc and req["objective"] == "net_value" and "positive" in q:
        for pair in booked:
            if all((raw[d]["significant"] or 0) <= 0 for d in groups[pair] if d in raw):
                audit.fail.append(f"{pair}: a positive-contribution booking is unsupported")
    clearance = {
        (r["ad_id"], r["scope_id"]): r.get("approved") for r in trace.get("placement_clearance", [])
    }
    assigned = {position(row): number(row["allocation_usd"]) for row in alloc}
    candidates = {}
    pooled_ids = {
        frozenset(arm["delivery_ids"])
        for c in plan["comparisons_json"]
        if c.get("status") == "analyzed"
        for arm in c.get("arm_results", [])
        if arm.get("pooled")
    }
    for key, ids in groups.items():
        aid, sid = key
        if aid not in own or not scopes[sid]["eligible"] or clearance.get(key, True) is not True:
            if key in booked:
                audit.fail.append(f"{key}: booked despite eligibility or creative clearance")
            continue
        rows = [raw.get(d) for d in ids]
        if any(
            r is None
            or r["metric"]["secondary"]["meets_limit"] is not True
            or not r["count"]
            or r["spend"] <= 0
            for r in rows
        ):
            continue
        if match and any(r["count"] < int(match[1]) for r in rows):
            continue
        ceiling = budget
        sc = scopes[sid]["max_spend_usd"]
        lim = active.get(key, {})
        if sc is not None:
            ceiling = min(ceiling, number(sc))
        if lim.get("max_spend_usd") is not None:
            ceiling = min(ceiling, number(lim["max_spend_usd"]))
        if lim.get("remaining_capacity") is not None:
            ceiling = min(ceiling, min(r["cost"] for r in rows) * lim["remaining_capacity"])
        if "require zero live-mode misroutes" in q:
            checks = [
                latest(
                    [
                        g
                        for g in ev["secondary_reports"]
                        if g["delivery_id"] == did
                        and g["metric"] == "live_mode_misrouting_rate"
                        and g["reported_on"] <= cutoff
                    ]
                )
                for did in ids
            ]
            if not all(g and g["denominator"] and g["numerator"] == 0 for g in checks):
                if key in booked:
                    audit.fail.append(
                        f"{key}: separate live-mode audit has no settled zero-misroute result"
                    )
                continue
        fixed = (
            "full-budget alternatives" in q
            or "no partial blocks" in q
            or re.search(r"one more \$[\d,.]+ block", q)
        )
        price = None
        if fixed:
            if "full-budget alternatives" in q:
                price = budget
            elif "no partial blocks" in q:
                if lim.get("max_spend_usd") is None:
                    continue
                price = number(lim["max_spend_usd"])
            else:
                price = number(re.search(r"one more \$([\d,.]+) block", q)[1])
            if not price or ceiling < price:
                continue
            count = min(math.floor(price * r["count"] / r["spend"]) for r in rows)
            projection = Decimal(count)
            if req["objective"] == "net_value":
                units = [
                    (r["significant"] + r["spend"]) / r["count"]
                    for r in rows
                    if r["significant"] is not None
                ]
                if len(units) != len(rows):
                    continue
                projection = projection * min(units) - price
            if projection > 0:
                candidates[key] = (projection, price)
            dec = next((d for d in decisions if (d["ad_variant_id"], d["scope_id"]) == key), {})
            if "projected_qualifying_outcomes" in dec and dec["projected_qualifying_outcomes"] != count:
                audit.fail.append(
                    f"{key}: fixed-price projected whole count differs from observed cohort yield"
                )
            if "projected_net_value_usd" in dec and not near(dec["projected_net_value_usd"], projection):
                audit.fail.append(f"{key}: projected net fails price and unit-economics check")
        else:
            if req["objective"] == "net_value":
                if any(r["significant"] is None for r in rows):
                    continue
                score = min(r["significant"] / r["spend"] for r in rows)
            elif frozenset(ids) in pooled_ids:
                score = sum(r["count"] for r in rows) / sum(r["spend"] for r in rows)
            else:
                score = min(r["count"] / r["spend"] for r in rows)
            if score > 0 and ceiling >= CENT:
                candidates[key] = (score, ceiling)
    if not booked and candidates:
        audit.review.append(
            "positive, eligible candidate left unfunded; verify its remaining operational constraints"
        )
    if booked and candidates:
        q_fixed = (
            "full-budget alternatives" in q
            or "no partial blocks" in q
            or bool(re.search(r"one more \$[\d,.]+ block", q))
        )
        if q_fixed:
            best = max(v[0] for v in candidates.values())
            if any(k in candidates and candidates[k][0] < best for k in booked):
                audit.fail.append("a feasible mutually-exclusive booking projects greater total benefit")
        elif "shared cap" not in q:
            for key, (score, room) in candidates.items():
                if room - assigned.get(key, 0) < CENT:
                    continue
                sc = scopes[key[1]]["max_spend_usd"]
                scope_left = (budget if sc is None else number(sc)) - by_scope[key[1]]
                if left >= CENT and scope_left >= CENT:
                    audit.review.append(
                        f"{key}: unused funds and observed compliant capacity; verify any extra exclusion"
                    )
                elif any(
                    k in candidates and candidates[k][0] < score and (k[1] == key[1] or scope_left >= CENT)
                    for k in booked
                ):
                    audit.review.append(
                        f"{key}: higher observed benefit per dollar; verify alternative restrictions"
                    )
    audit.checked.append(
        f"{len(booked)} funded placements; {total} USD allocated and {left} USD unallocated"
    )


def assess_test_cost(test, evidence, remaining, audit):
    """Check estimates against signed media/fee terms and independently recompute timing."""
    rawq = evidence["request"]["question"]
    quoted = re.search(r"\$([\d,.]+)(?:\s+of media)?(?:\s+for each|\s+per|[- ]per)[- ]arm", rawq, re.I)
    if not quoted:
        quoted = re.search(r"\$([\d,.]+)\s+of media for each arm", rawq, re.I)
    fee = re.search(r"one.time\s+\$([\d,.]+)\s+(?:setup|fee)", rawq, re.I)
    if quoted and "estimated_cost_usd" not in test:
        audit.fail.append("test quote present but two-arm estimated cost missing")
    if "estimated_cost_usd" in test:
        estimate = number(test["estimated_cost_usd"])
        if (
            estimate < 0
            or not near(test.get("available_for_test_usd"), remaining)
            or test.get("fits_budget") is not (estimate <= remaining)
        ):
            audit.fail.append(
                "test estimate, available balance or affordability flag inconsistent with rollout"
            )
        if quoted and not test.get("slot_options"):
            predicted = 2 * number(quoted[1].replace(",", "")) + number(fee[1] if fee else 0)
            if not fee and test.get("setup_fee_usd"):
                reason = " ".join(x["reason"] for x in evidence["ad_limits"])
                fee_match = re.search(r"(?:setup is|setup fee (?:is|of))\s*\$([\d,.]+)", reason, re.I)
                if fee_match:
                    predicted += number(fee_match[1].rstrip("."))
                else:
                    audit.review.append("one-time test fee needs verification against signed terms")
            if not near(estimate, predicted):
                audit.fail.append(f"stated arm prices and setup require {predicted} USD")
    for option in test.get("slot_options", []) or [test]:
        if option.get("media_per_arm_usd") is not None:
            estimate = 2 * number(option["media_per_arm_usd"]) + number(option.get("setup_fee_usd") or 0)
            if not near(option.get("estimated_cost_usd"), estimate):
                audit.fail.append("two arm prices plus setup do not equal the estimate")
        if option.get("required_per_arm") is not None and option.get("daily_per_arm"):
            days = math.ceil(number(option["required_per_arm"]) / number(option["daily_per_arm"]))
            if option.get("delivery_days") is not None and option["delivery_days"] != days:
                audit.fail.append("test requires a different number of full delivery days")
            if option.get("available_per_arm") is not None and option.get("fits_inventory") is not None:
                if option["fits_inventory"] != (option["available_per_arm"] >= option["required_per_arm"]):
                    audit.fail.append("test sample minimum and available inventory disagree")
        if (
            option.get("start_date")
            and option.get("delivery_days") is not None
            and option.get("review_days") is not None
        ):
            due = date.fromisoformat(option["start_date"]) + timedelta(
                days=int(option["delivery_days"]) + int(option["review_days"])
            )
            if option.get("result_date") != due.isoformat():
                audit.fail.append("test result date omits delivery or reporting time")
            deadline = option.get("result_deadline")
            if deadline and option.get("fits_deadline") is not (due <= date.fromisoformat(deadline)):
                audit.fail.append("test result date does not support deadline flag")
        elif option.get("fits_deadline") is not None:
            audit.review.append(
                "deadline decision lacks independently checkable start/delivery/review timing"
            )


def verify_experiments(ev, plan, raw, cited, audit):
    tests = defaultdict(lambda: defaultdict(set))
    req = ev["request"]
    for r in ev["ab_tests"]:
        if r["reported_on"] <= req["as_of"]:
            tests[r["comparison_id"]][r["arm_id"]].add(r["delivery_id"])
    expected = {k for k, v in tests.items() if len(v) >= 2}
    seen = set()
    proposals = []
    meaningful_words = set(
        re.findall(r"[a-z]{4,}", req["success_event"].lower() + " " + req["secondary_metric"].lower())
    )
    for test in plan["comparisons_json"]:
        for attr in ("arms", "varied", "held_fixed"):
            if (
                not isinstance(test.get(attr), list)
                or not test[attr]
                or not all(isinstance(s, str) and s.strip() for s in test[attr])
            ):
                audit.fail.append(f"comparison must identify its {attr}")
        if test.get("status") == "proposed":
            proposals.append(test)
            if test.get("comparison_id") is not None or len(set(test.get("arms", []))) != 2:
                audit.fail.append("future test must distinguish two arms and use null comparison ID")
            rule = test.get("decision_rule", "").lower().replace("_", " ")
            primary_words = {
                "cost_per_outcome": ("cost", "cheaper", "less expensive"),
                "max_confirmed_outcomes": ("confirmed", "more", "increase"),
                "net_value": ("net", "contribution", "value"),
            }
            protected_words = set(req["secondary_metric"].split("_")) - {
                "rate",
                "share",
                "of",
                "first",
                "seven",
                "day",
                "per",
                "the",
            }
            if (
                len(rule.split()) < 5
                or not any(w in rule for w in meaningful_words)
                or not any(w in rule for w in primary_words[req["objective"]])
                or not any(w in rule for w in protected_words)
            ):
                audit.review.append(
                    "proposed switching rule does not explicitly address both the objective and protected metric"
                )
            assess_test_cost(test, ev, number(plan["unallocated_budget_usd"]), audit)
        elif test.get("status") == "analyzed":
            cid = test.get("comparison_id")
            if (
                cid not in expected
                or cid not in cited
                or cid in seen
                or set(test.get("arms", [])) != set(tests[cid])
            ):
                audit.fail.append(f"{cid}: comparison, citation or arm IDs disagree with recorded design")
                continue
            seen.add(cid)
            if not test.get("finding", "").strip():
                audit.fail.append(f"{cid}: missing finding")
            results = test.get("arm_results") or []
            if not results:
                audit.review.append(f"{cid}: numeric arm findings require prose review")
            else:
                design_rows = [
                    r
                    for r in ev["ab_tests"]
                    if r["comparison_id"] == cid and r["reported_on"] <= req["as_of"]
                ]
                if not {r["changed_element"] for r in design_rows} <= set(test["varied"]):
                    audit.fail.append(f"{cid}: structured comparison omits its recorded treatment")
                if not {r["held_fixed"] for r in design_rows} <= set(test["held_fixed"]):
                    audit.fail.append(f"{cid}: structured comparison omits its recorded controls")
            for arm in results:
                arm_id = arm["arm_id"]
                ids = tests[cid].get(arm_id, set())
                actual = set(arm.get("delivery_ids", []))
                if actual != ids:
                    audit.fail.append(f"{cid}/{arm_id}: incorrect arm membership")
                for d in arm.get("deliveries", []):
                    did = d["delivery_id"]
                    record = raw.get(did)
                    if did not in ids or not record:
                        audit.review.append(f"{cid}/{did}: arm lacks a comparable qualifying outcome")
                        continue
                    if "qualifying_outcomes" in d and d["qualifying_outcomes"] != record["count"]:
                        audit.fail.append(f"{cid}/{did}: comparison has an incorrect outcome count")
                    if "spend_usd" in d and not near(d["spend_usd"], record["spend"]):
                        audit.fail.append(f"{cid}/{did}: comparison has incorrect spend")
                    for field, raw_field in (
                        ("secondary_numerator", "numerator"),
                        ("secondary_denominator", "denominator"),
                    ):
                        if field in d and d[field] != record[raw_field]:
                            audit.fail.append(f"{cid}/{did}: {field} differs from the guardrail source")
                    for field in ("primary", "secondary"):
                        if isinstance(d.get(field), dict) and not near(
                            d[field].get("value"), record["metric"][field]["value"]
                        ):
                            audit.fail.append(
                                f"{cid}/{did}: reported arm {field} disagrees with checked delivery"
                            )
                if len(ids) > 1 and arm.get("pooled"):
                    pooled = arm["pooled"]
                    assignments = [
                        r
                        for r in ev["ab_tests"]
                        if r["arm_id"] == arm_id
                        and r["comparison_id"] == cid
                        and r["reported_on"] <= req["as_of"]
                    ]
                    info = [raw[x] for x in ids if x in raw]
                    separate = all(
                        "one eligible assignment per subject" in a["assignment_method"].lower()
                        and "disjoint subjects" in a["assignment_method"].lower()
                        for a in assignments
                    )
                    compatible = {(position(v["metric"]), v["window"], v["definition"]) for v in info}
                    if not separate or len(compatible) != 1 or len(info) != len(ids):
                        audit.review.append(
                            f"{cid}/{arm_id}: independent cohort separation and equivalent measurement still need verification"
                        )
                    elif any(
                        r["count"] is None or r["numerator"] is None or not r["denominator"] for r in info
                    ):
                        audit.fail.append(
                            f"{cid}/{arm_id}: pooling includes unsettled or missing denominators"
                        )
                    else:
                        count = sum(r["count"] for r in info)
                        spend = sum(r["spend"] for r in info)
                        num = sum(r["numerator"] for r in info)
                        den = sum(r["denominator"] for r in info)
                        primary = (
                            (spend / count if count else None)
                            if req["objective"] == "cost_per_outcome"
                            else (
                                count
                                if req["objective"] == "max_confirmed_outcomes"
                                else sum(r["significant"] for r in info)
                            )
                        )
                        if (
                            not near(pooled["spend_usd"], spend)
                            or pooled["qualifying_outcomes"] != count
                            or pooled.get("secondary_numerator") != num
                            or pooled.get("secondary_denominator") != den
                            or not near(pooled["primary"]["value"], primary)
                            or not near(pooled["secondary"]["value"], Decimal(100) * num / den)
                            or pooled["secondary"]["meets_limit"]
                            is not matches_limit(Decimal(100) * num / den, req)
                        ):
                            audit.fail.append(
                                f"{cid}/{arm_id}: pooled finding disagrees with combined raw counts"
                            )
        else:
            audit.fail.append("comparison has invalid status")
    if expected - seen:
        audit.review.append(f"completed designs left unanalysed: {sorted(expected - seen)}")
    text = req["question"].lower()
    test_request = bool(
        re.search(
            r"(?:propose|design|draft|recommend|sketch|run|assess) (?:a |an |the |one |separate |single |controlled |new |next |text.only |future |follow.up |clean |two.arm |copy |opening.shot |video |image |experiment |verification.message |slot ){0,8}(?:test\b|comparison\b|experiment\b)|(?:what|which) a/b test|test (?:slot|would)|per.arm minimum|should .*?test next",
            text,
        )
    )
    if test_request and not proposals:
        audit.review.append("request asks for a future comparison; no proposed design appears")
    check_required_quotes(ev, plan, proposals, audit)
    audit.checked.append(f"compared {len(seen)} recorded designs and {len(proposals)} proposed tests")


def verify_trace_media(ev, plan, trace, cited, dataset, audit):
    packet = trace.get("evidence")
    if not packet:
        audit.fail.append("missing evidence retrieval trace")
    elif any(packet.get(k) != v for k, v in ev.items() if k != "placement_clearance"):
        audit.fail.append("trace evidence differs from the independently retrieved case packet")
    extracted = trace.get("delivery_metrics")
    if extracted is None or extracted != plan["decision_metrics_json"]:
        audit.fail.append("retrieved metric trace and output metrics differ")
    allocation = trace.get("allocation", {})
    if allocation.get("allocations") != plan["allocations_json"] or not near(
        allocation.get("unallocated_budget_usd"), plan["unallocated_budget_usd"]
    ):
        audit.fail.append("allocation trace and final plan differ")
    for key, status in (("completed_comparisons", "analyzed"), ("proposals", "proposed")):
        planned = [c for c in plan["comparisons_json"] if c.get("status") == status]
        if trace.get(key, []) != planned:
            audit.fail.append(f"{key}: trace and submitted comparison details differ")
    model = trace.get("media_inspection") or {}
    assets = model.get("assets", []) if isinstance(model, dict) else []
    if not assets and isinstance(model, dict) and model.get("media_path"):
        assets = [model]
    clearance_assets = [
        asset for clearance in trace.get("placement_clearance", []) for asset in clearance.get("assets", [])
    ]
    ads = {r["ad_id"]: r for r in [*ev["ads"], *ev.get("peer_ads", [])]}
    paths = {part for ad in ads.values() for part in str(ad["media_path"] or "").splitlines() if part}
    segment = {
        r["segment_report_id"]: r
        for r in [*ev["video_segment_metrics"], *ev.get("peer_video_segment_metrics", [])]
    }
    for asset in [*assets, *clearance_assets]:
        rel = asset.get("media_path")
        digest = asset.get("sha256")
        if not rel or rel not in paths or not digest:
            audit.review.append("inspection trace lacks a verifiable ad attachment and digest")
            continue
        if (
            asset.get("ad_id")
            and rel not in str(ads.get(asset["ad_id"], {}).get("media_path") or "").splitlines()
        ):
            audit.fail.append(f"{rel}: attachment belongs to a different ad than claimed by the trace")
        path = (Path(dataset) / rel).resolve()
        if Path(dataset).resolve() not in path.parents or not path.is_file():
            audit.fail.append(f"{rel}: inspected attachment missing from dataset")
            continue
        stat = path.stat()
        if file_digest(str(path), stat.st_mtime_ns, stat.st_size) != digest:
            audit.fail.append(f"{rel}: media hash differs from supplied asset")
        if asset.get("segment_report_id"):
            seg = segment.get(asset["segment_report_id"])
            if not seg or (seg["segment_start_ms"], seg["segment_end_ms"]) != (
                asset.get("segment_start_ms"),
                asset.get("segment_end_ms"),
            ):
                audit.fail.append(f"{rel}: cited segment boundaries disagree with delivery report")
        start, end = asset.get("segment_start_ms"), asset.get("segment_end_ms")
        if (
            start is not None
            and end is not None
            and any(not start <= t < end for t in asset.get("sampled_times_ms", []))
        ):
            audit.fail.append(f"{rel}: sampled video time falls outside the claimed segment")
    for rec in plan["creative_recommendations_json"]:
        if not rec.get("element") or not rec.get("proposed_change"):
            audit.fail.append("creative recommendation lacks an element or concrete edit")
        if rec.get("source_id") and rec["source_id"] not in cited:
            audit.fail.append("creative recommendation refers to an uncited source")
        ad = ads.get(rec.get("ad_variant_id"), {})
        element = str(rec.get("element", "")).lower()
        if (
            ad.get("media_path")
            and re.search(r"video|scene|image|opening|frame|artwork|shot", element)
            and not assets
        ):
            audit.review.append("visual recommendation lacks verifiable local media inspection")
    if model.get("status") in ("unavailable", "failed", "partial"):
        audit.review.append(
            "creative inspection incomplete: " + str(model.get("reason", "verify visual claims"))[:160]
        )
    audit.checked.append(
        f"cross-checked retrieval/decision traces and {len(assets) + len(clearance_assets)} local creative asset records"
    )


def verify_requested_support(ev, plan, trace, allowed, cited, audit):
    """Check explicit client follow-ups that an otherwise feasible allocation can omit."""
    req = ev["request"]
    q = req["question"].casefold()
    notes = trace.get("insights", [])
    if isinstance(notes, dict):
        notes = notes.get("trace", [])
    kinds = set()
    for item in notes:
        if not isinstance(item, dict):
            continue
        kinds.add(item.get("calculation"))
        needed = set(item.get("source_ids", []))
        if needed - allowed:
            audit.fail.append("insight cites evidence outside the retrieval cutoff")
        if needed and not needed <= cited:
            audit.review.append("an insight's supporting records are absent from the submitted citations")
    search = trace.get("evidence_search") or {}
    for item in search.get("ranked", []):
        if item.get("source_id") not in allowed:
            audit.fail.append("ranked evidence note cannot be traced to this request")
    required = (
        (r"usable benchmark|reference extract|engagement target", "benchmark", "benchmark comparability"),
        (
            r"one credited order were reversed|one order were reversed",
            "retained_value_sensitivity",
            "one-outcome net-contribution sensitivity",
        ),
        (r"percentage.point cushion", "guardrail_margin", "distance from the protected limit"),
        (
            r"most additional .*tolerate|worst.case rate",
            "unresolved_range",
            "best/worst bounds for the pending fixed cohort",
        ),
        (
            r"signed seven.day reconciliation",
            "snapshot_reconciliation",
            "which signed history supersedes alternatives",
        ),
        (
            r"(?:both|two) funded .*combined|pooled .*funded",
            "pooled_funded_scopes",
            "combined financed-cohort calculation",
        ),
    )
    for trigger, kind, label in required:
        if re.search(trigger, q) and kind not in kinds:
            audit.review.append("request calls for " + label + "; traced calculation missing")
    for did in set(re.findall(r"\bdelivery_\w+\b", req["question"])):
        retrieved = {r["delivery_id"] for r in [*ev["deliveries"], *ev.get("peer_deliveries", [])]}
        if did not in retrieved:
            audit.review.append(f"{did}: named evidence unavailable by cutoff")
        elif did not in cited:
            audit.review.append(f"{did}: named reference lacks citation")
    if any(w in q for w in ("worst-case rate", "worst-case guardrail")) and not any(
        m.get("secondary", {}).get("worst_case_pct") is not None for m in plan["decision_metrics_json"]
    ):
        audit.fail.append("requested worst-case decision lacks quantitative bounds")
    if "test" in q and re.search(
        r"\b(?:test inventory|per.arm minimum|test slot|media per arm|media for each arm)\b", q
    ):
        if not any(
            c.get("estimated_cost_usd") is not None
            for c in plan["comparisons_json"]
            if c.get("status") == "proposed"
        ):
            audit.review.append("requested test inventory or arm price lacks a priced proposal")
    if any(
        w in q
        for w in (
            "visual detail",
            "precise timestamp",
            "production brief",
            "describe the new image",
            "new creative",
        )
    ):
        if not plan["creative_recommendations_json"]:
            audit.review.append("client's creative request lacks a creative recommendation")
    if "separate" in q and "zero live-mode" in q:
        secondary = {
            r["report_id"] for r in ev["secondary_reports"] if r["metric"] == "live_mode_misrouting_rate"
        }
        if secondary and not secondary.intersection(cited):
            audit.review.append("secondary live-mode audit lacks its own source citation")
    audit.checked.append(
        f"audited {len(notes)} decision calculations and {len(search.get('ranked', []))} retrieved notes"
    )


def _run(ev, plan, trace, dataset, audit):
    req = ev["request"]
    if set(plan) != set(COLUMNS) or plan["case_id"] != req["case_id"]:
        audit.fail.append("wrong case ID or output fields")
        return
    if any(
        not isinstance(plan[k], list) or not all(isinstance(r, dict) for r in plan[k])
        for k in COLUMNS
        if k.endswith("_json")
    ):
        audit.fail.append("structured fields must be arrays of objects")
        return
    if not ev.get("brief", {}).get("text") or req["campaign_id"] not in ev["brief"]["text"]:
        audit.fail.append("missing or mismatched campaign brief")
    allowed, late = raw_sources(ev)
    if late:
        audit.fail.append(f"as-of breach in retrieved records: {late}")
    refs = plan["evidence_refs_json"]
    cited = {r["source_id"] for r in refs}
    if not refs or not all(r.get("detail", "").strip() for r in refs) or cited - allowed:
        audit.fail.append("missing/invalid evidence references: " + str(sorted(cited - allowed)))
    audit.checked.append(f"verified {len(cited)} references against retrieved sources as of {req['as_of']}")
    raw = verify_metrics(ev, plan, audit)
    verify_spend(ev, plan, raw, trace, cited, audit)
    verify_experiments(ev, plan, raw, cited, audit)
    verify_trace_media(ev, plan, trace, cited, dataset, audit)
    verify_requested_support(ev, plan, trace, allowed, cited, audit)
    if len(plan["rationale"].split()) < 5:
        audit.fail.append("decision lacks an explanatory rationale")


def assess(evidence, plan, trace, dataset=DATASET):
    audit = Audit()
    try:
        _run(evidence, plan, trace, dataset, audit)
    except (
        KeyError,
        TypeError,
        ValueError,
        InvalidOperation,
        AttributeError,
        ArithmeticError,
        OSError,
    ) as exc:
        audit.fail.append(f"malformed or unverifiable record: {type(exc).__name__}: {exc}")
    return audit.result()
