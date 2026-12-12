"""Calculate traceable historical primary and secondary metrics per delivery."""

import argparse
import json
import re
from decimal import Decimal
from operator import ge, le

from case_evidence import get_case_evidence
from metric_terms import fixed_audit_bounds, unit_economics


def latest_report(reports, delivery_id, cutoff, **fields):
    """A newer visible snapshot supersedes an older one for the same measure."""
    matches = (
        r for r in reports if r["delivery_id"] == delivery_id and r["reported_on"] <= cutoff
        and all(r[key] == value for key, value in fields.items())
    )
    return max(matches, key=lambda r: r["reported_on"], default=None)


def missing_status(report):
    return "pending" if report and report.get("settles_on") else "unavailable"


def rate_window(metric):
    """Only require a fixed observation window when named by the metric."""
    days = {"one": 1, "two": 2, "three": 3, "five": 5, "seven": 7,
            "fourteen": 14, "twenty_eight": 28, "thirty": 30}
    token = re.search(r"(?:^|_)(\d+|" + "|".join(days) + r")_day(?:_|$)", metric)
    if token:
        return int(token[1]) if token[1].isdigit() else days[token[1]]
    return None


def percentage_metric(name, report, operator, limit):
    threshold = Decimal(str(limit))
    result = {
        "name": name, "unit": "percent", "value": None, "status": missing_status(report),
        "operator": operator, "limit": float(threshold), "meets_limit": None,
    }
    if report is None:
        return result
    numerator, denominator = report["numerator"], report["denominator"]
    if denominator == 0:
        result["status"] = "unavailable"
        return result
    if numerator is None or denominator is None:
        return result
    expected = rate_window(name)
    if expected is not None and report["window_days"] > expected:
        result["status"] = "unavailable"
        return result
    result["value"] = round(100 * numerator / denominator, 2)
    if expected is not None and report["window_days"] < expected:
        result["status"] = "partial_window"
        return result
    # Compare original counts: rounding a percentage can reverse a limit check.
    result["meets_limit"] = {"<=": le, ">=": ge}[operator](100 * numerator, threshold * denominator)
    result["status"] = "confirmed"
    return result


def uninstall_metric(report, operator, limit):
    """Original public helper retained for the first worked exercise."""
    return percentage_metric("seven_day_uninstall_rate", report, operator, limit)


def qualifying_report(evidence, delivery_id):
    request = evidence["request"]
    reports = evidence["outcome_reports"]
    required = re.search(r"\blatest (signed (?:[\w-]+ ){0,2}reconciliation)\b", request["question"], re.I)
    if required:
        definition = required[1].casefold()
        reports = [r for r in reports if definition in (r.get("measurement_definition") or "").casefold()]
    return latest_report(reports, delivery_id, request["as_of"],
                         stage="outcome", event=request["success_event"])


def calculate_delivery_metrics(evidence, delivery):
    request = evidence["request"]
    delivery_id = delivery["delivery_id"]
    if delivery["delivery_date"] > request["as_of"]:
        raise ValueError(f"{delivery_id} had not run by {request['as_of']}.")
    outcome = qualifying_report(evidence, delivery_id)
    reviewed = latest_report(evidence["secondary_reports"], delivery_id, request["as_of"],
                             metric=request["secondary_metric"])
    count = outcome["count"] if outcome else None
    spend = Decimal(str(delivery["spend_usd"]))
    objective = request["objective"]
    primary = {"name": objective, "unit": "count" if objective == "max_confirmed_outcomes" else "USD",
               "value": None, "status": missing_status(outcome)}
    sources = [row["report_id"] for row in (outcome, reviewed) if row]
    extra = {}
    value = None
    if objective == "max_confirmed_outcomes":
        value = count
    elif objective == "cost_per_outcome":
        if count is not None and count > 0:
            value = round(float(spend / count), 2)
    elif objective == "net_value":
        unit, incentive, source = unit_economics(evidence, delivery)
        margin = unit - incentive if unit is not None else None
        extra.update(unit_value_usd=float(unit) if unit is not None else None,
                     unit_contribution_usd=float(margin) if margin is not None else None,
                     incentive_cost_usd=float(incentive))
        if margin is not None:
            sources.append(source)
            if count is not None:
                value = float(round(count * margin - spend, 2))
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    if value is not None:
        primary.update(value=value, status="confirmed")

    secondary = percentage_metric(request["secondary_metric"], reviewed,
                                  request["secondary_operator"], request["secondary_limit_pct"])
    if request["secondary_operator"] == "<=":
        bounds = fixed_audit_bounds(request["question"], reviewed, Decimal(str(request["secondary_limit_pct"])))
        if bounds:
            secondary.update(bounds)
            sources.append(request["case_id"])

    return {
        "delivery_id": delivery_id, "ad_variant_id": delivery["ad_id"],
        "scope": {"scope_id": delivery["scope_id"]}, "spend_usd": delivery["spend_usd"],
        "qualifying_outcomes": count, "primary": primary, "secondary": secondary,
        "secondary_numerator": reviewed["numerator"] if reviewed else None,
        "secondary_denominator": reviewed["denominator"] if reviewed else None,
        "secondary_window_days": reviewed["window_days"] if reviewed else None,
        "report_ids": list(dict.fromkeys(sources)), **extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("--sample", action="store_true", help="Use the practice requests")
    args = parser.parse_args()
    evidence = get_case_evidence(args.case_id, args.sample)
    metrics = [calculate_delivery_metrics(evidence, delivery) for delivery in evidence["deliveries"]]
    print(json.dumps(metrics, indent=2, allow_nan=False))
