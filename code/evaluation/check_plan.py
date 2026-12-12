"""Independent checks for a cost-per-outcome plan with a seven-day uninstall limit."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_evidence import DATASET, get_case_evidence


COLUMNS = (
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
)
CENT = Decimal("0.01")


def number(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("amount must be finite")
    return result


def snapshot(rows, delivery_id, cutoff, **criteria):
    candidates = (r for r in rows if r["delivery_id"] == delivery_id and r["reported_on"] <= cutoff
                  and all(r[k] == v for k, v in criteria.items()))
    return max(candidates, key=lambda r: r["reported_on"], default=None)


def raw_metrics(request, delivery, evidence):
    did, cutoff = delivery["delivery_id"], request["as_of"]
    order = snapshot(evidence["outcome_reports"], did, cutoff, stage="outcome",
                     event=request["success_event"])
    guard = snapshot(evidence["secondary_reports"], did, cutoff, metric=request["secondary_metric"])
    count = order["count"] if order else None
    cost = number(delivery["spend_usd"]) / count if count else None
    numerator = guard["numerator"] if guard else None
    denominator = guard["denominator"] if guard else None
    rate = None
    passed = None
    status = "pending" if guard and guard["settles_on"] and denominator != 0 else "unavailable"
    if guard and denominator and numerator is not None and guard["window_days"] <= 7:
        rate = 100 * Decimal(numerator) / denominator
        status = "confirmed" if guard["window_days"] == 7 else "partial_window"
        if status == "confirmed":
            limit = number(request["secondary_limit_pct"])
            passed = rate <= limit if request["secondary_operator"] == "<=" else rate >= limit
    cost_status = "confirmed" if cost is not None else "pending" if order and order["settles_on"] else "unavailable"
    return dict(cost=cost, cost_status=cost_status, rate=rate, rate_status=status, passed=passed,
                count=count, numerator=numerator, denominator=denominator,
                sources={r["report_id"] for r in (order, guard) if r})


def same_value(shown, observed):
    if observed is None or shown is None:
        return observed is None and shown is None
    return abs(number(shown) - observed) <= CENT / 2


def metric_checks(row, raw, request):
    p, s = row["primary"], row["secondary"]
    return (
        p["name"] == request["objective"] and p["unit"] == "USD"
        and p["status"] == raw["cost_status"] and same_value(p["value"], raw["cost"])
        and s["name"] == request["secondary_metric"] and s["unit"] == "percent"
        and s["operator"] == request["secondary_operator"]
        and number(s["limit"]) == number(request["secondary_limit_pct"])
        and s["status"] == raw["rate_status"] and same_value(s["value"], raw["rate"])
        and s["meets_limit"] is raw["passed"]
    )


def placement(row):
    return row["scope"]["scope_id"], row["ad_variant_id"]


def check_spend(evidence, plan, raw, groups, cited):
    problems = []
    req = evidence["request"]
    budget = number(req["budget_usd"])
    remainder = number(plan["unallocated_budget_usd"])
    scopes = {s["scope_id"]: s for s in evidence["scopes"]}
    owned = {a["ad_id"] for a in evidence["ads"] if a["ad_source"] == "campaign"
             and a["campaign_id"] == req["campaign_id"]}
    caps, ranks, limit_sources = {}, {}, {}
    for key, ids in groups.items():
        sid, aid = key
        scope = scopes[sid]
        if (aid not in owned or not scope["eligible"] or scope["case_id"] != req["case_id"]
                or any(raw[i]["passed"] is not True or not raw[i]["cost"] for i in ids)):
            continue
        limits = (r for r in evidence["ad_limits"] if (r["scope_id"], r["ad_id"]) == key
                  and max(r["effective_on"], r["reported_on"]) <= req["as_of"])
        limit = max(limits, key=lambda r: (r["effective_on"], r["reported_on"]), default=None)
        if limit:
            limit_sources[key] = limit["limit_id"]
        cap = budget
        if limit and limit["max_spend_usd"] is not None:
            cap = min(cap, number(limit["max_spend_usd"]))
        costs = [raw[i]["cost"] for i in ids]
        if limit and limit["remaining_capacity"] is not None:
            cap = min(cap, limit["remaining_capacity"] * min(costs))
        caps[key] = cap.quantize(CENT, rounding=ROUND_DOWN)
        ranks[key] = max(costs)

    assigned, by_scope = {}, defaultdict(Decimal)
    detailed = any("delivery_id" in m for m in plan["decision_metrics_json"])
    for row in plan["allocations_json"]:
        key = placement(row)
        amount = number(row["allocation_usd"])
        if amount <= 0 or amount != amount.quantize(CENT):
            problems.append(f"{key}: allocation must be positive whole cents")
        if key in assigned:
            problems.append(f"{key}: duplicate allocation")
        assigned[key] = assigned.get(key, Decimal(0)) + amount
        by_scope[key[0]] += amount
        if key not in caps or assigned[key] > caps[key]:
            problems.append(f"{key}: funding is unsupported or exceeds the ad limit")
        if detailed and (key[0] not in cited or (key in limit_sources and limit_sources[key] not in cited)):
            problems.append(f"{key}: funding lacks the eligible scope or applicable ad limit citation")
        for did in groups.get(key, []):
            if not raw[did]["sources"] <= cited:
                problems.append(f"{did}: funding lacks underlying outcome/guardrail citations")

    if remainder < 0 or remainder != remainder.quantize(CENT) or sum(assigned.values()) + remainder != budget:
        problems.append("allocations and nonnegative unallocated cents must reconcile to the budget")
    scope_caps = {sid: budget if s["max_spend_usd"] is None else number(s["max_spend_usd"])
                  for sid, s in scopes.items()}
    for sid, amount in by_scope.items():
        if sid not in scope_caps or amount > scope_caps[sid]:
            problems.append(f"{sid}: unknown scope or scope cap exceeded")
    for key, cap in caps.items():
        if cap - assigned.get(key, 0) < CENT:
            continue
        scope_room = scope_caps[key[0]] - by_scope[key[0]]
        if remainder >= CENT and scope_room >= CENT:
            problems.append(f"{key}: unallocated money could fund a supported placement")
        for other, amount in assigned.items():
            if (amount >= CENT and other in ranks and ranks[other] > ranks[key]
                    and (other[0] == key[0] or scope_room >= CENT)):
                problems.append(f"{other}: a cheaper compliant placement {key} still has room")
    return problems


def check_comparisons(plan, evidence, raw, deliveries, cited):
    problems = []
    req = evidence["request"]
    designs = defaultdict(lambda: defaultdict(set))
    for row in evidence["ab_tests"]:
        if row["reported_on"] <= req["as_of"] and row["delivery_id"] in deliveries:
            designs[row["comparison_id"]][row["arm_id"]].add(row["delivery_id"])
    seen, proposals = set(), []
    for comp in plan["comparisons_json"]:
        if not all(isinstance(comp[k], list) and comp[k] and all(isinstance(v, str) and v.strip() for v in comp[k])
                   for k in ("arms", "varied", "held_fixed")):
            problems.append("comparison needs arms, varied elements and fixed conditions")
        if comp["status"] == "proposed":
            proposals.append(comp)
            if (comp.get("comparison_id") is not None or len(set(comp["arms"])) != 2
                    or not comp.get("decision_rule")):
                problems.append("future test must identify two arms and a switching rule")
            continue
        cid = comp["comparison_id"]
        if comp["status"] != "analyzed" or cid not in designs or cid in seen:
            problems.append(f"{cid}: unknown, duplicate, or invalid completed comparison")
            continue
        seen.add(cid)
        if set(comp["arms"]) != set(designs[cid]) or cid not in cited or not comp.get("finding"):
            problems.append(f"{cid}: finding must cite the design and include both observed arms")
        # Structured figures allow exact checks. The published sample puts them in prose.
        results = comp.get("arm_results")
        finding = comp.get("finding", "")
        dollars = [number(v) for v in re.findall(r"\$([\d.]*\d)", finding)]
        rates = [number(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*%", finding)]
        if results is None:
            for ids in designs[cid].values():
                if len(ids) != 1:
                    problems.append(f"{cid}: multi-delivery arm needs checkable combined figures")
                    continue
                m = raw[next(iter(ids))]
                if (m["cost"] is not None and not any(same_value(v, m["cost"]) for v in dollars)
                        or m["rate"] is not None and not any(same_value(v, m["rate"]) for v in rates)):
                    problems.append(f"{cid}: finding lacks the observed cost and uninstall rate")
            continue
        if {r["arm_id"] for r in results} != set(designs[cid]) or len(results) != len(designs[cid]):
            problems.append(f"{cid}: missing or repeated arm results")
        design_records = [record for record in evidence["ab_tests"]
                          if record["comparison_id"] == cid and record["reported_on"] <= req["as_of"]]
        if (not {record["changed_element"] for record in design_records}.issubset(comp["varied"])
                or not {record["held_fixed"] for record in design_records}.issubset(comp["held_fixed"])):
            problems.append(f"{cid}: structured report misstates the recorded experimental design")
        for arm in results:
            arm_id = arm["arm_id"]
            actual = arm["deliveries"]
            if ({r["delivery_id"] for r in actual} != designs[cid].get(arm_id)
                    or len(actual) != len(designs[cid].get(arm_id, set()))):
                problems.append(f"{cid}/{arm_id}: delivery membership does not match recorded experiment")
            for arm_row in actual:
                did = arm_row["delivery_id"]
                if did not in deliveries:
                    problems.append(f"{cid}: unrecognized delivery {did}")
                    continue
                d, m = deliveries[did], raw[did]
                if (did not in finding or
                        m["cost"] is not None and not any(same_value(v, m["cost"]) for v in dollars) or
                        m["rate"] is not None and not any(same_value(v, m["rate"]) for v in rates)):
                    problems.append(f"{cid}/{did}: finding omits the recorded delivery, cost or rate")
                if (arm_row["ad_variant_id"] != d["ad_id"] or arm_row["scope_id"] != d["scope_id"]
                        or set(arm_row["report_ids"]) != m["sources"] or not m["sources"] <= cited
                        or arm_row["qualifying_outcomes"] != m["count"] or arm_row["uninstall_numerator"] != m["numerator"]
                        or arm_row["uninstall_denominator"] != m["denominator"]
                        or arm_row["spend_usd"] != d["spend_usd"] or not metric_checks(arm_row, m, req)):
                    problems.append(f"{cid}/{did}: arm's reported figures disagree with raw counts")
    if seen != {cid for cid, arms in designs.items() if len(arms) >= 2}:
        problems.append("completed comparison missing from plan")

    segments = {r["segment_report_id"]: r for r in evidence["video_segment_metrics"]
                if r["reported_on"] <= req["as_of"] and r["delivery_id"] in deliveries}
    request_text = req["question"].lower()
    if "opening" in request_text and "test" in request_text:
        if not proposals or not plan["creative_recommendations_json"]:
            problems.append("requested opening test or creative recommendation is absent")
        for test in proposals:
            source = test.get("source_id")
            if source is not None and (source not in segments or source not in cited):
                problems.append("proposed opening needs a cited segment")
            if source in segments and "scope" in test:
                actual_scope = deliveries[segments[source]["delivery_id"]]["scope_id"]
                if test["scope"].get("scope_id") != actual_scope:
                    problems.append("proposed opening uses a segment from another placement")
            rule = str(test.get("decision_rule", "")).lower()
            if "cost" not in rule or "uninstall" not in rule:
                problems.append("proposed switching rule must address cost and uninstall outcomes")
        for creative in plan["creative_recommendations_json"]:
            source = creative.get("source_id")
            if source not in segments or source not in cited:
                problems.append("creative recommendation lacks its cited source segment")
                continue
            seg = segments[source]
            d = deliveries[seg["delivery_id"]]
            stamps = re.findall(r"(\d+):(\d\d(?:\.\d+)?)", creative.get("reference", ""))
            bounds = [int((int(m) * 60 + Decimal(s)) * 1000) for m, s in stamps]
            if (creative.get("ad_variant_id") != d["ad_id"] or not creative.get("proposed_change")
                    or creative.get("scope", {"scope_id": d["scope_id"]}).get("scope_id") != d["scope_id"]
                    or bounds != [seg["segment_start_ms"], seg["segment_end_ms"]]):
                problems.append(f"{source}: ad/timestamp/change does not match the source window")
    return problems


def _evaluate(evidence, plan):
    req = evidence["request"]
    if (req["objective"], req["secondary_metric"]) != ("cost_per_outcome", "seven_day_uninstall_rate"):
        return ["this evaluator supports cost per outcome with a seven-day uninstall rate"]
    if set(plan) != set(COLUMNS) or plan["case_id"] != req["case_id"]:
        return ["plan has the wrong fields or case ID"]
    if any(not isinstance(plan[c], list) or not all(isinstance(r, dict) for r in plan[c])
           for c in COLUMNS if c.endswith("_json")):
        return ["JSON fields must be arrays of objects"]
    problems = []
    cutoff = req["as_of"]
    if not evidence["brief"]["text"].strip() or req["campaign_id"] not in evidence["brief"]["text"]:
        problems.append("case brief is missing or mismatched")
    sources = {req["case_id"], req["campaign_id"], evidence["brief"]["path"]}
    deliveries = {d["delivery_id"]: d for d in evidence["deliveries"] if d["delivery_date"] <= cutoff}
    if len(deliveries) != len(evidence["deliveries"]):
        problems.append("retrieved future or duplicate delivery")
    groups = defaultdict(list)
    for did, d in deliveries.items():
        groups[(d["scope_id"], d["ad_id"])].append(did)
    raw = {did: raw_metrics(req, d, evidence) for did, d in deliveries.items()}
    sources.update(deliveries)
    sources.update(s["scope_id"] for s in evidence["scopes"] if s["case_id"] == req["case_id"])
    sources.update(a["ad_id"] for a in evidence["ads"])
    for table, id_field in (("outcome_reports", "report_id"), ("secondary_reports", "report_id"),
                            ("ab_tests", "comparison_id"), ("video_segment_metrics", "segment_report_id"),
                            ("ad_limits", "limit_id")):
        for row in evidence[table]:
            if (row["reported_on"] > cutoff or row.get("effective_on", "") > cutoff
                    or ("delivery_id" in row and row["delivery_id"] not in deliveries)):
                problems.append(f"{table}: retrieved out-of-scope or late record {row[id_field]}")
            else:
                sources.add(row[id_field])
    cited = {ref["source_id"] for ref in plan["evidence_refs_json"]}
    if cited - sources or any(not item.get("detail") for item in plan["evidence_refs_json"]):
        problems.append(f"invalid citation or missing detail: {sorted(cited - sources)}")
    observed = set()
    for m in plan["decision_metrics_json"]:
        key = placement(m)
        ids = groups.get(key, [])
        did = m.get("delivery_id") or (ids[0] if len(ids) == 1 else None)
        if did not in ids or did in observed or not metric_checks(m, raw[did], req):
            problems.append(f"{key}/{did}: duplicate, unsupported or incorrect placement metrics")
        observed.add(did)
    if observed != set(deliveries):
        problems.append("delivery metrics do not cover the worked case's decision evidence")
    problems.extend(check_spend(evidence, plan, raw, groups, cited))
    problems.extend(check_comparisons(plan, evidence, raw, deliveries, cited))
    if not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        problems.append("missing rationale")
    return problems


def evaluate_plan(evidence, plan):
    """Return failures, including invalid JSON field structures; [] means checks passed."""
    try:
        return _evaluate(evidence, plan)
    except (KeyError, ValueError, TypeError, AttributeError, InvalidOperation) as exc:
        return [f"malformed plan or evidence: {exc}"]


def evaluate_trace(evidence, plan, trace, dataset=DATASET):
    """Compare retrieval records with a fresh lookup and verify the recorded media attachment."""
    errors = []
    try:
        packet = trace["evidence"]
        for name, expected in evidence.items():
            actual = packet.get(name)
            if isinstance(expected, list) and isinstance(actual, list):
                expected = sorted(json.dumps(r, sort_keys=True) for r in expected)
                actual = sorted(json.dumps(r, sort_keys=True) for r in actual)
            if expected != actual:
                errors.append(f"trace {name} differs from the evidence retrieved at the cutoff")
        if trace["delivery_metrics"] != plan["decision_metrics_json"]:
            errors.append("trace metrics differ from the final plan")
        allocation = trace["allocation"]
        if (allocation["allocations"] != plan["allocations_json"]
                or number(allocation["unallocated_budget_usd"]) != number(plan["unallocated_budget_usd"])):
            errors.append("trace allocation differs from the final plan")
        completed = [c for c in plan["comparisons_json"] if c["status"] == "analyzed"]
        if trace["completed_comparisons"] != completed:
            errors.append("trace comparisons differ from the final plan")
        for rec in plan["creative_recommendations_json"]:
            segment = next(s for s in evidence["video_segment_metrics"]
                           if s["segment_report_id"] == rec["source_id"])
            d = next(d for d in evidence["deliveries"] if d["delivery_id"] == segment["delivery_id"])
            ad = next(a for a in evidence["ads"] if a["ad_id"] == d["ad_id"])
            inspection = trace["media_inspection"]
            media = (dataset / ad["media_path"]).resolve()
            if (dataset.resolve() not in media.parents or not media.is_file()
                    or inspection["media_path"] != ad["media_path"]):
                errors.append("trace did not inspect the attached local media file")
                continue
            start, end = segment["segment_start_ms"], segment["segment_end_ms"]
            quote = inspection["ocr_text"].strip().casefold()
            if (inspection["status"] != "inspected" or inspection["segment_report_id"] != rec["source_id"]
                    or inspection["delivery_id"] != d["delivery_id"]
                    or (inspection["segment_start_ms"], inspection["segment_end_ms"]) != (start, end)
                    or not start <= inspection["sampled_time_ms"] < end
                    or inspection["sha256"] != hashlib.sha256(media.read_bytes()).hexdigest()
                    or not quote or quote not in rec["proposed_change"].casefold()):
                errors.append("creative claim disagrees with the OCR trace, timestamp or asset hash")
    except (KeyError, ValueError, TypeError, AttributeError, InvalidOperation, StopIteration, OSError) as exc:
        errors.append(f"malformed trace: {exc}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("case_id")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--trace", type=Path, help="Compare the recorded run with fresh evidence and the local asset")
    args = parser.parse_args()
    evidence = get_case_evidence(args.case_id, args.sample)
    with args.csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            parser.exit(1, "FAIL: unexpected CSV header\n")
        matches = [row for row in reader if row["case_id"] == args.case_id]
    if len(matches) != 1:
        parser.exit(1, "FAIL: expected exactly one matching case row\n")
    try:
        plan = {k: json.loads(v) if k.endswith("_json") else v for k, v in matches[0].items()}
    except (TypeError, ValueError) as exc:
        parser.exit(1, f"FAIL: invalid CSV JSON: {exc}\n")
    failures = evaluate_plan(evidence, plan)
    if args.trace:
        try:
            failures += evaluate_trace(evidence, plan, json.loads(args.trace.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            failures.append(f"cannot read trace: {exc}")
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        sys.exit(1)
    print(f"PASS {args.case_id}: evidence, delivery metrics, allocation, experiments and segment citations")
