"""Plan one campaign request or run the complete scored or practice dataset."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

from allocation import allocate_budget
from case_evidence import DATASET, get_case_evidence
from comparisons import analyzed_comparisons, proposed_tests
from creative import placement_clearance, recommend_creative
from delivery_metrics import calculate_delivery_metrics
from evidence_search import retrieve_notes
from insights import request_insights


def evidence_references(
    evidence, metrics, allocation, comparisons, creative, insights, notes, proposals
):
    request = evidence["request"]
    refs = {
        request["case_id"]: (
            f"Remaining budget ${float(request['budget_usd']):g}, cutoff {request['as_of']}, "
            f"booking deadline {request['decision_deadline']}, secondary limit "
            f"{request['secondary_operator']} {request['secondary_limit_pct']}%."
        ),
        request[
            "campaign_id"
        ]: f"{evidence['brief']['path']} defines the qualifying outcome and audience.",
    }
    for s in evidence["scopes"]:
        refs[s["scope_id"]] = (
            f"{s['region']}, {s['audience']}, {s['channel']}. "
            f"Eligible: {bool(s['eligible'])}. Scope cap (USD): {s['max_spend_usd']}."
        )
    for ad in evidence["ads"]:
        refs[ad["ad_id"]] = (
            f"{ad['brand']} {ad['ad_source']} ad. CTA: {ad['cta']}. Media: {ad['media_path'] or 'text only'}."
        )
    for d in evidence["deliveries"]:
        refs[d["delivery_id"]] = (
            f"{d['ad_id']} in {d['scope_id']} on {d['delivery_date']}, "
            f"${d['spend_usd']:g} spent."
        )
    selected = {ref for metric in metrics for ref in metric["report_ids"]}
    for row in evidence["outcome_reports"]:
        if row["report_id"] in selected:
            count = (
                row["count"] if row["count"] is not None else "pending or unavailable"
            )
            refs[row["report_id"]] = (
                f"{row['event']} for {row['delivery_id']}: {count}, reported {row['reported_on']}."
            )
    for row in evidence["secondary_reports"]:
        if row["report_id"] in selected:
            count = row["numerator"]
            result = (
                f"{count} of {row['denominator']}"
                if count is not None
                else f"Count missing; expected {row['settles_on']}"
            )
            refs[row["report_id"]] = (
                f"{row['metric']} for {row['delivery_id']}, {row['window_days']}-day window: {result}."
            )
    used = {
        ref for decision in allocation["decisions"] for ref in decision["source_ids"]
    }
    for limit in evidence["ad_limits"]:
        if limit["limit_id"] in used:
            refs[limit["limit_id"]] = (
                f"{limit['ad_id']} in {limit['scope_id']}: spending cap "
                f"{limit['max_spend_usd']} USD, remaining capacity {limit['remaining_capacity']}."
            )
    for comparison in comparisons:
        refs[comparison["comparison_id"]] = comparison["finding"]
    limits = {row["limit_id"]: row for row in evidence["ad_limits"]}
    for proposal in proposals:
        cited = list(proposal.get("source_ids", []))
        if proposal.get("source_id"):
            cited.append(proposal["source_id"])
        for key in cited:
            if key in limits:
                refs[key] = limits[key]["reason"]
    for note in notes:
        key = note["source_id"]
        detail = note["text"]
        if detail not in refs.get(key, ""):
            refs[key] = " ".join(filter(None, (refs.get(key), detail)))
    for ref in creative["evidence_refs"] + insights["evidence_refs"]:
        source_id = ref["source_id"]
        refs[source_id] = " ".join(filter(None, (refs.get(source_id), ref["detail"])))
    return [{"source_id": key, "detail": value} for key, value in refs.items()]


def explain_plan(evidence, metrics, allocation):
    request = evidence["request"]
    scopes = {r["scope_id"]: r for r in evidence["scopes"]}
    ads = {r["ad_id"]: r for r in evidence["ads"]}
    reports = {r["report_id"]: r for r in evidence["secondary_reports"]}

    def placement(row):
        ad = ads[row["ad_variant_id"]]
        media = ad["media_path"]
        kind = (
            "video"
            if media.lower().endswith(".mp4")
            else ("image" if media else "text")
        )
        return f"{scopes[row['scope']['scope_id']]['region']} {kind} ({ad['ad_id']})"

    limits = {r["limit_id"]: r for r in evidence["ad_limits"]}
    decisions = {
        (d["scope_id"], d["ad_variant_id"]): d for d in allocation["decisions"]
    }
    bookings = []
    performance = []
    by_delivery = {m["delivery_id"]: m for m in metrics}
    for a in allocation["allocations"]:
        scope_id = a["scope"]["scope_id"]
        amount = a["allocation_usd"]
        decision = decisions[(scope_id, a["ad_variant_id"])]
        cap = ""
        if amount == scopes[scope_id]["max_spend_usd"]:
            cap = " at the scope cap"
        elif any(
            limits[k]["max_spend_usd"] == amount
            for k in decision["source_ids"]
            if k in limits
        ):
            cap = " at the ad spending cap"
        bookings.append(f"${amount:g} to {placement(a)}{cap}")
        matched = [by_delivery[i] for i in decision["delivery_ids"] if i in by_delivery]
        if len(matched) == 1:
            m = matched[0]
            primary, secondary = m["primary"], m["secondary"]
            evidence_text = (
                f"{m['qualifying_outcomes']} qualifying outcomes on ${m['spend_usd']:g}"
            )
            if primary["name"] == "net_value" and primary["value"] is not None:
                evidence_text += f", ${primary['value']:g} historical net contribution"
            elif primary["name"] == "cost_per_outcome" and primary["value"] is not None:
                evidence_text += f", ${primary['value']:g} per outcome"
            if secondary.get("worst_case_pct") is not None:
                protection = f"worst-case {secondary['worst_case_pct']:g}%"
            elif secondary["value"] is not None:
                protection = f"{secondary['value']:g}%"
            else:
                protection = secondary["status"]
            performance.append(
                f"{placement(a)} had {evidence_text}. Its {secondary['name'].replace('_', ' ')} "
                f"was {protection} against the {secondary['operator']} {secondary['limit']:g}% requirement."
            )
    sentences = ["Book " + " and ".join(bookings) + "."] if bookings else []
    sentences.extend(performance)
    # Lead with the closest unfunded alternative, leaving detailed delivery checks in the metrics.
    rejected = sorted(
        metrics,
        key=lambda m: (
            not bool(m["qualifying_outcomes"]),
            m["spend_usd"] / (m["qualifying_outcomes"] or 1),
        ),
    )
    failures = [
        m
        for m in rejected
        if m["secondary"]["meets_limit"] is False
        and m["secondary"].get("value") is not None
    ]
    pending = [m for m in rejected if m["secondary"]["status"] == "pending"]
    for m in failures[:1] + pending[:1]:
        secondary = m["secondary"]
        if secondary["meets_limit"] is False:
            sentences.append(
                f"{placement(m)} recorded {secondary['value']:g}% {secondary['name'].replace('_', ' ')} "
                f"against a {secondary['operator']} {secondary['limit']:g}% limit."
            )
        if secondary["status"] == "pending":
            report = next((reports[r] for r in m["report_ids"] if r in reports), None)
            if report and report["settles_on"]:
                due = report["settles_on"]
                timing = "after" if due > request["decision_deadline"] else "by"
                sentences.append(
                    f"{placement(m)} has a {secondary['name'].replace('_', ' ')} report due {due}, "
                    f"{timing} the {request['decision_deadline']} booking deadline."
                )
    balance = allocation["unallocated_budget_usd"]
    if balance:
        sentences.append(
            f"Hold ${balance:g}. Revisit the balance if an eligible placement gains capacity "
            "or fresh qualifying results support another placement within the limit."
        )
    return (
        " ".join(sentences)
        or "No eligible placements are supported at the decision date."
    )


def build_plan(evidence, dataset=DATASET):
    """Return the eight output fields and an audit trail for the worked request."""
    metrics = [calculate_delivery_metrics(evidence, d) for d in evidence["deliveries"]]
    clearance = placement_clearance(evidence, dataset=dataset)
    booking_evidence = dict(evidence, placement_clearance=clearance)
    allocation = allocate_budget(booking_evidence, metrics)
    comparisons = analyzed_comparisons(booking_evidence, metrics)
    creative = recommend_creative(
        booking_evidence, allocation["allocations"], dataset=dataset
    )
    proposals = proposed_tests(evidence, metrics, allocation, creative)
    insights = request_insights(evidence, metrics, allocation)
    metrics = [
        dict(row, **insights["metric_extras"].get(row["delivery_id"], {}))
        for row in metrics
    ]
    notes, retrieval = retrieve_notes(evidence, allocation)
    if not allocation["allocations"]:
        support = list(
            dict.fromkeys(d["reason"] for d in allocation["decisions"] if d["reason"])
        )
    else:
        support = []
        for booking in allocation["allocations"]:
            key = (booking["scope"]["scope_id"], booking["ad_variant_id"])
            authorization = clearance.get(key, {})
            if authorization.get("approved") and authorization.get("presentation_condition"):
                support.append(authorization["presentation_condition"])
    rationale = [
        explain_plan(evidence, metrics, allocation),
        *support[:2],
        *insights["rationale"],
    ]
    if proposals and any("fits_budget" in p for p in proposals):
        for p in proposals:
            if "fits_budget" in p and "estimated_cost_usd" in p:
                if p.get("slot_options") and not p.get("selected_slot"):
                    rationale.append(
                        "None of the quoted test slots meets all the stated requirements. "
                        + p.get(
                            "readiness",
                            "Revisit the inventory or the reporting deadline.",
                        )
                    )
                else:
                    feasible = all(
                        p.get(key, True)
                        for key in ("fits_budget", "fits_inventory", "fits_deadline")
                    )
                    outcome = (
                        "fits the stated terms"
                        if feasible
                        else "must be deferred under the stated terms"
                    )
                    rationale.append(
                        f"The test is priced at ${p['estimated_cost_usd']:g} with "
                        f"${allocation['unallocated_budget_usd']:g} left after rollout and {outcome}."
                    )
                break
    plan = {
        "case_id": evidence["request"]["case_id"],
        "allocations_json": allocation["allocations"],
        "unallocated_budget_usd": allocation["unallocated_budget_usd"],
        "decision_metrics_json": metrics,
        "creative_recommendations_json": creative["recommendations"],
        "comparisons_json": comparisons + proposals,
        "evidence_refs_json": evidence_references(
            evidence,
            metrics,
            allocation,
            comparisons,
            creative,
            insights,
            notes,
            proposals,
        ),
        "rationale": " ".join(dict.fromkeys(s.strip() for s in rationale if s)),
    }
    trace = {
        "evidence": evidence,
        "delivery_metrics": metrics,
        "allocation": allocation,
        "completed_comparisons": comparisons,
        "proposals": proposals,
        "insights": insights["trace"],
        "evidence_search": retrieval,
        "placement_clearance": [
            {"scope_id": sid, "ad_id": aid, **result}
            for (sid, aid), result in clearance.items()
        ],
        "media_inspection": creative["inspection"],
    }
    return plan, trace


def csv_text(plan, dataset):
    with (dataset / "output.csv").open(encoding="utf-8-sig", newline="") as src:
        columns = next(csv.reader(src))
    if set(plan) != set(columns):
        raise ValueError("Plan differs from the supplied CSV schema")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerow(
        {
            k: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if k.endswith("_json")
            else v
            for k, v in plan.items()
        }
    )
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", nargs="?", help="Omit to run every request")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use all practice requests or one practice case",
    )
    parser.add_argument("--output", type=Path, help="CSV output location")
    parser.add_argument("--trace", type=Path, help="JSON trace path for a single case")
    parser.add_argument(
        "--results-dir", type=Path, help="Report and trace directory for a batch"
    )
    args = parser.parse_args()
    from evaluation.assess import assess

    if not args.case_id:
        if args.trace:
            parser.error("--trace is for a single case; use --results-dir for a batch")
        from run_dataset import run_dataset

        run_dataset(args.sample, args.output, args.results_dir, build_plan)
        return
    paths = [p.resolve() for p in (args.output, args.trace) if p]
    if len(paths) != len(set(paths)) or any(
        DATASET.resolve() in p.parents for p in paths
    ):
        parser.error("Use distinct output and trace paths outside dataset/")
    evidence = get_case_evidence(args.case_id, args.sample)
    plan, trace = build_plan(evidence)
    verdict = assess(evidence, plan, trace, DATASET)
    trace["evaluation"] = verdict
    if args.trace:
        args.trace.write_text(
            json.dumps(trace, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    result = csv_text(plan, DATASET)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)
    print(f"{verdict['verdict']} {args.case_id}", file=sys.stderr)
    if verdict["verdict"] == "FAIL":
        parser.exit(1, " | ".join(verdict["issues"]) + "\n")


if __name__ == "__main__":
    main()
