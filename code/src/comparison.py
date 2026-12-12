from __future__ import annotations

from collections import defaultdict
from typing import Any

from .metrics import aggregate_placement


def analyze_comparisons(database: Any, request: Any, scope_ids: set[str], deliveries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    delivery_by_id = {row["delivery_id"]: row for row in deliveries}
    test_rows = database.ab_tests(list(delivery_by_id), request.as_of)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        groups[row["comparison_id"]].append(row)

    comparisons: list[dict[str, Any]] = []
    refs: list[dict[str, str]] = []
    for comparison_id, rows in groups.items():
        if not any(delivery_by_id[row["delivery_id"]]["scope_id"] in scope_ids for row in rows):
            continue
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_arm[row["arm_id"]].append(row)
        findings: list[str] = []
        complete = True
        arm_ids = sorted(by_arm)
        for arm_id in arm_ids:
            arm_rows = [delivery_by_id[row["delivery_id"]] for row in by_arm[arm_id] if row["delivery_id"] in delivery_by_id]
            if not arm_rows:
                complete = False
                break
            ids = [delivery["delivery_id"] for delivery in arm_rows]
            metrics = aggregate_placement(
                arm_rows,
                database.outcome_reports(ids, request.success_event, request.as_of),
                database.secondary_reports(ids, request.secondary_metric),
                request=request,
            )
            if metrics["outcome_state"] != "confirmed" or metrics["secondary_state"] != "confirmed":
                complete = False
                break
            findings.append(
                f"{arm_id}: spend ${metrics['spend']:.2f}, outcomes {metrics['outcomes']}, "
                f"primary {metrics['primary_value'] if metrics['primary_value'] is not None else 'unavailable'} "
                f"({metrics['primary_name']}), secondary "
                f"{round(metrics['secondary_value'], 2) if metrics['secondary_value'] is not None else 'unavailable'}% "
                f"({request.secondary_metric}), limit {'met' if metrics['meets_limit'] else 'not met'}."
            )
            refs.extend({"source_id": ref, "detail": f"{comparison_id} {arm_id} outcome evidence"} for ref in metrics["outcome_refs"])
            refs.extend({"source_id": ref, "detail": f"{comparison_id} {arm_id} secondary evidence"} for ref in metrics["secondary_refs"])
        if not complete or len(arm_ids) < 2:
            continue
        first = rows[0]
        comparisons.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": arm_ids,
            "varied": [first["changed_element"]],
            "held_fixed": [first["held_fixed"]],
            "finding": " ".join(findings),
        })
        refs.append({"source_id": comparison_id, "detail": "Completed comparison design and assignment"})
    return comparisons, refs
