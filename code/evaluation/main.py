#!/usr/bin/env python3
"""Whole-run evaluator for output.csv and the planner's evidence trace."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import (
    CampaignAgent,
    EvidenceStore,
    OUTPUT_COLUMNS,
    _day,
    _number,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _array(value: str, column: str) -> list[dict[str, Any]]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise ValueError(f"{column} is not an array of objects")
    return parsed


def _valid_source_ids(store: EvidenceStore) -> set[str]:
    valid: set[str] = set()
    for collection in store.by_id.values():
        valid.update(collection)
    valid.update(store.briefs)
    valid.update(row["case_id"] for row in store.requests)
    for ad in store.ads.values():
        if ad.get("media_path"):
            valid.add(str(ad["media_path"]).replace("\\", "/"))
    return valid


def evaluate(root: Path) -> tuple[str, dict[str, Any]]:
    store = EvidenceStore(root / "dataset")
    expected = {row["case_id"]: row for row in store.requests}
    output_path = root / "output.csv"
    with output_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        actual_header = reader.fieldnames or []
        output_rows = list(reader)
    traces_path = root / "code" / "traces" / "scored_agent_traces.jsonl"
    traces = {}
    if traces_path.is_file():
        with traces_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    trace = json.loads(line)
                    traces[trace["case_id"]] = trace
    valid_ids = _valid_source_ids(store)
    output_ids = [row.get("case_id", "") for row in output_rows]
    counts = Counter(output_ids)
    by_case = {row.get("case_id", ""): row for row in output_rows}
    source_count = 0
    total_allocations = 0
    total_spend = 0.0
    verdicts: list[tuple[str, str, str]] = []
    issues_total = 0

    def check_case(case_id: str) -> list[str]:
        nonlocal source_count
        issues: list[str] = []
        request = expected[case_id]
        row = by_case.get(case_id)
        if row is None:
            return ["output row missing"]
        budget = _number(request.get("budget_usd"), 0.0) or 0.0
        cutoff = _day(request["as_of"]) or date.min
        try:
            allocations = _array(row["allocations_json"], "allocations_json")
            metrics = _array(row["decision_metrics_json"], "decision_metrics_json")
            _array(row["creative_recommendations_json"], "creative_recommendations_json")
            comparisons = _array(row["comparisons_json"], "comparisons_json")
            references = _array(row["evidence_refs_json"], "evidence_refs_json")
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            return [f"invalid JSON output: {error}"]
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            issues.append("rationale is empty")
        allocation_total = 0.0
        by_scope: dict[str, float] = defaultdict(float)
        by_ad_scope: dict[tuple[str, str], float] = defaultdict(float)
        scope_map = {scope["scope_id"]: scope for scope in store.campaign_scopes(case_id)}
        for allocation in allocations:
            ad_id = str(allocation.get("ad_variant_id") or "")
            scope_id = str((allocation.get("scope") or {}).get("scope_id") or "")
            amount = _number(allocation.get("allocation_usd"))
            if amount is None or amount <= 0 or not math.isfinite(amount):
                issues.append("allocation amount is missing, nonpositive, or non-finite")
                continue
            allocation_total += amount
            by_scope[scope_id] += amount
            by_ad_scope[(ad_id, scope_id)] += amount
            scope = scope_map.get(scope_id)
            ad = store.ads.get(ad_id)
            if not scope or int(scope.get("eligible") or 0) != 1:
                issues.append(f"{ad_id}/{scope_id} is not an eligible case placement")
            if not ad or ad.get("campaign_id") != request["campaign_id"] or ad.get("ad_source") != "campaign":
                issues.append(f"{ad_id} is not a client campaign ad")
            if scope:
                cap = _number(scope.get("max_spend_usd"))
                if cap is not None and by_scope[scope_id] > cap + 0.011:
                    issues.append(f"{scope_id} exceeds its scope cap")
            limit = store.current_limit(scope_id, ad_id, cutoff)
            if limit:
                cap = _number(limit.get("max_spend_usd"))
                if cap is not None and by_ad_scope[(ad_id, scope_id)] > cap + 0.011:
                    issues.append(f"{ad_id}/{scope_id} exceeds its current ad limit")
        if allocation_total > budget + 0.011:
            issues.append("allocations exceed the request budget")
        unallocated = _number(row.get("unallocated_budget_usd"))
        if unallocated is None or abs(unallocated - max(0.0, budget - allocation_total)) > 0.011:
            issues.append("unallocated budget does not reconcile to allocation amounts")
        metric_map = {
            (str(item.get("ad_variant_id")), str((item.get("scope") or {}).get("scope_id"))): item
            for item in metrics
        }
        for allocation in allocations:
            key = (
                str(allocation.get("ad_variant_id")),
                str((allocation.get("scope") or {}).get("scope_id")),
            )
            metric = metric_map.get(key)
            if not metric:
                issues.append(f"{key[0]}/{key[1]} allocation lacks a decision metric")
                continue
            if metric.get("primary", {}).get("status") != "confirmed":
                issues.append(f"{key[0]}/{key[1]} lacks confirmed primary evidence")
            secondary = metric.get("secondary", {})
            if secondary.get("status") not in {"confirmed", "projected"} or secondary.get("meets_limit") is not True:
                issues.append(f"{key[0]}/{key[1]} lacks a passing secondary metric")
            secondary_value = _number(secondary.get("value"))
            secondary_limit = _number(secondary.get("limit"))
            operator = secondary.get("operator") or "<="
            if secondary_value is None or secondary_limit is None:
                issues.append(f"{key[0]}/{key[1]} lacks a measurable secondary-limit check")
            elif (operator == "<=" and secondary_value > secondary_limit) or (
                operator == ">=" and secondary_value < secondary_limit
            ):
                issues.append(f"{key[0]}/{key[1]} secondary value breaches its stated limit")
            if secondary.get("status") == "projected" and not re.search(
                r"worst.case|projected", request["question"], re.IGNORECASE
            ):
                issues.append(f"{key[0]}/{key[1]} uses projected secondary evidence without a request for it")
            if int(metric.get("qualifying_outcomes") or 0) <= 0:
                issues.append(f"{key[0]}/{key[1]} has no confirmed qualifying outcomes")
            for check in metric.get("additional_secondary_checks", []):
                if check.get("status") != "confirmed" or check.get("meets_limit") is not True:
                    issues.append(f"{key[0]}/{key[1]} has a failed or unsettled additional safety check")
        case_refs = [str(item.get("source_id") or "") for item in references]
        if request["case_id"] not in case_refs:
            issues.append("case brief/request is not cited")
        for allocation in allocations:
            ad_id = str(allocation.get("ad_variant_id"))
            scope_id = str((allocation.get("scope") or {}).get("scope_id"))
            if ad_id not in case_refs or scope_id not in case_refs:
                issues.append(f"allocation {ad_id}/{scope_id} is not fully cited")
        required_creative = CampaignAgent._required_creative_tokens(request["question"])
        if required_creative:
            for allocation in allocations:
                ad_id = str(allocation.get("ad_variant_id"))
                scope_id = str((allocation.get("scope") or {}).get("scope_id"))
                limit = store.current_limit(scope_id, ad_id, cutoff)
                if not CampaignAgent._matches_required_creative(
                    {"ad": store.ads.get(ad_id, {}), "limit": limit},
                    required_creative,
                ):
                    issues.append(f"{ad_id}/{scope_id} does not match the placement-required creative")
        for comparison in comparisons:
            if comparison.get("status") == "not_proposed":
                if not re.search(
                    r"only if[^.]{0,100}(?:settled|confirmed)[^.]{0,50}(?:count of )?zero",
                    request["question"],
                    re.IGNORECASE,
                ) or not re.search(
                    r"do not launch|do not recommend|not established",
                    str(comparison.get("decision_rule") or ""),
                    re.IGNORECASE,
                ):
                    issues.append("test was withheld without a matching unmet evidence gate")
                continue
            if comparison.get("status") != "proposed":
                continue
            varied = comparison.get("varied")
            arms = comparison.get("arms")
            if not isinstance(varied, list) or not varied or any(not isinstance(value, str) or not value.strip() for value in varied):
                issues.append("proposed test lacks a concrete varied element")
            if not isinstance(arms, list) or len(arms) < 2:
                issues.append("proposed test lacks two defined arms")
            cost = _number(comparison.get("estimated_cost_usd"))
            available = _number(comparison.get("available_for_test_usd"))
            if cost is not None and available is not None:
                if comparison.get("fits_budget") is not (cost <= available + 0.001):
                    issues.append("proposed test budget-feasibility flag is incorrect")
            deadline = comparison.get("test_result_deadline")
            result_date = comparison.get("expected_result_date")
            if deadline and result_date:
                if comparison.get("fits_deadline") is not (_day(result_date) <= _day(deadline)):
                    issues.append("proposed test deadline-feasibility flag is incorrect")
            elif deadline and comparison.get("fits_deadline") is not None:
                issues.append("proposed test claims deadline feasibility without an expected result date")
        for ref in references:
            source_id = str(ref.get("source_id") or "")
            if source_id not in valid_ids:
                issues.append(f"evidence reference {source_id!r} does not resolve")
            else:
                source_count += 1
        if allocations and not references:
            issues.append("allocated plan has no cited evidence")
        if re.search(r"\btest\b|\ba/b\b", request["question"], re.IGNORECASE) and not comparisons:
            issues.append("request asks about a test but no completed/proposed comparison is present")
        trace = traces.get(case_id)
        if trace is None:
            issues.append("scored evidence trace missing")
        else:
            retrieved = trace.get("retrieved", {})
            if retrieved.get("campaign_brief") != request["campaign_id"]:
                issues.append("trace did not retrieve the matching campaign brief")
            if not set(retrieved.get("eligible_scope_ids", [])).issubset(set(scope_map)):
                issues.append("trace contains a scope outside this request")
        return list(dict.fromkeys(issues))

    if actual_header != OUTPUT_COLUMNS:
        verdicts.append(("__schema__", "FAIL", f"header mismatch: {actual_header}"))
    if len(output_rows) != len(expected):
        verdicts.append(("__coverage__", "FAIL", f"expected {len(expected)} rows, got {len(output_rows)}"))
    if set(output_ids) != set(expected):
        missing = sorted(set(expected) - set(output_ids))
        extra = sorted(set(output_ids) - set(expected))
        verdicts.append(("__case_ids__", "FAIL", f"missing={missing[:10]}, extra={extra[:10]}"))
    duplicates = sorted(case_id for case_id, count in counts.items() if count != 1)
    if duplicates:
        verdicts.append(("__duplicates__", "FAIL", f"non-unique case_ids={duplicates[:10]}"))
    for case_id in expected:
        issues = check_case(case_id)
        issues_total += len(issues)
        verdicts.append(
            (
                case_id,
                "PASS" if not issues else "REVIEW",
                "All structural/evidence/constraint checks passed."
                if not issues
                else "; ".join(issues),
            )
        )
    total_allocations = sum(
        len(_array(row["allocations_json"], "allocations_json"))
        for row in output_rows
        if row.get("allocations_json")
    )
    total_spend = sum(
        sum(
            _number(item.get("allocation_usd"), 0.0) or 0.0
            for item in _array(row["allocations_json"], "allocations_json")
        )
        for row in output_rows
        if row.get("allocations_json")
    )
    passed = sum(status == "PASS" for _, status, _ in verdicts)
    summary = (
        "# Full-run evaluation\n\n"
        f"- Scored requests: **{len(expected)}**\n"
        f"- Output records: **{len(output_rows)}**; exact header: **{'yes' if actual_header == OUTPUT_COLUMNS else 'no'}**\n"
        f"- Unique case coverage: **{len(set(output_ids) & set(expected))}/{len(expected)}**\n"
        f"- Verdicts: **{passed} PASS**, **{len(verdicts) - passed} REVIEW/FAIL**\n"
        f"- Allocations: **{total_allocations}**; rollout spend: **${total_spend:,.2f}**\n"
        f"- Resolved evidence references: **{source_count}**\n"
        "- Checks: exact output schema/coverage, JSON shape, references resolving to supplied records, matching campaign/scope eligibility, budget and observed caps, allocation-to-metric support, all secondary limits, placement-required creative, proposed-test design and available cost/deadline feasibility, and trace-to-request scope consistency.\n\n"
        "A `REVIEW` verdict is an evidence/decision-quality warning, not a claim that the request has no valid answer. `PASS` means all mechanical and support checks above passed; it is not an independent causal or business audit.\n\n"
        "## Per-case verdicts\n\n"
        "| case_id | verdict | reason |\n|---|---|---|\n"
    )
    for case_id, status, reason in verdicts:
        summary += f"| `{case_id}` | **{status}** | {reason.replace('|', '&#124;')} |\n"
    evaluation_path = root / "code" / "evaluation" / "evaluation.md"
    evaluation_path.write_text(summary, encoding="utf-8", newline="\n")
    usage_path = root / "code" / "evaluation" / "usage_report.md"
    usage = f"""# Full-run token usage and cost

Run: the local planner invocation that generated `output.csv` from `dataset/marketing_requests.csv`.

| Provider | Model / method | Calls | Input tokens | Output tokens | Estimated cost |
|---|---|---:|---:|---:|---:|
| Local Python runtime | Campaign-pooled Gamma-Poisson posterior + Jeffreys-prior Beta-Binomial safety model | {len(expected)} | 0 | 0 | $0.00 |
| Hosted LLM/API | None | 0 | 0 | 0 | $0.00 |
| **Total** |  | **{len(expected)} local inferences; 0 hosted calls** | **0** | **0** | **$0.00** |

- Requests in run: **{len(expected)}**
- Total tokens: **0** (the run does not tokenize prompts or call a language model)
- Average tokens per request: **0**
- Estimated total cost: **$0.00**
- Estimated cost per request: **$0.00**

Local posterior sampling uses fixed per-case seeds so scores and output are reproducible. Token counts are zero because no hosted model provider was used; local CPU time is not billed by a model API.
"""
    usage_path.write_text(usage, encoding="utf-8", newline="\n")
    metrics = {
        "requests": len(expected),
        "output_rows": len(output_rows),
        "unique_case_ids": len(set(output_ids) & set(expected)),
        "verdicts": dict(Counter(status for _, status, _ in verdicts)),
        "issues": issues_total,
        "total_allocations": total_allocations,
        "total_spend": round(total_spend, 2),
        "resolved_references": source_count,
    }
    return summary, metrics


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[0]).resolve() if args else Path(__file__).resolve().parents[2]
    _, metrics = evaluate(root)
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())