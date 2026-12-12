from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT))

from campaign_pipeline import (  # noqa: E402
    OUTPUT_FIELDS,
    EvidenceRetriever,
    calculate_decision_metrics,
    load_dataset,
)


JSON_FIELDS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


@dataclass(frozen=True)
class CaseVerdict:
    case_id: str
    checks: tuple[str, ...]
    errors: tuple[str, ...]


@dataclass(frozen=True)
class ValidationSummary:
    request_count: int
    row_count: int
    passed: int
    failed: int
    allocation_count: int
    proposal_count: int
    reference_count: int
    global_errors: tuple[str, ...]
    verdicts: tuple[CaseVerdict, ...]


def _decimal(value: Any, *, field: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field} must be a numeric value")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} is not numeric") from exc
    if not number.is_finite():
        raise ValueError(f"{field} is not finite")
    return number


def _json_array(row: dict[str, str], field: str) -> list[dict[str, Any]]:
    try:
        value = json.loads(row[field])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} is invalid JSON: {exc.msg}") from exc
    if not isinstance(value, list) or not all(
        isinstance(item, dict) for item in value
    ):
        raise ValueError(f"{field} must be an array of objects")
    return value


def _valid_source_ids(evidence: Any) -> set[str]:
    source_ids = {
        evidence.request.case_id,
        evidence.brief.source_file,
    }
    for attribute, key in (
        ("case_scopes", "scope_id"),
        ("related_scopes", "scope_id"),
        ("ads", "ad_id"),
        ("deliveries", "delivery_id"),
        ("outcome_reports", "report_id"),
        ("secondary_reports", "report_id"),
        ("ad_limits", "limit_id"),
        ("ab_tests", "comparison_id"),
        ("video_segments", "segment_report_id"),
    ):
        source_ids.update(str(row[key]) for row in getattr(evidence, attribute))
    return source_ids


def _validate_case_row(
    evidence: Any,
    row: dict[str, str],
) -> tuple[list[str], list[str], int, int, int]:
    request = evidence.request
    checks: list[str] = []
    errors: list[str] = []
    parsed: dict[str, list[dict[str, Any]]] = {}
    for field in JSON_FIELDS:
        try:
            parsed[field] = _json_array(row, field)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        return checks, errors, 0, 0, 0
    checks.append("JSON arrays parse")

    allocations = parsed["allocations_json"]
    metrics = parsed["decision_metrics_json"]
    creatives = parsed["creative_recommendations_json"]
    comparisons = parsed["comparisons_json"]
    references = parsed["evidence_refs_json"]
    if row["case_id"] != request.case_id:
        errors.append("case_id does not match the scored request")

    eligible_scopes = {
        scope["scope_id"]: scope
        for scope in evidence.case_scopes
        if scope.get("eligible") == 1
    }
    client_ads = {
        ad["ad_id"]: ad
        for ad in evidence.ads
        if ad.get("campaign_id") == request.campaign_id
        and ad.get("ad_source") != "peer"
    }
    metrics_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for metric in metrics:
        try:
            pair = (
                str(metric["ad_variant_id"]),
                str(metric["scope"]["scope_id"]),
            )
            metrics_by_pair[pair] = metric
        except (KeyError, TypeError):
            errors.append("decision metric is missing its ad/scope identifiers")
            continue
        primary = metric.get("primary")
        secondary = metric.get("secondary")
        if not isinstance(primary, dict) or not isinstance(secondary, dict):
            errors.append(f"decision metric {pair} is missing primary/secondary data")
            continue
        for section in (primary, secondary):
            if not {"name", "value", "unit", "status"}.issubset(section):
                errors.append(f"decision metric {pair} has an incomplete metric object")
        if not {"operator", "limit", "meets_limit"}.issubset(secondary):
            errors.append(f"decision metric {pair} has an incomplete secondary limit")
        projection = metric.get("booking_projection")
        if projection is not None:
            required_projection_fields = {
                "reservation_price_usd",
                "historical_spend_usd",
                "historical_qualifying_outcomes",
                "projected_qualifying_outcomes",
                "signed_contribution_per_outcome_usd",
                "incentive_cost_per_outcome_usd",
                "projected_net_contribution_usd",
                "source_limit_id",
            }
            if not isinstance(projection, dict) or not required_projection_fields.issubset(
                projection
            ):
                errors.append(f"booking projection {pair} has incomplete fields")
                continue
            if request.objective != "net_value" or primary.get("status") != "projected":
                errors.append(f"booking projection {pair} has an invalid primary status")
            source_limit = next(
                (
                    row
                    for row in evidence.ad_limits
                    if row["limit_id"] == projection["source_limit_id"]
                    and row["ad_id"] == pair[0]
                    and row["scope_id"] == pair[1]
                ),
                None,
            )
            if (
                source_limit is None
                or not source_limit.get("is_current")
                or date.fromisoformat(source_limit["effective_on"]) > request.as_of
                or date.fromisoformat(source_limit["reported_on"]) > request.as_of
            ):
                errors.append(f"booking projection {pair} lacks active signed terms")
            else:
                try:
                    price = _decimal(
                        projection["reservation_price_usd"],
                        field="booking reservation price",
                    )
                    cap = _decimal(
                        source_limit["max_spend_usd"],
                        field="signed reservation cap",
                    )
                    if price != cap:
                        errors.append(
                            f"booking projection {pair} price differs from signed cap"
                        )
                except (TypeError, ValueError) as exc:
                    errors.append(f"invalid booking projection {pair}: {exc}")
            if not any(
                reference.get("source_id") == projection["source_limit_id"]
                for reference in references
            ):
                errors.append(f"booking projection {pair} has no signed-term citation")
    expected_metrics = calculate_decision_metrics(evidence)
    if metrics != expected_metrics:
        errors.append("decision metrics differ from cutoff-aware recalculation")
    else:
        checks.append("decision metrics match recalculation")

    allocation_by_pair: dict[tuple[str, str], Decimal] = Counter()
    scope_totals: dict[str, Decimal] = Counter()
    for allocation in allocations:
        try:
            ad_id = str(allocation["ad_variant_id"])
            scope_id = str(allocation["scope"]["scope_id"])
            amount = _decimal(allocation["allocation_usd"], field="allocation_usd")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"invalid allocation record: {exc}")
            continue
        if amount <= 0:
            errors.append(f"allocation {ad_id}/{scope_id} is not positive")
        if ad_id not in client_ads:
            errors.append(f"allocation uses non-client or unknown ad {ad_id}")
        scope = eligible_scopes.get(scope_id)
        if scope is None:
            errors.append(f"allocation uses ineligible or unknown scope {scope_id}")
        metric = metrics_by_pair.get((ad_id, scope_id))
        if metric is None:
            errors.append(f"allocation {ad_id}/{scope_id} has no decision metric")
        elif (
            (
                metric["primary"]["status"] != "confirmed"
                and not (
                    request.objective == "net_value"
                    and metric["primary"]["status"] == "projected"
                    and isinstance(metric.get("booking_projection"), dict)
                )
            )
            or metric["secondary"]["status"] != "confirmed"
            or metric["secondary"]["meets_limit"] is not True
        ):
            errors.append(
                f"allocation {ad_id}/{scope_id} lacks supported primary and "
                "passing secondary evidence"
            )
        elif (
            metric["primary"]["status"] == "projected"
            and _decimal(metric["primary"]["value"], field="projected net value") <= 0
        ):
            errors.append(f"allocation {ad_id}/{scope_id} has nonpositive projected net value")
        elif isinstance(metric.get("booking_projection"), dict):
            try:
                reservation_price = _decimal(
                    metric["booking_projection"]["reservation_price_usd"],
                    field="reservation price",
                )
                if amount != reservation_price:
                    errors.append(
                        f"allocation {ad_id}/{scope_id} does not fund the full "
                        "signed reservation"
                    )
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"invalid signed booking projection: {exc}")
        allocation_by_pair[(ad_id, scope_id)] += amount
        scope_totals[scope_id] += amount

    booking_allocation_count = 0
    for allocation in allocations:
        scope_data = allocation.get("scope")
        if not isinstance(scope_data, dict):
            continue
        pair = (
            str(allocation.get("ad_variant_id")),
            str(scope_data.get("scope_id")),
        )
        metric = metrics_by_pair.get(pair)
        if metric is not None and isinstance(
            metric.get("booking_projection"), dict
        ):
            booking_allocation_count += 1
    if booking_allocation_count > 1:
        errors.append("full-booking alternatives must not allocate more than one option")

    unallocated = _decimal(
        row["unallocated_budget_usd"],
        field="unallocated_budget_usd",
    )
    allocated = sum(allocation_by_pair.values(), start=Decimal(0))
    if unallocated < 0 or allocated + unallocated != request.budget_usd:
        errors.append(
            f"budget does not reconcile: allocated {allocated} plus "
            f"unallocated {unallocated} versus request {request.budget_usd}"
        )
    else:
        checks.append("budget reconciles")
    for scope_id, amount in scope_totals.items():
        cap = eligible_scopes[scope_id].get("max_spend_usd")
        if cap is not None and amount > _decimal(cap, field="scope cap"):
            errors.append(f"allocation exceeds scope cap for {scope_id}")
    limits_by_pair: dict[tuple[str, str], list[Decimal]] = {}
    for limit in evidence.ad_limits:
        if limit.get("is_current") and limit.get("max_spend_usd") is not None:
            limits_by_pair.setdefault(
                (limit["ad_id"], limit["scope_id"]), []
            ).append(_decimal(limit["max_spend_usd"], field="ad cap"))
    for pair, amount in allocation_by_pair.items():
        caps = limits_by_pair.get(pair, [])
        if caps and amount > min(caps):
            errors.append(f"allocation exceeds active ad cap for {pair[0]}/{pair[1]}")
    if not any("allocation exceeds" in error for error in errors):
        checks.append("eligibility and active dollar caps respected")

    for creative in creatives:
        if not {"ad_variant_id", "element", "proposed_change", "reference"}.issubset(
            creative
        ):
            errors.append("creative recommendation is missing a required field")
        elif creative["ad_variant_id"] not in client_ads:
            errors.append("creative recommendation cites a non-client ad")

    for comparison in comparisons:
        status = comparison.get("status")
        if status == "analyzed":
            if not comparison.get("comparison_id") or not comparison.get("finding"):
                errors.append("analyzed comparison is missing an ID or finding")
            if not comparison.get("arm_results"):
                errors.append("analyzed comparison has no arm-level results")
        elif status == "proposed":
            if comparison.get("comparison_id") is not None:
                errors.append("proposed comparison must have a null comparison ID")
            if not comparison.get("decision_rule"):
                errors.append("proposed comparison is missing a decision rule")
            cost = comparison.get("estimated_cost_usd")
            if cost is not None:
                try:
                    total_cost = _decimal(cost["total_usd"], field="test total")
                    available = _decimal(
                        comparison["available_for_test_usd"],
                        field="available_for_test_usd",
                    )
                    if comparison["fits_budget"] is not (available >= total_cost):
                        errors.append("test fits_budget does not match its cost")
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(f"invalid test feasibility fields: {exc}")
            if comparison.get("fits_deadline") is not None:
                try:
                    result_date = date.fromisoformat(comparison["result_date"])
                    deadline_date = date.fromisoformat(comparison["deadline_date"])
                    if result_date < request.as_of:
                        errors.append("test result date predates the request cutoff")
                    if comparison["fits_deadline"] is not (
                        result_date <= deadline_date
                    ):
                        errors.append("test fits_deadline does not match its dates")
                except (KeyError, TypeError, ValueError):
                    errors.append("deadline fit has no valid result/deadline date")
            if comparison.get("required_per_arm") is not None:
                try:
                    if (
                        int(comparison["required_per_arm"])
                        > int(comparison["available_per_arm"])
                    ):
                        errors.append("test sample size exceeds signed inventory")
                    delivery_days = (
                        int(comparison["required_per_arm"])
                        + int(comparison["per_arm_per_day"])
                        - 1
                    ) // int(comparison["per_arm_per_day"])
                    if delivery_days != int(comparison["delivery_days"]):
                        errors.append("test delivery duration does not match inventory")
                except (KeyError, TypeError, ValueError, ZeroDivisionError):
                    errors.append("test sample/timing fields are incomplete")
        else:
            errors.append(f"comparison has unsupported status {status!r}")

    valid_source_ids = _valid_source_ids(evidence)
    for reference in references:
        if not {"source_id", "detail"}.issubset(reference):
            errors.append("evidence reference is missing source_id or detail")
            continue
        if reference["source_id"] not in valid_source_ids:
            errors.append(
                f"evidence reference uses unavailable source {reference['source_id']}"
            )
        if not str(reference["detail"]).strip():
            errors.append("evidence reference has an empty detail")
    if not references:
        errors.append("case has no evidence references")
    else:
        checks.append("evidence references resolve to retrieved records")

    if not row.get("rationale", "").strip():
        errors.append("rationale is empty")
    else:
        checks.append("rationale present")
    return (
        checks,
        errors,
        len(allocations),
        sum(comparison.get("status") == "proposed" for comparison in comparisons),
        len(references),
    )


def validate_output(
    *,
    dataset_dir: Path,
    output_path: Path,
    report_path: Path,
) -> ValidationSummary:
    dataset = load_dataset(dataset_dir)
    retriever = EvidenceRetriever(dataset)
    global_errors: list[str] = []
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    try:
        with output_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            header = list(reader.fieldnames or [])
            rows = list(reader)
    except FileNotFoundError:
        global_errors.append(f"output file not found: {output_path}")
    if header != list(OUTPUT_FIELDS):
        global_errors.append(f"header mismatch: {header!r}")
    if len(dataset.requests) != 500:
        global_errors.append(
            f"scored request input has {len(dataset.requests)} rows, expected 500"
        )
    if len(rows) != 500:
        global_errors.append(f"output has {len(rows)} rows, expected 500")

    rows_by_case: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        rows_by_case.setdefault(row.get("case_id", ""), []).append(row)
    scored_ids = {request.case_id for request in dataset.requests}
    extra_ids = sorted(set(rows_by_case) - scored_ids)
    if extra_ids:
        global_errors.append(f"output contains unscored case IDs: {extra_ids[:10]}")

    verdicts: list[CaseVerdict] = []
    allocation_count = proposal_count = reference_count = 0
    for request in dataset.requests:
        case_rows = rows_by_case.get(request.case_id, [])
        if len(case_rows) != 1:
            verdicts.append(
                CaseVerdict(
                    case_id=request.case_id,
                    checks=(),
                    errors=(
                        f"expected one output row, found {len(case_rows)}",
                    ),
                )
            )
            continue
        checks, errors, allocs, proposals, refs = _validate_case_row(
            retriever.retrieve_request(request),
            case_rows[0],
        )
        verdicts.append(
            CaseVerdict(request.case_id, tuple(checks), tuple(errors))
        )
        allocation_count += allocs
        proposal_count += proposals
        reference_count += refs

    failed = sum(bool(verdict.errors) for verdict in verdicts)
    summary = ValidationSummary(
        request_count=len(dataset.requests),
        row_count=len(rows),
        passed=len(verdicts) - failed,
        failed=failed,
        allocation_count=allocation_count,
        proposal_count=proposal_count,
        reference_count=reference_count,
        global_errors=tuple(global_errors),
        verdicts=tuple(verdicts),
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(summary, output_path), encoding="utf-8", newline="\n")
    return summary


def _render_report(summary: ValidationSummary, output_path: Path) -> str:
    lines = [
        "# Full-run Output Validation",
        "",
        f"- Output: `{output_path}`",
        f"- Scored requests: {summary.request_count}",
        f"- Output data rows: {summary.row_count}",
        f"- Case verdicts: {summary.passed} PASS, {summary.failed} FAIL",
        f"- Allocations: {summary.allocation_count}",
        f"- Proposed tests: {summary.proposal_count}",
        f"- Evidence references: {summary.reference_count}",
        "",
        "Checks cover exact CSV header and row coverage, JSON array/object shapes, "
        "cutoff-aware metric recalculation, budget reconciliation, eligible "
        "campaign ads and scopes, active dollar caps, test budget arithmetic, "
        "test inventory and deadline timing, evidence-source resolution, and "
        "rationale presence.",
        "",
    ]
    if summary.global_errors:
        lines.extend(("## Run-level failures", ""))
        lines.extend(f"- FAIL: {error}" for error in summary.global_errors)
        lines.append("")
    lines.extend(("## Per-case verdicts", ""))
    for verdict in summary.verdicts:
        if verdict.errors:
            lines.append(
                f"- **FAIL** `{verdict.case_id}`: {'; '.join(verdict.errors)}"
            )
        else:
            lines.append(
                f"- **PASS** `{verdict.case_id}`: "
                + ", ".join(verdict.checks)
                + "."
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the scored output.csv and write per-case verdicts."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPOSITORY_ROOT / "dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "output.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=CODE_ROOT / "evaluation" / "evaluation.md",
    )
    args = parser.parse_args(argv)
    summary = validate_output(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        report_path=args.report,
    )
    print(
        f"Validated {summary.row_count} rows: "
        f"{summary.passed} passed, {summary.failed} failed; "
        f"report: {args.report.resolve()}."
    )
    return 0 if summary.failed == 0 and not summary.global_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
