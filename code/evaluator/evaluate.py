from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluator.scoring import assess_case
from src.data_loader import CampaignRequest, load_requests
from src.database import CampaignDatabase
from src.validator import JSON_FIELDS, OUTPUT_FIELDS, parse_json_cell, validate_plan


def evaluate(request_path: Path, output_path: Path, dataset_dir: Path, evaluation_dir: Path) -> dict[str, int]:
    requests = load_requests(request_path)
    with output_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != OUTPUT_FIELDS:
            raise ValueError(f"Incorrect output header: expected {OUTPUT_FIELDS}, found {reader.fieldnames}")
        rows = list(reader)
    output_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_id = row.get("case_id", "")
        if not case_id or case_id in output_by_id:
            raise ValueError(f"Missing or duplicate output case_id: {case_id!r}")
        for field in JSON_FIELDS:
            row[field] = parse_json_cell(row[field], field)
        for field in ("unallocated_budget_usd",):
            row[field] = float(row[field])
        output_by_id[case_id] = row
    expected_ids = {request.case_id for request in requests}
    actual_ids = set(output_by_id)
    if actual_ids != expected_ids:
        raise ValueError(
            f"Output case coverage mismatch: missing={sorted(expected_ids - actual_ids)[:10]}, "
            f"unexpected={sorted(actual_ids - expected_ids)[:10]}"
        )
    with CampaignDatabase(dataset_dir) as database:
        ads = database.ads()
        scopes = {
            row["scope_id"]: row
            for row in database.rows("case_scopes", "case_scopes", "SELECT * FROM case_scopes")
        }
        verdicts = []
        counts = {"PASS": 0, "REVIEW": 0, "FAIL": 0}
        for request in requests:
            output = output_by_id[request.case_id]
            failures = validate_plan(output, request)
            if failures:
                verdict, reasons = "FAIL", failures
            else:
                case_scopes = database.scopes(request.case_id)
                case_scope_ids = {row["scope_id"] for row in case_scopes}
                case_deliveries = database.deliveries(sorted(case_scope_ids), request.as_of)
                delivery_ids = [row["delivery_id"] for row in case_deliveries]
                all_outcomes = database.all_outcome_reports(delivery_ids)
                secondary_rows = database.secondary_reports(delivery_ids, request.secondary_metric)
                case_limits = database.limits(sorted(case_scope_ids), request.as_of)
                comparisons = database.ab_tests(delivery_ids, request.as_of)
                segments = database.video_segments(delivery_ids, request.as_of)
                case_source_ids = (
                    case_scope_ids
                    | {request.case_id, request.campaign_id}
                    | {
                        ad_id for ad_id, ad in ads.items()
                        if ad.get("campaign_id") == request.campaign_id or ad.get("ad_source") == "peer"
                    }
                    | set(delivery_ids)
                    | {row["report_id"] for row in all_outcomes if row["reported_on"] <= request.as_of}
                    | {row["report_id"] for row in secondary_rows if row["reported_on"] <= request.as_of}
                    | {row["limit_id"] for row in case_limits}
                    | {row["comparison_id"] for row in comparisons}
                    | {row["segment_report_id"] for row in segments}
                )
                limits: dict[tuple[str, str], dict[str, Any]] = {}
                for item in case_limits:
                    limits[(item["scope_id"], item["ad_id"])] = item
                verdict, reasons = assess_case(request, output, scopes, ads, limits, case_source_ids)
            counts[verdict] += 1
            evidence = ", ".join(item["source_id"] for item in output["evidence_refs_json"][:6]) or "none"
            verdicts.append(f"### {request.case_id} - {verdict}\n\n- Reason: {' '.join(reasons)}\n- Supporting evidence: {evidence}\n")
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    report = [
        "# Full-run evaluation",
        "",
        f"Requests evaluated: {len(requests)}. Verdict counts: {counts['PASS']} PASS, {counts['REVIEW']} REVIEW, {counts['FAIL']} FAIL.",
        "",
        "Checks cover exact CSV fields and case coverage, valid JSON arrays, budget reconciliation, case-scope eligibility, client ad ownership, funded metric status, case-specific source references, arithmetic consistency of reported metrics, and signed-handoff creative clearance where a supplied asset has a locally reviewed profile. REVIEW means the request requires actual visual interpretation not covered by the local image profiles; FAIL means a mechanical, evidence, budget, or known-creative-clearance check failed. Neither PASS nor REVIEW is an official challenge score. The official problem asks for creative inspection when relevant but does not mandate a named inference API or multimodal provider. Video frames are not semantically interpreted, and no statistical significance or unpublished score weights are claimed.",
        "",
        *verdicts,
    ]
    (evaluation_dir / "evaluation.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    (evaluation_dir / "usage_report.md").write_text(
        "\n".join([
            "# Model usage and cost report",
            "",
            f"Full-run requests: {len(requests)}.",
            "",
            "| Provider | Model | Calls | Input tokens | Output tokens | Total tokens | API cost |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            "| None (deterministic local-only implementation) | None | 0 | 0 | 0 | 0 | $0.00 |",
            "",
            f"Average tokens per request: 0 / {len(requests)} = 0. No model invocation occurred, so the measured external model-token usage and API cost are zero (not estimates).",
            "",
            "The run is deterministic for fixed input files and Python/SQLite behavior. Twelve supplied still-image assets have narrowly scoped, locally reviewed observations used only to check matching signed placement requirements; this is not runtime image recognition and does not generalize to other assets. Video frames are not semantically interpreted; available segment counts/timestamps are engagement metadata only. No multimodal inference or external API was called, and there is no model nondeterminism or external API configuration.",
        ]) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return counts
