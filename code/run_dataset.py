"""Run the agent on a complete split and publish the CSV with its evaluation evidence."""

import csv
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from case_evidence import DATASET, get_case_evidence
from evaluation.assess import assess, compare_sample
from media_tools import media_usage


def json_string(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def markdown_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_reports(path, rows, samples, summary, usage):
    total = len(rows)
    counts = Counter(a["verdict"] for _, a in rows)
    lines = [
        "# Campaign agent evaluation",
        "",
        f"Run on {total} {summary['split']} requests. CSV SHA-256 `{summary['output_sha256']}`.",
        "",
        f"**{counts['PASS']} PASS · {counts['REVIEW']} REVIEW · {counts['FAIL']} FAIL**",
        "",
        "PASS means the implemented evidence, metric, budget and output checks passed. REVIEW identifies a decision the checks could verify only partly. FAIL means a checked requirement was violated. Only the practice split has published answers. The checks do not establish the quality of every creative judgement or predict a private leaderboard score.",
        "",
    ]
    if samples:
        comp = summary["practice_comparison"]
        lines.extend(
            [
                f"Published allocations and balances matched in {comp['allocations_exact']}/{total} cases. "
                f"{comp['metric_rows_matched']}/{comp['metric_rows_reference']} published metric pairs matched. "
                f"Experiment type, ID and arm coverage matched in {comp['experiment_coverage_exact']}/{total} cases.",
                "",
                "Detailed reference comparisons are in `practice-comparison.json`.",
                "",
            ]
        )
    lines.extend(
        ["| Case | Verdict | Checks performed | Issues |", "|---|---|---|---|"]
    )
    for case, audit in rows:
        detail = " · ".join(audit["checks"])
        issues = " · ".join(audit["issues"]) or "—"
        lines.append(
            f"| {case} | {audit['verdict']} | {markdown_cell(detail)} | {markdown_cell(issues)} |"
        )
    (path / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rank_batches = usage["embedding_batches"]
    lookups = usage["word_vector_lookups"]
    media = usage["media"]
    engines = ", ".join(summary["retrieval_engines"])
    lines = [
        "# Token usage and estimated model cost",
        "",
        f"Split: {summary['split']}. Requests: {total}. Output SHA-256: `{summary['output_sha256']}`.",
        "",
        "| Provider and model | Calls or operations in this run | Metered input tokens | Metered output tokens | Estimated API cost |",
        "|---|---:|---:|---:|---:|",
        f"| Local evidence retrieval ({engines}) | {rank_batches} embedding scoring batches; {lookups} uncached vocabulary lookups | 0 | 0 | $0.00 |",
        f"| Local Tesseract English OCR | {media.get('fresh_ocr_calls', 0)} OCR invocations | 0 | 0 | $0.00 |",
        f"| Verified cached OCR text from video frames | {media.get('frame_ocr_cache_hits', 0)} frame lookups | 0 | 0 | $0.00 |",
        f"| Content-addressed media observation catalogue | {media.get('visual_description_cache_hits', 0)} verified lookups | 0 | 0 | $0.00 |",
        "| Hosted text or vision generation | 0 | 0 | 0 | $0.00 |",
        "",
        f"**Total metered tokens: 0. Average per request: 0. Estimated total API cost: $0.00. Cost per request: $0.00.**",
        "",
        "The word-embedding model consumes words and returns vectors, and OCR consumes pixels. Neither service bills language-model tokens. The counts above separate scoring calls, word lookups, OCR and cached observations. Development-time coding and visual annotation are outside this inference run. Device time, electricity and development subscriptions are outside the API-cost estimate.",
        "",
        f"Local media reads for hash verification: {media.get('asset_file_reads', 0)}. "
        "The agent accepts a precomputed observation only when the supplied local asset hash matches. "
        "No generated answer rows are cached.",
    ]
    (path / "usage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dataset(sample, output, results_dir, build_plan):
    root = DATASET.parent
    result_dir = (
        results_dir or (root / "sample-results" if sample else root / "code/evaluation")
    ).resolve()
    output = (
        output or (result_dir / "output.csv" if sample else root / "output.csv")
    ).resolve()
    if (
        DATASET.resolve() in output.parents
        or result_dir == DATASET
        or DATASET in result_dir.parents
    ):
        raise ValueError("Keep generated files outside dataset/.")
    result_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    request_file = DATASET / (
        "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
    )
    with request_file.open(encoding="utf-8-sig", newline="") as f:
        cases = [r["case_id"] for r in csv.DictReader(f)]
    if len(set(cases)) != len(cases) or not cases:
        raise ValueError("Empty or duplicate request identifiers")
    with (DATASET / "output.csv").open(encoding="utf-8-sig", newline="") as f:
        columns = next(csv.reader(f))
    audits, comparisons = [], []
    engines, totals = Counter(), Counter()
    before = Counter(media_usage())
    with tempfile.TemporaryDirectory(dir=result_dir) as temp:
        stage = Path(temp)
        (stage / "traces").mkdir()
        with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for i, case in enumerate(cases, 1):
                try:
                    evidence = get_case_evidence(case, sample, DATASET)
                    plan, trace = build_plan(evidence, dataset=DATASET)
                    verdict = assess(evidence, plan, trace, DATASET)
                    if set(plan) != set(columns) or case != plan["case_id"]:
                        raise ValueError("Unexpected plan fields or case ID")
                    writer.writerow(
                        {
                            k: json_string(v) if k.endswith("_json") else v
                            for k, v in plan.items()
                        }
                    )
                    trace["evaluation"] = verdict
                    data = json_string(trace).encode("utf-8")
                    (stage / "traces" / (case + ".json.gz")).write_bytes(
                        gzip.compress(data, mtime=0)
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Stopped at {case} before publishing the batch: {exc}"
                    ) from exc
                audits.append((case, verdict))
                retrieval = trace["evidence_search"]
                engines[retrieval["model"]] += 1
                totals["embedding_batches"] += retrieval.get("calls", 0)
                totals["word_vector_lookups"] += retrieval.get("word_vector_lookups", 0)
                totals["allocations"] += len(plan["allocations_json"])
                totals["creative_recommendations"] += len(
                    plan["creative_recommendations_json"]
                )
                totals["completed_comparisons"] += len(trace["completed_comparisons"])
                totals["proposed_tests"] += len(trace["proposals"])
                if i % 100 == 0:
                    print(f"Generated and checked {i}/{len(cases)}", flush=True)

        # Ground truth is opened only after the entire practice output is on disk.
        with (stage / "predictions.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                raise ValueError("Generated CSV header drifted from the template")
            if sample:
                with (DATASET / "sample_output.csv").open(
                    encoding="utf-8-sig", newline=""
                ) as refs:
                    expected = {r["case_id"]: r for r in csv.DictReader(refs)}
                if set(expected) != set(cases):
                    raise ValueError("Practice reference coverage mismatch")
            parsed_ids = []
            for row in reader:
                parsed_ids.append(row["case_id"])
                if sample:
                    comparisons.append(compare_sample(row, expected[row["case_id"]]))
            if parsed_ids != cases:
                raise ValueError("Generated CSV does not cover the input in order")
        usage = {
            "embedding_batches": totals["embedding_batches"],
            "word_vector_lookups": totals["word_vector_lookups"],
            "media": dict(Counter(media_usage()) - before),
        }
        summary = {
            "split": "practice" if sample else "scored",
            "requests": len(cases),
            "output_sha256": hashlib.sha256(
                (stage / "predictions.csv").read_bytes()
            ).hexdigest(),
            "verdicts": dict(Counter(a["verdict"] for _, a in audits)),
            "retrieval_engines": dict(engines),
            "totals": dict(totals),
            "usage": usage,
        }
        if sample:
            summary["practice_comparison"] = {
                "allocations_exact": sum(
                    c["allocation_and_balance_exact"] for c in comparisons
                ),
                "metric_rows_matched": sum(
                    c["matched_metric_rows"] for c in comparisons
                ),
                "metric_rows_reference": sum(
                    c["reference_metric_rows"] for c in comparisons
                ),
                "experiment_coverage_exact": sum(
                    c["comparison_design_ids_and_arm_coverage_match"]
                    for c in comparisons
                ),
                "creative_ad_coverage_exact": sum(
                    c["creative_ad_ids_match"] for c in comparisons
                ),
                "test_feasibility_mismatches": sum(
                    bool(c["test_feasibility_differences"]) for c in comparisons
                ),
            }
            (stage / "practice-comparison.json").write_text(
                json.dumps(comparisons, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        write_reports(stage, audits, comparisons, summary, usage)
        (stage / "run-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (result_dir / "traces").mkdir(exist_ok=True)
        for item in sorted((stage / "traces").iterdir()):
            os.replace(item, result_dir / "traces" / item.name)
        for name in ["evaluation.md", "usage_report.md", "run-summary.json"] + (
            ["practice-comparison.json"] if sample else []
        ):
            os.replace(stage / name, result_dir / name)
        os.replace(stage / "predictions.csv", output)
    print(json.dumps(summary, indent=2), flush=True)
    return summary
