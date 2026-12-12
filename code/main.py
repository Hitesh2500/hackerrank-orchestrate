from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from evaluator.evaluate import evaluate
from src.agent import plan_request
from src.data_loader import load_requests
from src.database import CampaignDatabase
from src.validator import OUTPUT_FIELDS, validate_plan


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "dataset").is_dir() else HERE
DATASET = ROOT / "dataset"
CODE = HERE


def run(request_path: Path, dataset_dir: Path, output_path: Path, trace_path: Path) -> None:
    requests = load_requests(request_path)
    traces: list[dict] = []
    with CampaignDatabase(dataset_dir) as database:
        plans = []
        for request in requests:
            plan, trace = plan_request(database, request)
            failures = validate_plan(plan, request)
            if failures:
                raise ValueError(f"{request.case_id}: generated invalid plan: {'; '.join(failures)}")
            plans.append(plan)
            traces.append(trace)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            row = dict(plan)
            for key in ("allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
                row[key] = json.dumps(row[key], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            writer.writerow(row)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic campaign plans from the supplied local data.")
    parser.add_argument("--requests", type=Path, default=DATASET / "marketing_requests.csv")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument("--trace", type=Path, default=CODE / "evaluation" / "scored_traces.jsonl")
    args = parser.parse_args()
    run(args.requests, args.dataset, args.output, args.trace)
    counts = evaluate(args.requests, args.output, args.dataset, CODE / "evaluation")
    print(f"Generated {args.output}")
    print(f"Evaluation verdicts: {counts}")
    print("Model calls: 0 (deterministic local-only run)")


if __name__ == "__main__":
    main()