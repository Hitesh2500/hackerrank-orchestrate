"""Recheck a full run's CSV and gzip traces. With --sample compare all 37 worked cases."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_evidence import DATASET, get_case_evidence
from evaluation.assess import assess
from evaluation.check_plan import COLUMNS
from evaluation.reference import compare_sample, decode


def evaluate_files(csv_path, trace_dir, dataset=DATASET, sample=False):
    request_path = dataset / ("sample_marketing_requests.csv" if sample else "marketing_requests.csv")
    with request_path.open(encoding="utf-8-sig", newline="") as handle:
        cases = [r["case_id"] for r in csv.DictReader(handle)]
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("CSV header or field order differs from the challenge contract")
        plans = {}
        for row in reader:
            case = row["case_id"]
            if case in plans:
                raise ValueError(f"duplicate CSV row: {case}")
            plans[case] = decode(row)
    if set(cases) != set(plans):
        raise ValueError(
            f"missing cases: {sorted(set(cases) - set(plans))}; unexpected cases: {sorted(set(plans) - set(cases))}"
        )
    references = {}
    if sample:
        with (dataset / "sample_output.csv").open(encoding="utf-8-sig", newline="") as handle:
            references = {r["case_id"]: r for r in csv.DictReader(handle)}
    results = []
    for case in cases:
        trace_path = trace_dir / (case + ".json.gz")
        alternate = trace_dir / (case + ".json")
        try:
            if trace_path.is_file():
                with gzip.open(trace_path, "rt", encoding="utf-8") as f:
                    trace = json.load(f)
            else:
                trace = json.loads(alternate.read_text(encoding="utf-8"))
            evidence = get_case_evidence(case, sample=sample, dataset=dataset)
            result = assess(evidence, plans[case], trace, dataset=dataset)
        except (OSError, ValueError) as exc:
            result = {
                "verdict": "FAIL",
                "issues": [str(exc)],
                "failures": [str(exc)],
                "reviews": [],
                "checks": [],
            }
        result["case_id"] = case
        if sample:
            result["reference"] = compare_sample(plans[case], references[case])
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--report", type=Path, help="Optional per-case JSON diagnostics")
    args = parser.parse_args()
    results = evaluate_files(args.csv_path, args.trace_dir, args.dataset, args.sample)
    summary = dict(Counter(r["verdict"] for r in results))
    print(f"{len(results)} cases: {summary}")
    if args.sample:
        print(
            "Exact allocations and balances:",
            sum(r["reference"]["allocation_and_balance_exact"] for r in results),
        )
        print(
            "All reference metric rows matched:",
            sum(r["reference"]["reference_metrics_matched"] for r in results),
        )
    if args.report:
        args.report.write_text(
            json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if summary.get("FAIL", 0):
        sys.exit(1)
