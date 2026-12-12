"""Generate campaign plans.

    python3 code/main.py                      # all 500 scored requests -> output.csv at the repo root
    python3 code/main.py --sample             # the 37 sample requests -> code/runs/sample/output.csv
    python3 code/main.py --cases case_43,case_82 --run-name pilot
    python3 code/main.py --offline            # engine only, no model calls (text fields left empty)

Each case's model result is cached in code/runs/<run-name>/cases/<case_id>.json, so an interrupted
run resumes where it stopped (use --fresh to ignore the cache).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from agent import assemble, data  # noqa: E402

DEFAULT_MODEL = "claude-opus-5-5"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", help="comma-separated case_ids (default: all scored requests)")
    ap.add_argument("--sample", action="store_true", help="run the 37 sample requests")
    ap.add_argument("--run-name", help="name under code/runs/ (default: scored, sample or subset)")
    ap.add_argument("--out", help="output CSV path")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium", help="low|medium|high|xhigh|max (default medium)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=900, help="seconds per case")
    ap.add_argument("--fresh", action="store_true", help="ignore cached case results")
    ap.add_argument("--offline", action="store_true", help="no model calls; engine-only rows")
    return ap.parse_args()


def run_one(case_id: str, args, run_dir: Path, trace_dir: Path) -> dict:
    from agent.llm import run_case
    cache = run_dir / "cases" / f"{case_id}.json"
    if cache.exists() and not args.fresh:
        rec = json.loads(cache.read_text())
        if rec.get("final") is not None:
            return rec
    attempts = []
    rec = {}
    for attempt in (1, 2):
        r = run_case(case_id, args.model, args.effort, trace_dir / f"{case_id}.jsonl", args.timeout)
        ev = r["result_event"] or {}
        usage = {"total_cost_usd": ev.get("total_cost_usd"), "model_usage": ev.get("modelUsage"),
                 "num_turns": ev.get("num_turns"), "duration_ms": ev.get("duration_ms"), "usage": ev.get("usage")}
        attempts.append({"attempt": attempt, "error": r["error"], "seconds": r["seconds"], **usage})
        rec = {"case_id": case_id, "model": args.model, "effort": args.effort, "final": r["final"],
               "error": r["error"], "attempts": attempts}
        if r["final"] is not None:
            break
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=assemble.HEADER, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    args = parse_args()
    if args.sample:
        case_ids, default_name = data.sample_case_ids(), "sample"
    elif args.cases:
        case_ids, default_name = [c.strip() for c in args.cases.split(",") if c.strip()], "subset"
    else:
        case_ids, default_name = data.scored_case_ids(), "scored"
    run_name = args.run_name or (default_name + ("_offline" if args.offline else ""))
    run_dir = CODE_DIR / "runs" / run_name
    trace_dir = (CODE_DIR / "traces") if run_name == "scored" else (run_dir / "traces")
    out = Path(args.out) if args.out else (ROOT / "output.csv" if run_name == "scored" else run_dir / "output.csv")
    unknown = [c for c in case_ids if c not in data.requests_by_id()]
    if unknown:
        print(f"unknown case ids: {unknown}", file=sys.stderr)
        return 2

    t0 = time.time()
    records = {}
    if args.offline:
        records = {c: {"case_id": c, "final": None, "error": "offline"} for c in case_ids}
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(run_one, c, args, run_dir, trace_dir): c for c in case_ids}
            for i, f in enumerate(as_completed(futs), 1):
                c = futs[f]
                try:
                    records[c] = f.result()
                except Exception as e:  # keep going; the case gets an engine-only row
                    records[c] = {"case_id": c, "final": None, "error": f"{type(e).__name__}: {e}"}
                rec = records[c]
                cost = sum((a.get("total_cost_usd") or 0) for a in rec.get("attempts", []))
                print(f"[{i}/{len(case_ids)}] {c} {'ok' if rec.get('final') else 'FAILED: ' + str(rec.get('error'))}"
                      f" ${cost:.3f}", flush=True)

    rows, reports = [], []
    for c in case_ids:
        rec = records[c]
        row, rep = assemble.build_row(c, rec.get("final"))
        rep["model_error"] = rec.get("error") if not rec.get("final") else None
        rep["contract_errors"] = assemble.check_row(row, data.get_request(c))
        rows.append(row)
        reports.append(rep)
    write_csv(out, rows)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=1, default=str))

    failed = [r["case_id"] for r in reports if r["model_error"]]
    contract = [r["case_id"] for r in reports if r["contract_errors"]]
    print(f"wrote {len(rows)} rows to {out} in {time.time() - t0:.0f}s; "
          f"model failures: {len(failed)} {failed[:10]}; contract errors: {len(contract)} {contract[:10]}")
    return 0 if not contract else 1


if __name__ == "__main__":
    raise SystemExit(main())
