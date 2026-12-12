"""Evaluator CLI.

    cd code && uv run python -m evaluation.main \\
        [--output ../output.csv] [--requests ../dataset/marketing_requests.csv] \\
        [--traces DIR] [--md evaluation/evaluation.md] [--json PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from campaign_agent.paths import DEFAULT_OUTPUT_PATH, DEFAULT_REQUESTS_PATH  # noqa: E402

DEFAULT_MD = Path(__file__).resolve().parent / "evaluation.md"


def main(argv: list[str] | None = None) -> int:
    from evaluation.report import run_evaluation, write_json, write_markdown

    ap = argparse.ArgumentParser(description="Evaluate an output.csv (one verdict per scored case)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="output.csv to evaluate")
    ap.add_argument("--requests", default=str(DEFAULT_REQUESTS_PATH), help="requests CSV defining the scored cases")
    ap.add_argument("--traces", default=None, help="directory of per-case agent traces (<case_id>.json[l])")
    ap.add_argument("--md", default=str(DEFAULT_MD), help="where to write evaluation.md")
    ap.add_argument("--json", default=None, help="optional machine-readable results")
    a = ap.parse_args(argv)
    for label, p in (("output", a.output), ("requests", a.requests)):
        if not Path(p).is_file():
            print(f"error: {label} file not found: {p}", file=sys.stderr)
            return 2
    if a.traces is not None and not Path(a.traces).is_dir():
        print(f"error: traces directory not found: {a.traces}", file=sys.stderr)
        return 2
    run = run_evaluation(a.output, a.requests, a.traces)
    write_markdown(run, a.md)
    if a.json:
        write_json(run, a.json)
    c = run.counts
    print(f"{len(run.verdicts)} cases: {c['pass']} pass, {c['partial']} partial, {c['fail']} fail -> {a.md}")
    for p in run.file_problems:
        print(f"file problem: {p}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
