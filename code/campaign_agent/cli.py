"""Command line interface for the allocation agent."""

import argparse
import sys
from pathlib import Path

from campaign_agent.paths import DEFAULT_OUTPUT_PATH, DEFAULT_REQUESTS_PATH, DEFAULT_TRACES_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py", description="Generate marketing budget allocations."
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=DEFAULT_REQUESTS_PATH,
        help="Path to the requests CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path of the output CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--cases",
        type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
        default=None,
        help="Comma-separated case_ids to run (default: all)",
    )
    parser.add_argument(
        "--no-llm", action="store_true", help="Disable LLM usage (deterministic only)"
    )
    parser.add_argument(
        "--traces",
        type=Path,
        default=DEFAULT_TRACES_DIR,
        help="Directory for per-case agent traces, one <case_id>.jsonl each (default: %(default)s)",
    )
    parser.add_argument(
        "--no-traces", action="store_true", help="Do not write agent traces"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from campaign_agent.pipeline import run

    try:
        summary = run(
            args.requests, args.out, case_ids=args.cases, use_llm=not args.no_llm,
            traces_dir=None if args.no_traces else args.traces,
        )
    except (OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(summary.render())
    for problem in summary.problems[:20]:
        print(f"invalid: {problem}", file=sys.stderr)
    return 0 if summary.ok else 1
