"""Command line interface for the allocation agent."""

import argparse
import sys
from pathlib import Path

from campaign_agent.paths import DEFAULT_OUTPUT_PATH, DEFAULT_REQUESTS_PATH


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
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("campaign_agent: not implemented yet", file=sys.stderr)
    return 0
