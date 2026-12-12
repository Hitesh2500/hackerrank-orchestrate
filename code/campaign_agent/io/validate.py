"""CLI: python -m campaign_agent.io.validate [--output PATH] [--requests PATH]"""

from __future__ import annotations

import argparse
import sys

from campaign_agent.io.output import validate_output
from campaign_agent.paths import DEFAULT_OUTPUT_PATH, DEFAULT_REQUESTS_PATH


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate output.csv")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    ap.add_argument("--requests", default=str(DEFAULT_REQUESTS_PATH))
    ap.add_argument("--cases", type=lambda v: [c.strip() for c in v.split(",") if c.strip()], default=None,
                    help="comma-separated case_ids expected (partial run); default: every request")
    ap.add_argument("--lenient", action="store_true", help="skip request cross-checks")
    a = ap.parse_args(argv)
    try:
        problems = validate_output(a.output, a.requests, strict=not a.lenient, case_ids=a.cases)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)" if problems else f"OK: {a.output}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
