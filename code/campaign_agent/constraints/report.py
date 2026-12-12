"""Dev report: archetype coverage over scored and sample requests.

Run:  cd code && uv run python -m campaign_agent.constraints.report [--verbose]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from campaign_agent.paths import DEFAULT_REQUESTS_PATH, SAMPLE_REQUESTS_PATH

from .extract import extract_constraints

GENERIC = {"general_allocation"}


def load_requests(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verbose", action="store_true", help="print every unparsed fragment and full questions")
    args = ap.parse_args(argv)

    sets = {"scored": load_requests(DEFAULT_REQUESTS_PATH), "sample": load_requests(SAMPLE_REQUESTS_PATH)}
    counts: dict[str, Counter] = {k: Counter() for k in sets}
    gaps: list[tuple[str, str, str, list[str], list[str]]] = []
    for name, rows in sets.items():
        for row in rows:
            c = extract_constraints(row["question"], row)
            counts[name].update(c.archetypes)
            if c.unparsed or set(c.archetypes) <= GENERIC:
                gaps.append((name, row["case_id"], row["question"], c.archetypes, c.unparsed))

    all_ids = sorted(set(counts["scored"]) | set(counts["sample"]), key=lambda a: -counts["scored"][a])
    print(f"{'archetype':38s} {'scored':>7s} {'sample':>7s}   (scored={len(sets['scored'])}, sample={len(sets['sample'])})")
    for a in all_ids:
        print(f"{a:38s} {counts['scored'][a]:7d} {counts['sample'][a]:7d}")

    only_generic = [g for g in gaps if set(g[3]) <= GENERIC]
    with_unparsed = [g for g in gaps if g[4]]
    print(f"\nquestions with only a generic archetype: {len(only_generic)}")
    for name, cid, q, _, _ in only_generic:
        print(f"  [{name}] {cid}: {q if args.verbose else q[:160]}")
    print(f"\nquestions with unparsed fragments: {len(with_unparsed)}")
    frag_counts: Counter = Counter()
    for name, cid, q, _, un in with_unparsed:
        frag_counts.update(un)
        if args.verbose:
            print(f"  [{name}] {cid}")
            for u in un:
                print(f"      - {u}")
    if not args.verbose:
        for frag, n in frag_counts.most_common(40):
            print(f"  {n:3d}x {frag[:200]}")


if __name__ == "__main__":
    main()
