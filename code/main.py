from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from campaign_pipeline import EvidenceRetriever, load_dataset, write_output_csv
from campaign_pipeline.models import json_safe


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate campaign plans from evidence available at each request's as_of."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset",
        help="Directory containing the challenge CSV, briefs, and SQLite files.",
    )
    parser.add_argument(
        "--case-id",
        help="Print one case's retrieved evidence as JSON instead of a run summary.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "output.csv",
        help="Path for the generated campaign-plan CSV.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    dataset = load_dataset(args.dataset_dir)

    if args.case_id:
        evidence = EvidenceRetriever(dataset).retrieve(args.case_id)
        print(
            json.dumps(
                json_safe(evidence.to_dict()),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    row_count = write_output_csv(dataset, args.output)
    print(f"Generated {row_count} campaign plans at {args.output.resolve()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())