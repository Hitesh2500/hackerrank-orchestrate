from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

from campaign_pipeline import (  # noqa: E402
    OUTPUT_FIELDS,
    EvidenceRetriever,
    build_case_output,
    load_dataset,
    write_output_csv,
)
from campaign_pipeline.runner import _schedule_from_inventory  # noqa: E402


class PipelineRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        cls.retriever = EvidenceRetriever(cls.dataset)
        sample_dataset = load_dataset(
            REPOSITORY_ROOT / "dataset",
            request_filename="sample_marketing_requests.csv",
        )
        cls.sample_retriever = EvidenceRetriever(sample_dataset)

    def _proposed_comparison(self, case_id: str) -> dict[str, Any]:
        record = build_case_output(self.retriever.retrieve(case_id))
        proposals = [
            row
            for row in record["comparisons_json"]
            if row["status"] == "proposed"
        ]
        self.assertEqual(len(proposals), 1)
        return proposals[0]

    def test_builds_all_required_fields_and_evidence_for_sample_case(self) -> None:
        record = build_case_output(self.sample_retriever.retrieve("case_01"))

        self.assertEqual(tuple(record), OUTPUT_FIELDS)
        self.assertTrue(record["allocations_json"])
        self.assertTrue(record["decision_metrics_json"])
        self.assertTrue(record["creative_recommendations_json"])
        self.assertTrue(record["comparisons_json"])
        self.assertTrue(record["evidence_refs_json"])
        self.assertIn("seven day uninstall rate", record["rationale"])

    def test_prices_requested_test_against_post_rollout_budget(self) -> None:
        too_small = self._proposed_comparison("case_91")
        self.assertEqual(too_small["estimated_cost_usd"]["total_usd"], 48.0)
        self.assertEqual(too_small["available_for_test_usd"], 27.0)
        self.assertFalse(too_small["fits_budget"])

        feasible = self._proposed_comparison("case_121")
        self.assertEqual(feasible["estimated_cost_usd"]["total_usd"], 60.0)
        self.assertEqual(
            feasible["estimated_cost_usd"]["one_time_fees_usd"],
            6.0,
        )
        self.assertEqual(feasible["available_for_test_usd"], 62.0)
        self.assertTrue(feasible["fits_budget"])

    def test_uses_signed_inventory_for_test_cost_and_deadline(self) -> None:
        cadbury = self._proposed_comparison("case_426")
        self.assertEqual(cadbury["estimated_cost_usd"]["total_usd"], 46.0)
        self.assertEqual(cadbury["result_date"], "2026-12-14")
        self.assertFalse(cadbury["fits_deadline"])

        postman = self._proposed_comparison("case_433")
        self.assertEqual(postman["slot_name"], "accelerated")
        self.assertEqual(postman["required_per_arm"], 16)
        self.assertEqual(postman["result_date"], "2026-02-25")
        self.assertTrue(postman["fits_deadline"])
        self.assertTrue(postman["fits_budget"])
        self.assertIn("standard", postman["feasibility_note"])
        self.assertIn("2026-02-26", postman["feasibility_note"])

    def test_signed_booking_metrics_cite_terms_and_explain_negative_options(self) -> None:
        for case_id in ("case_59", "case_470"):
            with self.subTest(case_id=case_id):
                record = build_case_output(self.retriever.retrieve(case_id))
                metrics = record["decision_metrics_json"]
                references = {
                    row["source_id"]: row["detail"]
                    for row in record["evidence_refs_json"]
                }
                for metric in metrics:
                    projection = metric.get("booking_projection")
                    if projection is not None:
                        self.assertIn(projection["source_limit_id"], references)
                        self.assertIn(
                            "Signed account finance terms",
                            references[projection["source_limit_id"]],
                        )
                if case_id == "case_470":
                    self.assertEqual(record["allocations_json"], [])
                    self.assertIn("do not project positive net contribution", record["rationale"])

    def test_selects_largest_signed_slot_that_fits_budget_and_deadline(self) -> None:
        schedule = _schedule_from_inventory(
            "Allow 1 day after delivery. Start February 1. "
            "Standard costs $40 total, needs 24 assigned users per arm, "
            "has 24 approved unique users per arm, delivers 8 per arm per day. "
            "Accelerated costs $22 total, needs 16 assigned users per arm, "
            "has 16 approved unique users per arm, can deliver 16 per arm per day.",
            year=2026,
            deadline=date(2026, 2, 5),
            available_budget=Decimal("25"),
        )

        self.assertIsNotNone(schedule)
        self.assertEqual(schedule["slot_name"], "accelerated")
        self.assertTrue(schedule["fits_budget"])
        self.assertTrue(schedule["fits_deadline"])

    def test_all_explicitly_priced_scored_test_requests_get_feasibility(self) -> None:
        case_ids = (
            "case_91",
            "case_113",
            "case_121",
            "case_122",
            "case_153",
            "case_182",
            "case_233",
            "case_352",
            "case_374",
            "case_414",
            "case_446",
            "case_490",
            "case_592",
            "case_598",
            "case_426",
            "case_433",
        )
        for case_id in case_ids:
            with self.subTest(case_id=case_id):
                proposal = self._proposed_comparison(case_id)
                self.assertIsInstance(proposal["estimated_cost_usd"], dict)
                self.assertIsInstance(proposal["available_for_test_usd"], float)
                self.assertIsInstance(proposal["fits_budget"], bool)

    def test_writes_sample_csv_with_compact_json_and_exact_header(self) -> None:
        sample_dataset = load_dataset(
            REPOSITORY_ROOT / "dataset",
            request_filename="sample_marketing_requests.csv",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "output.csv"
            row_count = write_output_csv(sample_dataset, output_path)

            with output_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)

        self.assertEqual(row_count, 37)
        self.assertEqual(tuple(reader.fieldnames or ()), OUTPUT_FIELDS)
        self.assertEqual(len(rows), 37)
        for row in rows:
            for field in (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ):
                value = json.loads(row[field])
                self.assertIsInstance(value, list)
                self.assertTrue(all(isinstance(item, dict) for item in value))


if __name__ == "__main__":
    unittest.main()
