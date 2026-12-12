from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

from campaign_pipeline import EvidenceRetriever, load_dataset  # noqa: E402


class EvidencePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        cls.retriever = EvidenceRetriever(cls.dataset)
        cls.evidence_sets = list(cls.retriever.retrieve_all())

    def test_loads_all_scored_requests_briefs_and_databases(self) -> None:
        self.assertEqual(len(self.dataset.requests), 500)
        self.assertEqual(len(self.dataset.briefs), 30)
        self.assertEqual(len(self.evidence_sets), 500)
        self.assertEqual(
            set(self.dataset.tables),
            {
                "ads",
                "case_scopes",
                "delivery_report",
                "outcome_reports",
                "secondary_reports",
                "ad_limits",
                "ab_tests",
                "video_segment_metrics",
            },
        )
        self.assertTrue(
            all(item.request.campaign_id in self.dataset.briefs for item in self.evidence_sets)
        )

    def test_all_retrieved_records_respect_as_of(self) -> None:
        for evidence in self.evidence_sets:
            cutoff = evidence.request.as_of
            for delivery in evidence.deliveries:
                self.assertLessEqual(
                    date.fromisoformat(delivery["delivery_date"]), cutoff
                )
            for report in evidence.outcome_reports:
                self.assertLessEqual(date.fromisoformat(report["reported_on"]), cutoff)
            for report in evidence.secondary_reports:
                self.assertLessEqual(date.fromisoformat(report["reported_on"]), cutoff)
            for test_record in evidence.ab_tests:
                self.assertLessEqual(
                    date.fromisoformat(test_record["reported_on"]), cutoff
                )
            for segment in evidence.video_segments:
                self.assertLessEqual(date.fromisoformat(segment["reported_on"]), cutoff)
            for limit in evidence.ad_limits:
                self.assertLessEqual(date.fromisoformat(limit["reported_on"]), cutoff)
                self.assertLessEqual(date.fromisoformat(limit["effective_on"]), cutoff)

    def test_pending_and_confirmed_zero_values_are_preserved(self) -> None:
        outcome_reports = [
            row for evidence in self.evidence_sets for row in evidence.outcome_reports
        ]
        secondary_reports = [
            row for evidence in self.evidence_sets for row in evidence.secondary_reports
        ]

        self.assertTrue(any(row["status"] == "pending" for row in outcome_reports))
        self.assertTrue(
            any(
                row["status"] == "confirmed" and row["count"] == 0
                for row in outcome_reports
            )
        )
        self.assertTrue(any(row["status"] == "pending" for row in secondary_reports))
        self.assertTrue(
            any(
                row["status"] == "confirmed"
                and row["numerator"] == 0
                and row["denominator"] > 0
                for row in secondary_reports
            )
        )

    def test_sample_pending_secondary_report_is_not_forward_filled(self) -> None:
        sample_dataset = load_dataset(
            REPOSITORY_ROOT / "dataset",
            request_filename="sample_marketing_requests.csv",
        )
        evidence = EvidenceRetriever(sample_dataset).retrieve("case_01")
        pending = [
            row
            for row in evidence.secondary_reports
            if row["metric"] == "seven_day_uninstall_rate"
            and row["status"] == "pending"
        ]

        self.assertTrue(pending)
        self.assertTrue(
            all(
                row["numerator"] is None
                and date.fromisoformat(row["reported_on"]) <= evidence.request.as_of
                for row in pending
            )
        )

    def test_peer_deliveries_are_retrieved_as_reference_evidence(self) -> None:
        self.assertTrue(
            any(
                "peer" in delivery["evidence_roles"]
                for evidence in self.evidence_sets
                for delivery in evidence.deliveries
            )
        )

    def test_limit_history_marks_only_latest_visible_effective_record(self) -> None:
        groups: dict[tuple[str, str], list[dict[str, object]]] = {}
        for evidence in self.evidence_sets:
            for limit in evidence.ad_limits:
                key = (str(limit["scope_id"]), str(limit["ad_id"]))
                groups.setdefault(key, []).append(limit)

        for records in groups.values():
            active_records = [row for row in records if row["is_current"]]
            latest = max(
                (str(row["effective_on"]), str(row["reported_on"]))
                for row in records
            )
            expected = [
                row
                for row in records
                if (str(row["effective_on"]), str(row["reported_on"])) == latest
            ]
            self.assertEqual(active_records, expected)


if __name__ == "__main__":
    unittest.main()
