from __future__ import annotations

import csv
import json
import sys
import unittest
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

from campaign_pipeline import (  # noqa: E402
    EvidenceRetriever,
    calculate_decision_metrics,
    load_dataset,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


class CampaignMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample_dataset = load_dataset(
            REPOSITORY_ROOT / "dataset",
            request_filename="sample_marketing_requests.csv",
        )
        cls.sample_retriever = EvidenceRetriever(cls.sample_dataset)
        cls.expected_rows = _read_csv(REPOSITORY_ROOT / "dataset/sample_output.csv")

    def test_metrics_match_all_sample_expected_values(self) -> None:
        for row in self.expected_rows:
            with self.subTest(case_id=row["case_id"]):
                expected: list[dict[str, Any]] = json.loads(
                    row["decision_metrics_json"]
                )
                actual = calculate_decision_metrics(
                    self.sample_retriever.retrieve(row["case_id"])
                )
                self.assertEqual(len(actual), len(expected))

                actual_by_pair = {
                    (metric["ad_variant_id"], metric["scope"]["scope_id"]): metric
                    for metric in actual
                }
                expected_by_pair = {
                    (metric["ad_variant_id"], metric["scope"]["scope_id"]): metric
                    for metric in expected
                }
                self.assertEqual(actual_by_pair.keys(), expected_by_pair.keys())

                for pair, expected_metric in expected_by_pair.items():
                    actual_metric = actual_by_pair[pair]
                    for section in ("primary", "secondary"):
                        for field, expected_value in expected_metric[section].items():
                            self.assertEqual(
                                actual_metric[section][field],
                                expected_value,
                                f"{pair} {section}.{field}",
                            )

    def test_calculates_metrics_for_every_scored_request(self) -> None:
        dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        retriever = EvidenceRetriever(dataset)
        evidence_sets = list(retriever.retrieve_all())

        self.assertEqual(len(evidence_sets), 500)
        self.assertEqual(
            len([calculate_decision_metrics(item) for item in evidence_sets]), 500
        )

    def test_explicit_per_ad_net_value_terms_are_used(self) -> None:
        dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        evidence = EvidenceRetriever(dataset).retrieve("case_36")
        metrics = calculate_decision_metrics(evidence)
        by_ad = {metric["ad_variant_id"]: metric for metric in metrics}

        self.assertEqual(by_ad["ad_09"]["primary"]["name"], "net_value")
        self.assertEqual(by_ad["ad_09"]["primary"]["status"], "confirmed")
        self.assertEqual(
            by_ad["ad_09"]["primary"]["value"],
            22 * by_ad["ad_09"]["qualifying_outcomes"] - by_ad["ad_09"]["spend_usd"],
        )
        self.assertEqual(
            by_ad["ad_11"]["primary"]["value"],
            25 * by_ad["ad_11"]["qualifying_outcomes"] - by_ad["ad_11"]["spend_usd"],
        )

    def test_signed_booking_projections_match_independent_expected_values(self) -> None:
        expected = {
            "case_59": {"ad_101": (21, 46.65), "ad_102": (28, 26.00)},
            "case_145": {"ad_92": (18, 343.00), "ad_93": (24, 259.00)},
            "case_245": {"ad_33": (20, 45.00), "ad_34": (24, 9.60)},
            "case_282": {"ad_33": (32, 21.20), "ad_34": (25, 68.75)},
            "case_291": {"ad_127": (46, 49.30), "ad_128": (36, 88.40)},
            "case_343": {"ad_81": (41, 57.30), "ad_82": (29, 89.40)},
            "case_346": {"ad_92": (28, 289.40), "ad_93": (21, 396.85)},
            "case_470": {"ad_101": (19, -35.25), "ad_102": (14, -44.00)},
            "case_518": {"ad_127": (31, 70.95), "ad_128": (39, 50.60)},
            "case_626": {"ad_81": (26, 109.10), "ad_82": (34, 27.00)},
        }
        dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        retriever = EvidenceRetriever(dataset)

        for case_id, expected_by_ad in expected.items():
            evidence = retriever.retrieve(case_id)
            metrics = calculate_decision_metrics(evidence)
            by_ad = {metric["ad_variant_id"]: metric for metric in metrics}
            with self.subTest(case_id=case_id):
                self.assertEqual(set(by_ad), set(expected_by_ad))
                for ad_id, (projected_outcomes, net_value) in expected_by_ad.items():
                    metric = by_ad[ad_id]
                    self.assertEqual(metric["primary"]["status"], "projected")
                    self.assertEqual(metric["primary"]["value"], net_value)
                    self.assertEqual(
                        metric["booking_projection"]["projected_qualifying_outcomes"],
                        projected_outcomes,
                    )
                    self.assertIsNotNone(
                        metric["booking_projection"]["source_limit_id"]
                    )

    def test_booking_projection_requires_current_signed_terms_and_incentive(self) -> None:
        evidence = EvidenceRetriever(
            load_dataset(REPOSITORY_ROOT / "dataset")
        ).retrieve("case_59")
        inactive = replace(
            evidence,
            ad_limits=tuple(
                {
                    **row,
                    "is_current": False,
                }
                if row["ad_id"] == "ad_101"
                else row
                for row in evidence.ad_limits
            ),
        )
        no_incentive = replace(
            evidence,
            request=replace(evidence.request, incentive_cost_usd=None),
        )
        ad_101_delivery_ids = {
            row["delivery_id"]
            for row in evidence.deliveries
            if row["ad_id"] == "ad_101"
        }
        pending_outcome = replace(
            evidence,
            outcome_reports=tuple(
                {
                    **row,
                    "count": None,
                }
                if row["delivery_id"] in ad_101_delivery_ids
                else row
                for row in evidence.outcome_reports
            ),
        )
        future_terms = replace(
            evidence,
            ad_limits=tuple(
                {
                    **row,
                    "effective_on": (
                        evidence.request.as_of + timedelta(days=1)
                    ).isoformat(),
                }
                if row["ad_id"] == "ad_101"
                else row
                for row in evidence.ad_limits
            ),
        )

        for case_evidence in (
            inactive,
            no_incentive,
            future_terms,
            pending_outcome,
        ):
            metric = next(
                row
                for row in calculate_decision_metrics(case_evidence)
                if row["ad_variant_id"] == "ad_101"
            )
            expected_status = (
                "pending"
                if case_evidence is pending_outcome
                else "unavailable"
            )
            self.assertEqual(metric["primary"]["status"], expected_status)
            self.assertNotIn("booking_projection", metric)

        mismatched_price = replace(
            evidence,
            ad_limits=tuple(
                {
                    **row,
                    "max_spend_usd": Decimal(str(row["max_spend_usd"])) + 1,
                }
                if row["ad_id"] == "ad_101" and row["is_current"]
                else row
                for row in evidence.ad_limits
            ),
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            calculate_decision_metrics(mismatched_price)

    def test_signed_outcome_is_not_overridden_by_dashboard_export(self) -> None:
        dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        evidence = EvidenceRetriever(dataset).retrieve("case_323")
        delivery = next(
            row for row in evidence.deliveries if row["delivery_id"] == "delivery_1061"
        )
        metric = next(
            row
            for row in calculate_decision_metrics(evidence)
            if row["ad_variant_id"] == delivery["ad_id"]
            and row["scope"]["scope_id"] == delivery["scope_id"]
        )

        self.assertEqual(metric["qualifying_outcomes"], 13)
        self.assertEqual(metric["primary"]["status"], "confirmed")

    def test_confirmed_zero_and_pending_secondary_values_stay_distinct(self) -> None:
        evidence = self.sample_retriever.retrieve("case_24")
        metrics = calculate_decision_metrics(evidence)
        secondary = [metric["secondary"] for metric in metrics]

        self.assertTrue(
            any(
                metric["status"] == "confirmed" and metric["value"] == 0
                for metric in secondary
            )
        )
        self.assertTrue(
            any(
                metric["status"] == "pending"
                and metric["value"] is None
                and metric["meets_limit"] is None
                for metric in secondary
            )
        )


if __name__ == "__main__":
    unittest.main()
