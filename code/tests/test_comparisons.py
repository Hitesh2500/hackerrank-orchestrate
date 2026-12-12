from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

from campaign_pipeline import (  # noqa: E402
    CampaignBrief,
    CaseEvidence,
    EvidenceRetriever,
    MarketingRequest,
    analyze_comparisons,
    build_case_output,
    load_dataset,
)


def _comparison_evidence() -> CaseEvidence:
    request = MarketingRequest(
        case_id="case_synthetic",
        campaign_id="campaign_synthetic",
        question="Review the completed randomized A/B comparison.",
        as_of=date(2026, 12, 12),
        decision_deadline=date(2026, 12, 14),
        budget_usd=Decimal("100"),
        objective="cost_per_outcome",
        success_event="qualified_order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10"),
    )
    case_scopes = (
        {
            "scope_id": "scope_synthetic",
            "case_id": request.case_id,
            "country": "US",
            "region": "Boston",
            "audience": "eligible new customers",
            "platform": "Facebook",
            "channel": "facebook_feed",
            "device": "mobile",
            "os": "iOS",
            "language": "en-US",
            "age_band": "18+",
            "eligible": 1,
            "max_spend_usd": 100.0,
        },
    )
    ads = (
        {
            "ad_id": "ad_control",
            "campaign_id": request.campaign_id,
            "ad_source": "campaign",
            "ad_copy": "Order in the app today.",
            "cta": "Order now",
            "media_path": "media/control.png",
        },
        {
            "ad_id": "ad_treatment",
            "campaign_id": request.campaign_id,
            "ad_source": "campaign",
            "ad_copy": "Order in the app today.",
            "cta": "Order now",
            "media_path": "media/treatment.png",
        },
    )
    deliveries = (
        {
            "delivery_id": "delivery_control",
            "ad_id": "ad_control",
            "scope_id": "scope_synthetic",
            "delivery_date": "2026-12-01",
            "spend_usd": 50.0,
            "evidence_roles": ["comparison"],
        },
        {
            "delivery_id": "delivery_treatment",
            "ad_id": "ad_treatment",
            "scope_id": "scope_synthetic",
            "delivery_date": "2026-12-01",
            "spend_usd": 50.0,
            "evidence_roles": ["comparison"],
        },
    )
    assignment = (
        {
            "comparison_id": "ab-test_synthetic",
            "arm_id": "arm_control",
            "delivery_id": "delivery_control",
            "assignment_method": (
                "Eligible customers were randomly assigned to mutually exclusive arms."
            ),
            "changed_element": "Control used the original image; treatment changed the background image.",
            "held_fixed": (
                "Same eligible audience, market, placement, delivery dates and "
                "total arm spend; copy, CTA and offer shared."
            ),
            "reported_on": "2026-12-02",
        },
        {
            "comparison_id": "ab-test_synthetic",
            "arm_id": "arm_treatment",
            "delivery_id": "delivery_treatment",
            "assignment_method": (
                "Eligible customers were randomly assigned to mutually exclusive arms."
            ),
            "changed_element": "Treatment changed the background image; control used the original image.",
            "held_fixed": (
                "Same eligible audience, market, placement, delivery dates and "
                "total arm spend; copy, CTA and offer shared."
            ),
            "reported_on": "2026-12-02",
        },
    )
    outcome_reports = (
        {
            "report_id": "outcome_control",
            "delivery_id": "delivery_control",
            "event": request.success_event,
            "stage": "outcome",
            "count": 10,
            "reported_on": "2026-12-05",
            "settles_on": None,
            "measurement_definition": "Final qualified orders.",
        },
        {
            "report_id": "outcome_treatment",
            "delivery_id": "delivery_treatment",
            "event": request.success_event,
            "stage": "outcome",
            "count": 20,
            "reported_on": "2026-12-05",
            "settles_on": None,
            "measurement_definition": "Final qualified orders.",
        },
    )
    secondary_reports = (
        {
            "report_id": "secondary_control",
            "delivery_id": "delivery_control",
            "metric": request.secondary_metric,
            "numerator": 1,
            "denominator": 20,
            "window_days": 7,
            "reported_on": "2026-12-06",
            "settles_on": None,
        },
        {
            "report_id": "secondary_treatment",
            "delivery_id": "delivery_treatment",
            "metric": request.secondary_metric,
            "numerator": 0,
            "denominator": 20,
            "window_days": 7,
            "reported_on": "2026-12-06",
            "settles_on": None,
        },
    )
    return CaseEvidence(
        request=request,
        brief=CampaignBrief(
            campaign_id=request.campaign_id,
            source_file="synthetic.md",
            text="Synthetic campaign brief.",
        ),
        case_scopes=case_scopes,
        related_scopes=(),
        ads=ads,
        deliveries=deliveries,
        outcome_reports=outcome_reports,
        secondary_reports=secondary_reports,
        ad_limits=(),
        ab_tests=assignment,
        video_segments=(),
    )


class ComparisonAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dataset = load_dataset(
            REPOSITORY_ROOT / "dataset",
            request_filename="sample_marketing_requests.csv",
        )
        cls.retriever = EvidenceRetriever(dataset)
        cls.scored_retriever = EvidenceRetriever(
            load_dataset(REPOSITORY_ROOT / "dataset")
        )

    def test_analyzes_randomized_comparable_arms_with_citations(self) -> None:
        plan = analyze_comparisons(_comparison_evidence())
        comparisons = plan.comparisons_json

        self.assertEqual(len(comparisons), 1)
        comparison = comparisons[0]
        self.assertEqual(comparison["status"], "analyzed")
        self.assertEqual(comparison["comparison_id"], "ab-test_synthetic")
        self.assertEqual(comparison["varied"], ["media asset"])
        self.assertIn("No statistical significance", comparison["finding"])
        self.assertEqual(
            [arm["primary"]["value"] for arm in comparison["arm_results"]],
            [5.0, 2.5],
        )
        self.assertEqual(
            [arm["secondary"]["meets_limit"] for arm in comparison["arm_results"]],
            [True, True],
        )
        source_ids = {row["source_id"] for row in plan.evidence_refs_json}
        self.assertTrue(
            {
                "ab-test_synthetic",
                "delivery_control",
                "delivery_treatment",
                "ad_control",
                "ad_treatment",
                "scope_synthetic",
                "outcome_control",
                "outcome_treatment",
                "secondary_control",
                "secondary_treatment",
            }.issubset(source_ids)
        )

    def test_rejects_nonrandom_assignment_and_unverified_changed_element(self) -> None:
        evidence = _comparison_evidence()
        invalid_rows = tuple(
            {
                **row,
                "assignment_method": "Customers were assigned by convenience, not randomly.",
            }
            for row in evidence.ab_tests
        )

        plan = analyze_comparisons(replace(evidence, ab_tests=invalid_rows))

        self.assertEqual(plan.comparisons_json, [])
        self.assertIn("cohort contamination", plan.rejected[0].reason)

        mismatched_rows = tuple(
            {**row, "changed_element": "Only the CTA changed."}
            for row in evidence.ab_tests
        )
        mismatched = analyze_comparisons(
            replace(evidence, ab_tests=mismatched_rows)
        )
        self.assertEqual(mismatched.comparisons_json, [])
        self.assertIn("does not describe", mismatched.rejected[0].reason)

        contradictory_rows = tuple(
            {
                **row,
                "held_fixed": (
                    "Same audience, placement, spend and image asset; "
                    "copy and CTA shared."
                ),
            }
            for row in evidence.ab_tests
        )
        contradictory = analyze_comparisons(
            replace(evidence, ab_tests=contradictory_rows)
        )
        self.assertEqual(contradictory.comparisons_json, [])
        self.assertIn("changed media_path", contradictory.rejected[0].reason)

    def test_rejects_delivery_assigned_to_both_arms(self) -> None:
        evidence = _comparison_evidence()
        overlapping_rows = (
            evidence.ab_tests[0],
            {**evidence.ab_tests[1], "delivery_id": "delivery_control"},
        )

        plan = analyze_comparisons(
            replace(evidence, ab_tests=overlapping_rows)
        )

        self.assertEqual(plan.comparisons_json, [])
        self.assertIn("both", plan.rejected[0].reason)

    def test_rejects_delivery_reused_across_comparisons(self) -> None:
        evidence = _comparison_evidence()
        overlapping_rows = evidence.ab_tests + tuple(
            {**row, "comparison_id": "ab-test_overlap"}
            for row in evidence.ab_tests
        )

        plan = analyze_comparisons(
            replace(evidence, ab_tests=overlapping_rows)
        )

        self.assertEqual(plan.comparisons_json, [])
        self.assertEqual(len(plan.rejected), 2)
        self.assertTrue(
            all("reused by another comparison" in row.reason for row in plan.rejected)
        )

    def test_rejects_incomplete_or_pending_arm_reports(self) -> None:
        evidence = _comparison_evidence()
        incomplete_outcomes = tuple(
            {**row, "count": None}
            if row["delivery_id"] == "delivery_treatment"
            else row
            for row in evidence.outcome_reports
        )

        plan = analyze_comparisons(
            replace(evidence, outcome_reports=incomplete_outcomes)
        )

        self.assertEqual(plan.comparisons_json, [])
        self.assertIn("pending qualifying-outcome", plan.rejected[0].reason)

    def test_rejects_zero_outcome_cost_comparison_as_inconclusive(self) -> None:
        evidence = _comparison_evidence()
        zero_outcome_reports = tuple(
            {**row, "count": 0}
            if row["delivery_id"] == "delivery_treatment"
            else row
            for row in evidence.outcome_reports
        )

        plan = analyze_comparisons(
            replace(evidence, outcome_reports=zero_outcome_reports)
        )

        self.assertEqual(plan.comparisons_json, [])
        self.assertIn("primary metric is unavailable", plan.rejected[0].reason)

    def test_calculates_count_and_net_value_objectives(self) -> None:
        evidence = _comparison_evidence()
        count_request = replace(evidence.request, objective="max_confirmed_outcomes")
        count_plan = analyze_comparisons(
            replace(evidence, request=count_request)
        )
        self.assertEqual(
            [arm["primary"]["value"] for arm in count_plan.comparisons_json[0]["arm_results"]],
            [10, 20],
        )

        value_request = replace(
            evidence.request,
            objective="net_value",
            outcome_value_usd=Decimal("10"),
        )
        value_plan = analyze_comparisons(
            replace(evidence, request=value_request)
        )
        self.assertEqual(
            [arm["primary"]["value"] for arm in value_plan.comparisons_json[0]["arm_results"]],
            [50.0, 150.0],
        )

    def test_sample_comparisons_and_supported_future_opening_test(self) -> None:
        boston = analyze_comparisons(self.retriever.retrieve("case_01"))
        analyzed_boston = [
            row for row in boston.comparisons_json if row["status"] == "analyzed"
        ]
        self.assertEqual(
            [row["comparison_id"] for row in analyzed_boston],
            ["ab-test_01"],
        )
        self.assertEqual(
            [arm["primary"]["value"] for arm in analyzed_boston[0]["arm_results"]],
            [6.0, 9.0],
        )
        self.assertTrue(
            any(
                row["status"] == "proposed"
                for row in boston.comparisons_json
            )
        )

        los_angeles = analyze_comparisons(self.retriever.retrieve("case_32"))
        analyzed_los_angeles = [
            row
            for row in los_angeles.comparisons_json
            if row["status"] == "analyzed"
        ]
        self.assertEqual(
            [row["comparison_id"] for row in analyzed_los_angeles],
            ["ab-test_32"],
        )
        self.assertIn(
            "Multiple creative elements varied",
            analyzed_los_angeles[0]["finding"],
        )
        isolation_proposals = [
            row
            for row in los_angeles.comparisons_json
            if row["status"] == "proposed"
        ]
        self.assertEqual(len(isolation_proposals), 1)
        self.assertEqual(isolation_proposals[0]["varied"], ["cup composition"])
        self.assertTrue(
            any(
                "featured flavor remains at the control setting" in item
                for item in isolation_proposals[0]["held_fixed"]
            )
        )
        self.assertIn(
            "lower confirmed cost",
            isolation_proposals[0]["decision_rule"],
        )
        self.assertIn(
            "ab-test_32",
            {row["source_id"] for row in los_angeles.evidence_refs_json},
        )

        seattle = analyze_comparisons(self.retriever.retrieve("case_34"))
        proposals = [
            row for row in seattle.comparisons_json if row["status"] == "proposed"
        ]
        self.assertEqual(len(proposals), 1)
        self.assertIn("randomly assign", proposals[0]["decision_rule"].casefold())

    def test_reports_published_after_as_of_cannot_complete_an_arm(self) -> None:
        evidence = _comparison_evidence()
        future_rows = tuple(
            {**row, "reported_on": "2026-12-13"}
            if row["arm_id"] == "arm_treatment"
            else row
            for row in evidence.ab_tests
        )

        plan = analyze_comparisons(replace(evidence, ab_tests=future_rows))

        self.assertEqual(plan.comparisons_json, [])
        self.assertIn("two arms", plan.rejected[0].reason)

    def test_proposes_controlled_tests_for_missed_creative_request_groups(self) -> None:
        expected = {
            "case_30": ("starter-test instruction", "ad_137"),
            "case_33": ("delivery eligibility message", "ad_85"),
            "case_636": ("verification instruction wording", "ad_139"),
            "case_637": ("verification instruction wording", "ad_139"),
        }
        for case_id, (element, ad_id) in expected.items():
            with self.subTest(case_id=case_id):
                evidence = self.retriever.retrieve(case_id)
                plan = analyze_comparisons(evidence)
                proposed = [
                    row
                    for row in plan.comparisons_json
                    if row["status"] == "proposed"
                ]

                self.assertEqual(len(proposed), 1)
                self.assertEqual(proposed[0]["varied"], [element])
                self.assertIn("equal spend per arm", proposed[0]["held_fixed"])
                self.assertIn(
                    evidence.request.secondary_metric.replace("_", " "),
                    proposed[0]["decision_rule"],
                )
                self.assertIn(
                    "does not assume a performance improvement",
                    " ".join(row["detail"] for row in plan.evidence_refs_json),
                )
                self.assertIn(
                    ad_id,
                    {row["source_id"] for row in plan.evidence_refs_json},
                )

    def test_proposes_larger_crop_only_for_supported_los_angeles_scope(self) -> None:
        evidence = self.scored_retriever.retrieve("case_122")
        plan = analyze_comparisons(evidence)
        proposed = [
            row for row in plan.comparisons_json if row["status"] == "proposed"
        ]

        self.assertEqual(len(proposed), 1)
        self.assertEqual(proposed[0]["varied"], ["product crop size"])
        self.assertIn("Los Angeles", " ".join(proposed[0]["held_fixed"]))
        self.assertIn("Da Hong Pao oolong", " ".join(proposed[0]["held_fixed"]))
        source_ids = {row["source_id"] for row in plan.evidence_refs_json}
        self.assertTrue({"ad_102", "chagee.md"}.issubset(source_ids))
        self.assertTrue(any(source_id.startswith("outcome-report_") for source_id in source_ids))

    def test_prices_verification_tests_against_post_rollout_balance(self) -> None:
        for case_id, balance, fits in (
            ("case_636", 60.0, True),
            ("case_637", 30.0, False),
        ):
            with self.subTest(case_id=case_id):
                output = build_case_output(
                    self.retriever.retrieve(case_id)
                )
                proposed = next(
                    row
                    for row in output["comparisons_json"]
                    if row["status"] == "proposed"
                )

                self.assertEqual(
                    proposed["estimated_cost_usd"]["total_usd"],
                    50.0,
                )
                self.assertEqual(proposed["available_for_test_usd"], balance)
                self.assertEqual(proposed["fits_budget"], fits)


if __name__ == "__main__":
    unittest.main()
