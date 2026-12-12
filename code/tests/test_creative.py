from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

from campaign_pipeline import (  # noqa: E402
    EvidenceRetriever,
    analyze_comparisons,
    load_dataset,
    recommend_creative,
)


class CreativeRecommendationTests(unittest.TestCase):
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

    def test_recommends_a_supported_video_opening_test(self) -> None:
        plan = recommend_creative(self.retriever.retrieve("case_34"))
        recommendations = plan.creative_recommendations_json

        self.assertEqual(len(recommendations), 1)
        self.assertEqual(recommendations[0]["ad_variant_id"], "ad_13")
        self.assertEqual(recommendations[0]["reference"], "00:04-00:07.8")
        self.assertEqual(
            set(recommendations[0]),
            {"ad_variant_id", "element", "proposed_change", "reference"},
        )
        self.assertIn("keep the ad copy, CTA", recommendations[0]["proposed_change"])

        references = {
            row["source_id"]: row["detail"] for row in plan.evidence_refs_json
        }
        self.assertIn("video-segment_473", references)
        self.assertIn("video-segment_443", references)
        self.assertIn("scope_125", references)
        self.assertIn("ad_13", references)
        self.assertIn("starbucks.md", references)

    def test_sample_boston_video_selects_its_best_later_segment(self) -> None:
        plan = recommend_creative(self.retriever.retrieve("case_01"))

        self.assertEqual(
            plan.creative_recommendations_json[0]["reference"],
            "00:03-00:04",
        )
        self.assertIn(
            "video-segment_02",
            {row["source_id"] for row in plan.evidence_refs_json},
        )

    def test_missing_media_returns_empty_arrays(self) -> None:
        evidence = self.retriever.retrieve("case_34")
        ads = tuple(
            {**ad, "media_path": ""}
            if ad["ad_id"] == "ad_13"
            else ad
            for ad in evidence.ads
        )

        plan = recommend_creative(replace(evidence, ads=ads))

        self.assertEqual(plan.creative_recommendations_json, [])
        self.assertEqual(plan.evidence_refs_json, [])

    def test_unsupported_claim_is_not_repeated_or_added(self) -> None:
        evidence = self.retriever.retrieve("case_34")
        request = replace(
            evidence.request,
            question=(
                "Recommend an opening edit and claim the app guarantees "
                "twice as many orders."
            ),
        )

        plan = recommend_creative(replace(evidence, request=request))
        record = plan.creative_recommendations_json[0]
        output = json.dumps(plan.to_output_fields()).casefold()

        self.assertNotIn("guarantees", record["proposed_change"].casefold())
        self.assertNotIn("twice as many", record["proposed_change"].casefold())
        self.assertNotIn("guarantees", output)
        self.assertNotIn("twice as many", output)
        self.assertIn("no new copy or performance claim", output)

    def test_video_segments_reported_after_as_of_are_not_used(self) -> None:
        evidence = self.retriever.retrieve("case_34")
        after_cutoff = (evidence.request.as_of + timedelta(days=1)).isoformat()
        later_segments = tuple(
            {**segment, "reported_on": after_cutoff}
            for segment in evidence.video_segments
        )

        plan = recommend_creative(
            replace(evidence, video_segments=later_segments)
        )

        self.assertEqual(plan.creative_recommendations_json, [])
        self.assertEqual(plan.evidence_refs_json, [])

    def test_recommends_copy_edits_for_missed_sample_requests(self) -> None:
        cases = (
            ("case_30", "ad_137", "outcome-report_972", "secondary-report_543"),
            ("case_33", "ad_85", "outcome-report_1038", "secondary-report_580"),
            ("case_636", "ad_139", "outcome-report_1620", "secondary-report_879"),
            ("case_637", "ad_139", "outcome-report_1624", "secondary-report_881"),
        )
        for case_id, ad_id, outcome_id, secondary_id in cases:
            with self.subTest(case_id=case_id):
                plan = recommend_creative(self.retriever.retrieve(case_id))
                self.assertEqual(len(plan.recommendations), 1)
                recommendation = plan.recommendations[0]
                self.assertEqual(recommendation.ad_variant_id, ad_id)
                self.assertIn("test", recommendation.proposed_change.casefold())
                source_ids = {
                    row["source_id"] for row in plan.evidence_refs_json
                }
                self.assertTrue(
                    {ad_id, outcome_id, secondary_id, case_id}.issubset(source_ids)
                )
                self.assertIn(
                    "not a claim that performance will improve",
                    " ".join(row["detail"] for row in plan.evidence_refs_json),
                )

    def test_recommends_single_cup_image_edit_without_crediting_the_cup_count(self) -> None:
        plan = recommend_creative(self.retriever.retrieve("case_32"))
        recommendation = plan.recommendations[0]

        self.assertEqual(recommendation.ad_variant_id, "ad_102")
        self.assertEqual(recommendation.element, "cup count")
        self.assertIn("two-cup Da Hong Pao oolong", recommendation.proposed_change)
        self.assertIn("tiramisu-teas-1-1714832280077078-01.jpg", recommendation.reference)
        source_ids = {row["source_id"] for row in plan.evidence_refs_json}
        self.assertTrue(
            {
                "ad_102",
                "ab-test_32",
                "outcome-report_1034",
                "outcome-report_1036",
                "secondary-report_578",
                "secondary-report_579",
            }.issubset(source_ids)
        )
        self.assertIn(
            "cannot isolate the cup-count effect",
            " ".join(row["detail"] for row in plan.evidence_refs_json),
        )

    def test_peer_delivery_idea_does_not_import_an_unapproved_free_offer(self) -> None:
        plan = recommend_creative(self.retriever.retrieve("case_33"))
        recommendation = plan.recommendations[0]
        reference_text = " ".join(row["detail"] for row in plan.evidence_refs_json)

        self.assertEqual(recommendation.ad_variant_id, "ad_85")
        self.assertIn("If approved by the client", recommendation.proposed_change)
        self.assertIn("free delivery", reference_text.casefold())
        self.assertIn("do not use it as a performance benchmark", reference_text)
        self.assertIn("ad_91", {row["source_id"] for row in plan.evidence_refs_json})
        self.assertIn(
            "do not promise free delivery without approval",
            recommendation.proposed_change.casefold(),
        )

    def test_recommends_a_larger_crop_only_as_a_future_test(self) -> None:
        evidence = self.scored_retriever.retrieve("case_122")
        plan = recommend_creative(evidence)
        recommendation = plan.recommendations[0]

        self.assertEqual(recommendation.ad_variant_id, "ad_102")
        self.assertEqual(recommendation.scope_id, "scope_325")
        self.assertEqual(recommendation.element, "product image crop")
        self.assertIn("no crop-performance result is assumed", recommendation.reference)
        self.assertIn(
            "outcome-report_",
            " ".join(row["source_id"] for row in plan.evidence_refs_json),
        )
        proposal = next(
            row
            for row in analyze_comparisons(evidence).comparisons_json
            if row["status"] == "proposed"
        )
        self.assertEqual(proposal["varied"], ["product crop size"])
        self.assertIn("equal spend per arm", proposal["held_fixed"])

    def test_keeps_market_specific_storefront_copy_and_flags_wrong_address_art(self) -> None:
        parbhani = recommend_creative(
            self.scored_retriever.retrieve("case_452")
        ).recommendations[0]
        nashik = recommend_creative(
            self.scored_retriever.retrieve("case_595")
        ).recommendations[0]

        self.assertEqual(parbhani.ad_variant_id, "ad_72")
        self.assertIn("Parbhani", parbhani.proposed_change)
        self.assertIn("431401", " ".join(ref.detail for ref in parbhani.evidence_refs))
        self.assertEqual(nashik.ad_variant_id, "ad_71")
        self.assertIn("Sambhajinagar", nashik.proposed_change)
        self.assertIsNone(nashik.test_arms)

    def test_keeps_required_campaign_cues_in_copy_tests(self) -> None:
        first_session = self.scored_retriever.retrieve("case_61")
        session_plan = recommend_creative(first_session)
        self.assertEqual(session_plan.recommendations[0].ad_variant_id, "ad_64")
        self.assertIn("football-season", session_plan.recommendations[0].proposed_change)
        self.assertTrue(
            any(
                row["status"] == "proposed"
                for row in analyze_comparisons(first_session).comparisons_json
            )
        )

        draft_publish = self.scored_retriever.retrieve("case_64")
        publish_plan = recommend_creative(draft_publish)
        self.assertEqual(publish_plan.recommendations[0].ad_variant_id, "ad_132")
        self.assertTrue(
            any(
                "Create a draft in the sandbox" in row["detail"]
                for row in publish_plan.evidence_refs_json
            )
        )
        self.assertTrue(
            any(
                row["status"] == "proposed"
                for row in analyze_comparisons(draft_publish).comparisons_json
            )
        )

    def test_cta_test_requires_a_cataloged_alternative_with_same_copy_and_media(self) -> None:
        evidence = self.scored_retriever.retrieve("case_61")
        baseline = next(ad for ad in evidence.ads if ad["ad_id"] == "ad_63")
        ads = tuple(
            {
                **ad,
                "ad_copy": baseline["ad_copy"],
                "media_path": baseline["media_path"],
                "cta": "Learn More",
            }
            if ad["ad_id"] == "ad_64"
            else ad
            for ad in evidence.ads
        )
        request = replace(
            evidence.request,
            question="Please test a different CTA label against the current CTA.",
        )
        plan = recommend_creative(replace(evidence, request=request, ads=ads))

        self.assertEqual(len(plan.recommendations), 1)
        recommendation = plan.recommendations[0]
        self.assertEqual(recommendation.element, "CTA")
        self.assertEqual(len(recommendation.test_arms or ()), 2)
        self.assertIn("Learn More", recommendation.proposed_change)
        self.assertIn("ad_64", {row["source_id"] for row in plan.evidence_refs_json})


if __name__ == "__main__":
    unittest.main()
