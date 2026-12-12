from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE if (CODE / "dataset").is_dir() else CODE.parent
sys.path.insert(0, str(CODE))

from src.agent import plan_request
from src.creative_analyzer import assess_local_creative
from src.data_loader import load_requests
from src.database import CampaignDatabase
from src.optimizer import allocate, decision_metrics
from src.validator import JSON_FIELDS, validate_plan
from evaluator.scoring import requires_unimplemented_visual_review


class AgentTests(unittest.TestCase):
    def test_scored_request_ids_load_without_duplicates(self) -> None:
        requests = load_requests(ROOT / "dataset" / "marketing_requests.csv")
        self.assertEqual(len(requests), 500)
        self.assertEqual(len({request.case_id for request in requests}), 500)
        self.assertTrue(all(request.case_id for request in requests))

    def test_duplicate_and_missing_case_ids_are_rejected(self) -> None:
        contents = (
            "case_id,campaign_id,question,as_of,decision_deadline,budget_usd,objective,success_event,"
            "outcome_value_usd,incentive_cost_usd,secondary_metric,secondary_operator,secondary_limit_pct\n"
            "case_x,campaign_01,q,2026-01-01,2026-01-02,10,cost_per_outcome,event,,,metric,<=,5\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.csv"
            path.write_text(contents + contents.splitlines()[1] + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate case_id"):
                load_requests(path)
            path.write_text(contents.replace("case_x,", ",", 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing case_id"):
                load_requests(path)

    def test_sqlite_queries_are_scoped_and_cut_off(self) -> None:
        with CampaignDatabase(ROOT / "dataset") as database:
            scopes = database.scopes("case_01")
            self.assertTrue(scopes)
            scope_ids = [scope["scope_id"] for scope in scopes]
            deliveries = database.deliveries(scope_ids, "2026-06-05")
            self.assertTrue(deliveries)
            self.assertTrue(all(row["delivery_date"] <= "2026-06-05" for row in deliveries))
            self.assertTrue(all(row["scope_id"] in scope_ids for row in deliveries))

    def test_complete_plan_is_serializable_and_within_budget(self) -> None:
        request = next(
            item for item in load_requests(ROOT / "dataset" / "sample_marketing_requests.csv")
            if item.case_id == "case_01"
        )
        with CampaignDatabase(ROOT / "dataset") as database:
            plan, trace = plan_request(database, request)
        self.assertEqual(validate_plan(plan, request), [])
        self.assertGreaterEqual(len(plan["decision_metrics_json"]), 1)
        self.assertGreaterEqual(len(plan["evidence_refs_json"]), 1)
        self.assertEqual(trace["case_id"], request.case_id)
        capped = next(
            item for item in plan["decision_metrics_json"]
            if item["ad_variant_id"] == "ad_12" and item["scope"]["scope_id"] == "scope_110"
        )
        self.assertEqual(capped["primary"]["remaining_capacity_outcomes"], 12)
        self.assertEqual(capped["primary"]["capacity_implied_spend_cap_usd"], 108.0)
        for field in JSON_FIELDS:
            self.assertIsInstance(json.loads(json.dumps(plan[field])), list)

    def test_ab_test_and_pending_secondary_do_not_become_confirmed(self) -> None:
        request = next(
            item for item in load_requests(ROOT / "dataset" / "sample_marketing_requests.csv")
            if item.case_id == "case_01"
        )
        with CampaignDatabase(ROOT / "dataset") as database:
            plan, _ = plan_request(database, request)
        self.assertTrue(any(item["status"] == "analyzed" for item in plan["comparisons_json"]))
        pending = [
            item for item in plan["decision_metrics_json"]
            if item["secondary"]["status"] == "pending"
        ]
        self.assertTrue(pending)
        self.assertTrue(all(item["secondary"]["meets_limit"] is None for item in pending))
        funded = {(item["ad_variant_id"], item["scope"]["scope_id"]) for item in plan["allocations_json"]}
        self.assertNotIn(("ad_12", "scope_29"), funded)

    def test_peer_creative_is_used_as_a_nonperformance_reference(self) -> None:
        request = next(
            item for item in load_requests(ROOT / "dataset" / "sample_marketing_requests.csv")
            if item.case_id == "case_33"
        )
        with CampaignDatabase(ROOT / "dataset") as database:
            plan, _ = plan_request(database, request)
            recommendation = plan["creative_recommendations_json"][0]
            peer_ad = database.ads()[recommendation["ad_variant_id"]]
        self.assertEqual(peer_ad["ad_source"], "peer")
        self.assertEqual(peer_ad["brand"], "Meesho")
        self.assertIn("not a performance benchmark", recommendation["proposed_change"])
        self.assertTrue(any(ref["source_id"] == recommendation["ad_variant_id"] for ref in plan["evidence_refs_json"]))

    def test_sample_allocations_match_worked_plans_as_unordered_sets(self) -> None:
        requests = load_requests(ROOT / "dataset" / "sample_marketing_requests.csv")
        with (ROOT / "dataset" / "sample_output.csv").open(newline="", encoding="utf-8") as stream:
            expected = {row["case_id"]: json.loads(row["allocations_json"]) for row in csv.DictReader(stream)}
        with CampaignDatabase(ROOT / "dataset") as database:
            for request in requests:
                actual, _ = plan_request(database, request)
                self.assertEqual(
                    sorted(
                        (row["ad_variant_id"], row["scope"]["scope_id"], row["allocation_usd"])
                        for row in actual["allocations_json"]
                    ),
                    sorted(
                        (row["ad_variant_id"], row["scope"]["scope_id"], row["allocation_usd"])
                        for row in expected[request.case_id]
                    ),
                    request.case_id,
                )

    def test_optimizer_obeys_budget_scope_and_ad_caps(self) -> None:
        request = SimpleNamespace(budget_usd=70.0, objective="cost_per_outcome")
        def candidate(ad: str, rate: float, ad_cap: float) -> dict:
            return {
                "scope_eligible": True,
                "primary_state": "confirmed",
                "outcome_state": "confirmed",
                "secondary_state": "confirmed",
                "meets_limit": True,
                "spend": 100.0,
                "outcomes": rate * 100,
                "primary_value": None,
                "scope_id": "scope_a",
                "ad_id": ad,
                "scope": {"max_spend_usd": 60.0},
                "scope_cap": 60.0,
                "ad_cap": ad_cap,
            }
        allocations, unallocated = allocate(request, [candidate("ad_a", 0.2, 20.0), candidate("ad_b", 0.1, 60.0)])
        self.assertEqual(allocations[0]["allocation_usd"], 20.0)
        self.assertLessEqual(sum(item["allocation_usd"] for item in allocations), 60.0)
        self.assertLessEqual(sum(item["allocation_usd"] for item in allocations) + unallocated, request.budget_usd)
        self.assertAlmostEqual(sum(item["allocation_usd"] for item in allocations) + unallocated, request.budget_usd)

    def test_signed_handoffs_block_wrong_variants_and_recommend_funded_creatives(self) -> None:
        requests = {
            item.case_id: item
            for item in load_requests(ROOT / "dataset" / "marketing_requests.csv")
        }
        expected = {
            "case_78": "ad_219",
            "case_93": "ad_214",
            "case_101": "ad_102",
            "case_241": "ad_211",
            "case_305": "ad_213",
            "case_409": "ad_212",
        }
        with CampaignDatabase(ROOT / "dataset") as database:
            for case_id, expected_ad in expected.items():
                plan, _ = plan_request(database, requests[case_id])
                funded = {
                    (item["ad_variant_id"], item["scope"]["scope_id"])
                    for item in plan["allocations_json"]
                }
                self.assertIn(expected_ad, {ad_id for ad_id, _ in funded}, case_id)
                self.assertTrue(all(
                    item["creative_clearance"]["status"] == "approved"
                    for item in plan["decision_metrics_json"]
                    if (item["ad_variant_id"], item["scope"]["scope_id"]) in funded
                    and item["creative_clearance"]["requires_clearance"]
                ), case_id)
                for recommendation in plan["creative_recommendations_json"]:
                    if recommendation.get("scope_id"):
                        self.assertIn(
                            (recommendation["ad_variant_id"], recommendation["scope_id"]),
                            funded,
                            case_id,
                        )

    def test_placement_wide_artwork_requirement_blocks_unlisted_variant(self) -> None:
        request = next(
            item for item in load_requests(ROOT / "dataset" / "marketing_requests.csv")
            if item.case_id == "case_75"
        )
        with CampaignDatabase(ROOT / "dataset") as database:
            plan, _ = plan_request(database, request)
        self.assertEqual(plan["allocations_json"], [])
        self.assertAlmostEqual(plan["unallocated_budget_usd"], request.budget_usd)
        recommendation = plan["creative_recommendations_json"][0]
        self.assertEqual(recommendation["visual_evidence_status"], "local_asset_review")
        self.assertIn("Do not release", recommendation["proposed_change"])
        self.assertEqual(recommendation["ad_variant_id"], "ad_54")

    def test_unknown_visual_interpretation_is_not_passed_as_semantic_review(self) -> None:
        request = SimpleNamespace(question="Inspect the portion that actually ran in the video.")
        output = {"creative_recommendations_json": [{
            "visual_evidence_status": "engagement_metadata_only",
        }]}
        self.assertTrue(requires_unimplemented_visual_review(request, output))
        request.question = "What does the actual product image show?"
        output["creative_recommendations_json"] = [{
            "visual_evidence_status": "local_asset_review",
        }]
        self.assertFalse(requires_unimplemented_visual_review(request, output))

    def test_pending_counts_are_null_but_confirmed_zero_counts_stay_numeric(self) -> None:
        request = next(
            item for item in load_requests(ROOT / "dataset" / "marketing_requests.csv")
            if item.case_id == "case_58"
        )
        with CampaignDatabase(ROOT / "dataset") as database:
            plan, _ = plan_request(database, request)
        pending = [
            item["primary"] for item in plan["decision_metrics_json"]
            if item["primary"]["status"] == "pending"
        ]
        self.assertTrue(pending)
        self.assertTrue(all(item["qualifying_outcomes"] is None for item in pending))
        self.assertTrue(all(item["cost_per_outcome_usd"] is None for item in pending))

        zero_candidate = {
            "ad_id": "ad_zero",
            "scope_id": "scope_zero",
            "primary_name": "cost_per_outcome",
            "primary_value": None,
            "primary_state": "unavailable",
            "outcome_state": "confirmed",
            "outcomes": 0,
            "spend": 10.0,
            "funnel_steps": [],
            "limit": None,
            "capacity_spend_cap": None,
            "secondary_value": 0.0,
            "secondary_state": "confirmed",
            "secondary_numerator": 0,
            "secondary_denominator": 10,
            "meets_limit": True,
            "creative_clearance": {"status": "unverified"},
        }
        request_shape = SimpleNamespace(
            secondary_metric="metric",
            secondary_operator="<=",
            secondary_limit_pct=5.0,
            question="",
        )
        result = decision_metrics([zero_candidate], request_shape)[0]
        self.assertEqual(result["primary"]["qualifying_outcomes"], 0)

    def test_local_image_clearance_uses_exact_asset_and_active_rule(self) -> None:
        limit = {
            "limit_id": "ad-limit_test",
            "reason": "The dark device hero is the version cleared under this display inventory.",
        }
        dark = assess_local_creative({
            "ad": {"media_path": "media/apple/android-trade-in-1059952120380116.jpg"},
            "limit": limit,
        })
        silver = assess_local_creative({
            "ad": {"media_path": "media/apple/iphone-trade-in-1446205074020714.jpg"},
            "limit": limit,
        })
        self.assertEqual(dark["status"], "approved")
        self.assertEqual(silver["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
