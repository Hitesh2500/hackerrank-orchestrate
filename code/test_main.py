import unittest
from pathlib import Path

from main import CampaignAgent, EvidenceStore


ROOT = Path(__file__).resolve().parents[1]


class CampaignAgentDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = EvidenceStore(ROOT / "dataset")
        cls.agent = CampaignAgent(cls.store)

    def request(self, case_id):
        return next(row for row in self.store.requests if row["case_id"] == case_id)

    def test_latest_settled_reconciliation_replaces_snapshot(self):
        request = self.request("case_54")
        plan, _ = self.agent.plan(request)
        candidate = next(
            metric
            for metric in plan["decision_metrics"]
            if metric["ad_variant_id"] == "ad_41"
            and metric["scope"]["scope_id"] == "scope_336"
        )
        self.assertEqual(candidate["qualifying_outcomes"], 108)
        self.assertEqual(candidate["primary"]["status"], "confirmed")
        self.assertEqual(plan["allocations"][0]["allocation_usd"], 150.0)
        self.assertEqual(plan["unallocated_budget_usd"], 10.0)

    def test_signed_test_quote_has_cost_and_result_timing(self):
        plan, _ = self.agent.plan(self.request("case_50"))
        test = next(item for item in plan["comparisons"] if item["status"] == "proposed")
        self.assertEqual(test["estimated_cost_usd"], 50.0)
        self.assertEqual(test["available_for_test_usd"], 51.0)
        self.assertTrue(test["fits_budget"])
        self.assertEqual(test["expected_result_date"], "2026-01-31")
        self.assertTrue(test["fits_deadline"])

    def test_signed_contribution_request_funds_one_budget_block(self):
        plan, _ = self.agent.plan(self.request("case_36"))
        self.assertEqual(len(plan["allocations"]), 1)
        self.assertEqual(plan["allocations"][0]["allocation_usd"], 125.0)
        self.assertIn(plan["allocations"][0]["ad_variant_id"], {"ad_09", "ad_11"})
        self.assertIsNotNone(plan["allocations"][0]["estimated_net_value_usd"])

    def test_ineligible_case_scope_is_never_funded(self):
        plan, _ = self.agent.plan(self.request("case_52"))
        eligible = {
            row["scope_id"]
            for row in self.store.campaign_scopes("case_52")
            if int(row.get("eligible") or 0) == 1
        }
        self.assertTrue(plan["allocations"])
        self.assertTrue(
            all(item["scope"]["scope_id"] in eligible for item in plan["allocations"])
        )

    def test_same_request_is_reproducible(self):
        request = self.request("case_59")
        first, _ = self.agent.plan(request)
        second, _ = self.agent.plan(request)
        self.assertEqual(first, second)

    def test_placement_requirement_filters_ads_and_preserves_crop_clearance(self):
        placement, _ = self.agent.plan(self.request("case_132"))
        self.assertEqual(
            {item["ad_variant_id"] for item in placement["allocations"]},
            {"ad_09"},
        )
        self.assertIn("Apple Watch close-up", placement["creative_recommendations"][0]["proposed_change"])

        cleared, _ = self.agent.plan(self.request("case_52"))
        recommendation = cleared["creative_recommendations"][0]
        self.assertIn("top 76%", recommendation["reference"])
        self.assertIn("caption and CTA unchanged", recommendation["proposed_change"])
        self.assertIn("full uncropped image", recommendation["proposed_change"])

    def test_peer_benchmark_does_not_transfer_performance(self):
        plan, _ = self.agent.plan(self.request("case_68"))
        benchmark = next(
            item
            for item in plan["comparisons"]
            if item.get("reference_delivery", {}).get("delivery_id") == "delivery_1977"
        )
        self.assertFalse(benchmark["comparable_for_primary"])
        self.assertTrue(
            any("peer-inspired" in item["element"] for item in plan["creative_recommendations"])
        )
        self.assertTrue(
            any("inspiration only" in item["detail"] for item in plan["evidence_refs"])
        )

    def test_conditional_zero_cohort_gate_withholds_test(self):
        plan, _ = self.agent.plan(self.request("case_83"))
        test = next(item for item in plan["comparisons"] if item["status"] == "not_proposed")
        self.assertIn("Do not launch", test["decision_rule"])
        self.assertEqual(
            plan["creative_recommendations"][0]["element"],
            "conditional test eligibility",
        )


if __name__ == "__main__":
    unittest.main()
