"""Run the rollout budget checks for the first worked case and boundary cases."""

import csv
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from allocation import allocate_budget
from case_evidence import DATASET, get_case_evidence
from delivery_metrics import calculate_delivery_metrics


class AllocationChecks(unittest.TestCase):
    def setUp(self):
        self.packet = get_case_evidence("case_01", sample=True)

    def run_plan(self):
        metrics = [calculate_delivery_metrics(self.packet, d) for d in self.packet["deliveries"]]
        return allocate_budget(self.packet, metrics)

    def test_worked_allocation_and_unspent_balance(self):
        with (DATASET / "sample_output.csv").open(encoding="utf-8-sig", newline="") as f:
            expected = next(r for r in csv.DictReader(f) if r["case_id"] == self.packet["request"]["case_id"])
        result = self.run_plan()
        self.assertCountEqual(result["allocations"], json.loads(expected["allocations_json"]))
        self.assertEqual(result["unallocated_budget_usd"], float(expected["unallocated_budget_usd"]))
        self.assertEqual(len(result["decisions"]), len(self.packet["deliveries"]))

    def test_peer_or_ineligible_scope_receives_no_spend(self):
        first = self.run_plan()["allocations"][0]
        for scope in self.packet["scopes"]:
            scope["eligible"] = scope["scope_id"] == first["scope"]["scope_id"]
        for ad in self.packet["ads"]:
            if ad["ad_id"] == first["ad_variant_id"]:
                ad["ad_source"] = "peer"
        self.assertEqual(self.run_plan()["allocations"], [])

    def test_cent_budget_and_duplicate_records(self):
        self.packet["request"]["budget_usd"] = "10.09"
        metrics = [calculate_delivery_metrics(self.packet, d) for d in self.packet["deliveries"]]
        self.packet["deliveries"] *= 2
        result = allocate_budget(self.packet, metrics * 2)
        self.assertEqual(len(result["allocations"]), 1)
        self.assertEqual(result["allocations"][0]["allocation_usd"], 10.09)
        self.assertEqual(result["unallocated_budget_usd"], 0)
        self.assertTrue(all(len(row["delivery_ids"]) == 1 for row in result["decisions"]))

    def test_current_fulfillment_capacity_and_future_release(self):
        limit = self.packet["ad_limits"][0]
        limit["remaining_capacity"] = 1
        future = dict(limit, limit_id="release", effective_on="2099-01-01", remaining_capacity=100)
        stale = dict(limit, limit_id="old", reported_on="2000-01-01", effective_on="2000-01-01",
                     remaining_capacity=0)
        self.packet["ad_limits"].extend([future, stale])
        decision = next(d for d in self.run_plan()["decisions"] if limit["limit_id"] in d["source_ids"])
        self.assertEqual(decision["allocation_usd"], 9)
        self.assertNotIn("release", decision["source_ids"])
        self.assertNotIn("old", decision["source_ids"])

    def test_two_ads_share_scope_room_and_a_second_delivery_adds_no_capacity(self):
        # Make a second, more expensive, independently passing ad in the cheapest scope.
        first = self.run_plan()["allocations"][0]
        scope_id, ad_id = first["scope"]["scope_id"], first["ad_variant_id"]
        d = next(d for d in self.packet["deliveries"] if (d["scope_id"], d["ad_id"]) == (scope_id, ad_id))
        metrics = [calculate_delivery_metrics(self.packet, delivery) for delivery in self.packet["deliveries"]]
        original = next(r for r in metrics if r["delivery_id"] == d["delivery_id"])
        second = dict(d, delivery_id="extra_delivery", ad_id="extra_ad")
        extra_ad = dict(next(a for a in self.packet["ads"] if a["ad_id"] == ad_id), ad_id=second["ad_id"])
        self.packet["ads"].append(extra_ad)
        self.packet["deliveries"].append(second)
        alt = deepcopy(original)
        alt.update(delivery_id=second["delivery_id"], ad_variant_id=second["ad_id"], qualifying_outcomes=5)
        alt["primary"]["value"] = alt["spend_usd"] / 5
        metrics.append(alt)
        repeat = dict(d, delivery_id="second_cohort")
        self.packet["deliveries"].append(repeat)
        metrics.append(dict(original, delivery_id=repeat["delivery_id"]))
        self.packet["ad_limits"].append(dict(self.packet["ad_limits"][0], scope_id=scope_id,
                                             ad_id=ad_id, limit_id="incremental_room",
                                             max_spend_usd=30.01, remaining_capacity=None))
        result = allocate_budget(self.packet, metrics)
        bookings = {r["ad_variant_id"]: r["allocation_usd"] for r in result["allocations"]
                    if r["scope"]["scope_id"] == scope_id}
        self.assertEqual(bookings, {ad_id: 30.01, second["ad_id"]: 79.99})
        self.assertEqual(result["unallocated_budget_usd"], 15)

    def test_minimum_evidence_deadline_and_creative_clearance(self):
        before = self.packet["request"]["question"]
        self.packet["request"]["question"] += " Require at least 500 confirmed outcomes before funding."
        self.assertEqual(self.run_plan()["allocations"], [])
        self.packet["request"]["question"] = before
        self.packet["placement_clearance"] = {
            (d["scope_id"], d["ad_id"]): {"approved": False, "reason": "Signed clearance is pending."}
            for d in self.packet["deliveries"]
        }
        self.assertEqual(self.run_plan()["allocations"], [])
        del self.packet["placement_clearance"]
        self.packet["request"]["decision_deadline"] = "2000-01-01"
        self.assertEqual(self.run_plan()["allocations"], [])

    def test_joint_cap_follows_visible_dated_terms(self):
        self.packet["request"]["question"] += (
            " The shared cap covers ad_12 and ad_13 together."
            " The shared cap published and effective on 2026-05-31 was $78."
            " The shared cap published and effective on 2026-06-01 is $45.23."
            " The shared cap published and effective on 2026-06-06 is $200."
        )
        result = self.run_plan()
        self.assertEqual(sum(a["allocation_usd"] for a in result["allocations"]), 45.23)
        self.assertEqual(result["unallocated_budget_usd"], 134.77)

    def test_exclusive_net_booking_uses_whole_outcomes_and_signed_incentive(self):
        evidence = self.packet
        request = evidence["request"]
        metrics = [calculate_delivery_metrics(evidence, d) for d in evidence["deliveries"]]
        request.update(objective="net_value", budget_usd="47", question="The reservations are full-budget alternatives.")
        for row in metrics:
            row["primary"]["name"] = request["objective"]
            row["unit_contribution_usd"] = 25.50
        plan = allocate_budget(evidence, metrics)
        bookings = [r for r in plan["decisions"] if "projected_net_value_usd" in r]
        self.assertGreaterEqual(len(bookings), 2)
        for row in bookings:
            metric = next(m for m in metrics if m["delivery_id"] == row["delivery_ids"][0])
            price = row["booking_price_usd"]
            count = int(price * metric["qualifying_outcomes"] / metric["spend_usd"])
            self.assertEqual(row["projected_qualifying_outcomes"], count)
            self.assertAlmostEqual(row["projected_net_value_usd"],
                                   count * metric["unit_contribution_usd"] - price)
        self.assertEqual(len(plan["allocations"]), 1)
        best = max(bookings, key=lambda r: r["projected_net_value_usd"])
        self.assertEqual(plan["allocations"][0]["ad_variant_id"], best["ad_variant_id"])
        self.assertEqual(plan["allocations"][0]["allocation_usd"], float(request["budget_usd"]))
        for row in metrics:
            row["unit_contribution_usd"] = 0
        self.assertEqual(allocate_budget(evidence, metrics)["allocations"], [])

    def test_indivisible_quotes_cannot_be_partially_funded(self):
        evidence = self.packet
        metrics = [calculate_delivery_metrics(evidence, d) for d in evidence["deliveries"]]
        evidence["request"].update(objective="max_confirmed_outcomes",
                                   question="Book at most one complete block. No partial blocks.")
        for row in metrics:
            row["primary"]["name"] = "max_confirmed_outcomes"
        # One alternative costs $50 at $9/order. The other costs $25 at $6/order.
        evidence["ad_limits"][0]["max_spend_usd"] = 50
        video = next(row for row in metrics if row["secondary"]["meets_limit"] and row["primary"]["value"] == 6)
        evidence["ad_limits"].append(dict(evidence["ad_limits"][0], ad_id=video["ad_variant_id"],
                                          scope_id=video["scope"]["scope_id"], limit_id="second_quote",
                                          max_spend_usd=25))
        plan = allocate_budget(evidence, metrics)
        self.assertEqual(len(plan["allocations"]), 1)
        ab = plan["allocations"][0]
        funded = next(d for d in plan["decisions"] if d["allocation_usd"] > 0)
        self.assertEqual(ab["allocation_usd"], funded["booking_price_usd"])
        self.assertEqual(ab["allocation_usd"], 50)
        evidence["request"]["budget_usd"] = "0.99"
        self.assertEqual(allocate_budget(evidence, metrics)["allocations"], [])

    def test_secondary_safety_audit_must_independently_pass(self):
        self.packet["request"]["question"] += " Require zero live-mode misroutes in the separate routing review."
        self.assertEqual(self.run_plan()["allocations"], [])
        baseline = self.packet["secondary_reports"][0]
        for delivery in self.packet["deliveries"]:
            delivery_id = delivery["delivery_id"]
            self.packet["secondary_reports"].append(dict(
                baseline, metric="live_mode_misrouting_rate", delivery_id=delivery_id,
                report_id="audit_" + delivery_id, numerator=0, denominator=25))
        plan = self.run_plan()
        self.assertTrue(plan["allocations"])
        approved = next(d for d in plan["decisions"] if d["allocation_usd"])
        review = approved["additional_checks"][0]
        self.assertIn(review["report_id"], approved["source_ids"])
        report = next(s for s in self.packet["secondary_reports"] if s["report_id"] == review["report_id"])
        report["numerator"] = 1
        plan = self.run_plan()
        rejected = next(d for d in plan["decisions"] if d["delivery_ids"] == approved["delivery_ids"])
        self.assertEqual(rejected["allocation_usd"], 0)

    def test_only_verified_arm_covering_exact_placement_can_change_rank(self):
        metrics = [calculate_delivery_metrics(self.packet, d) for d in self.packet["deliveries"]]
        # Two individually valid runs of one placement; the poorer run would lose to another ad.
        base = next(m for m in metrics if m["secondary"]["meets_limit"] and m["primary"]["value"] == 9)
        original = next(d for d in self.packet["deliveries"] if d["delivery_id"] == base["delivery_id"])
        second_id = "additional_treatment_delivery"
        self.packet["deliveries"].append(dict(original, delivery_id=second_id))
        metrics.append(dict(base, delivery_id=second_id, qualifying_outcomes=72))
        self.packet["request"]["budget_usd"] = "20"
        under_review = [base["delivery_id"], second_id]
        arm = {"delivery_ids": under_review, "pooled": {"qualifying_outcomes": 80, "spend_usd": 144}}
        test = {"comparison_id": "example_test", "arm_results": [arm]}
        with patch("allocation.analyzed_comparisons", return_value=[test]):
            plan = allocate_budget(self.packet, metrics)
            self.assertEqual(plan["allocations"][0]["ad_variant_id"], base["ad_variant_id"])
            self.assertIn(test["comparison_id"], next(d["source_ids"] for d in plan["decisions"] if d["allocation_usd"]))
            arm["delivery_ids"] = under_review + ["another_scope"]
            alternative = allocate_budget(self.packet, metrics)
            self.assertNotEqual(alternative["allocations"][0]["ad_variant_id"], base["ad_variant_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
