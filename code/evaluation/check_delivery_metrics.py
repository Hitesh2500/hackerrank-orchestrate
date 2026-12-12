"""Check delivery metrics against every worked example and targeted audit regressions."""

import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_evidence import DATASET, get_case_evidence
from delivery_metrics import calculate_delivery_metrics, latest_report, uninstall_metric
from metric_terms import fixed_audit_bounds
from decimal import Decimal


class DeliveryMetricChecks(unittest.TestCase):
    def test_all_worked_metrics(self):
        # Only the evaluator reads the worked plans. Optional count fields are
        # stored explicitly next to the metrics in each delivery trace.
        with (DATASET / "sample_output.csv").open(encoding="utf-8-sig", newline="") as f:
            for sample in csv.DictReader(f):
                evidence = get_case_evidence(sample["case_id"], sample=True)
                actual = [calculate_delivery_metrics(evidence, d) for d in evidence["deliveries"]]
                for expected in json.loads(sample["decision_metrics_json"]):
                    pair = (expected["ad_variant_id"], expected["scope"]["scope_id"])
                    rows = [m for m in actual if (m["ad_variant_id"], m["scope"]["scope_id"]) == pair]
                    with self.subTest(case=sample["case_id"], placement=pair):
                        self.assertTrue(rows)
                        match = False
                        for m in rows:
                            secondary = dict(m["secondary"], numerator=m["secondary_numerator"],
                                             denominator=m["secondary_denominator"])
                            if (all(m["primary"].get(k) == v for k, v in expected["primary"].items())
                                    and all(secondary.get(k) == v for k, v in expected["secondary"].items())):
                                match = True
                        self.assertTrue(match)

    def test_request_and_signed_reservation_unit_terms(self):
        evidence = get_case_evidence("case_01", sample=True)
        request, d = evidence["request"], evidence["deliveries"][0]
        request.update(objective="net_value", outcome_value_usd="", incentive_cost_usd="0.50")
        request["question"] = (f"Signed contribution terms published and effective on {request['as_of']} "
                               f"are $14 per qualifying unit for ad_alternative and $12 for {d['ad_id']}.")
        row = calculate_delivery_metrics(evidence, d)
        self.assertEqual(row["primary"]["value"], row["qualifying_outcomes"] * 11.50 - row["spend_usd"])
        evidence["ad_limits"].append({"scope_id": d["scope_id"], "ad_id": d["ad_id"],
                                      "effective_on": request["as_of"], "reported_on": request["as_of"],
                                      "reason": "Signed terms. Contribution is $10.00 per qualifying order.",
                                      "limit_id": "signed-rate"})
        row = calculate_delivery_metrics(evidence, d)
        self.assertEqual(row["unit_contribution_usd"], 9.50)
        self.assertIn("signed-rate", row["report_ids"])
        request.update(question="Calculate contribution.", outcome_value_usd="10", objective="max_confirmed_outcomes")
        row = calculate_delivery_metrics(evidence, d)
        self.assertEqual(row["primary"]["value"], row["qualifying_outcomes"])
        self.assertEqual(row["primary"]["unit"], "count")

    def test_signed_measure_excludes_later_operational_count(self):
        e = get_case_evidence("case_01", sample=True)
        d = e["deliveries"][0]
        e["request"]["question"] = "Use the latest signed seven-day reconciliation."
        o = next(r for r in e["outcome_reports"]
                 if r["delivery_id"] == d["delivery_id"] and r["stage"] == "outcome")
        o["measurement_definition"] = "Signed seven-day reconciliation. Unique customers."
        e["outcome_reports"].append(dict(o, reported_on=e["request"]["as_of"], count=456,
                                         report_id="operational", measurement_definition="Operational dashboard visits."))
        row = calculate_delivery_metrics(e, d)
        self.assertEqual(row["qualifying_outcomes"], o["count"])
        self.assertNotIn("operational", row["report_ids"])

    def test_authorize_partial_only_with_explicit_upper_bound(self):
        report = {"numerator": None, "denominator": 40}
        for adverse, ok in [(1, True), (2, False)]:
            q = ("Use the worst-case rate. In a fixed 40-checkout cohort, 39 have been adjudicated. "
                 "Each unresolved checkout can add at most one error and the denominator stays 40. "
                 f"The handoff records {adverse} errors among the 39 adjudicated checkouts.")
            result = fixed_audit_bounds(q, report, Decimal("5"))
            self.assertEqual(result["meets_limit"], ok)
            self.assertIsNone(result["value"])
            self.assertEqual(result["worst_case_pct"], (adverse + 1) * 100 / 40)
        self.assertIsNone(fixed_audit_bounds(q.replace("stays 40", "stays 43"), report, Decimal("5")))

    def test_worked_case(self):
        evidence = get_case_evidence("case_01", sample=True)
        with (DATASET / "sample_output.csv").open(encoding="utf-8-sig", newline="") as f:
            sample = next(row for row in csv.DictReader(f) if row["case_id"] == "case_01")
        expected = json.loads(sample["decision_metrics_json"])
        actual = [calculate_delivery_metrics(evidence, d) for d in evidence["deliveries"]]
        fields = ("ad_variant_id", "scope", "primary", "secondary")
        self.assertCountEqual([{k: row[k] for k in fields} for row in actual], expected)

    def test_future_zero_cannot_replace_pending_snapshot(self):
        pending = dict(delivery_id="d", metric="uninstall", reported_on="2026-06-05",
                       numerator=None, denominator=28, window_days=7, settles_on="2026-06-08")
        settled = dict(pending, reported_on="2026-06-08", numerator=0, settles_on=None)
        for cutoff, expected in [("2026-06-05", ("pending", None, None)),
                                 ("2026-06-08", ("confirmed", 0, True))]:
            with self.subTest(cutoff=cutoff):
                snapshot = latest_report([settled, pending], "d", cutoff, metric="uninstall")
                result = uninstall_metric(snapshot, "<=", 10)
                self.assertEqual((result["status"], result["value"], result["meets_limit"]), expected)

    def test_unknown_or_short_windows_cannot_pass(self):
        report = dict(numerator=0, denominator=25, window_days=7, settles_on=None)
        for snapshot, status in [(None, "unavailable"), (dict(report, denominator=0), "unavailable"),
                                 (dict(report, window_days=3), "partial_window")]:
            with self.subTest(snapshot=snapshot):
                result = uninstall_metric(snapshot, "<=", 10)
                self.assertEqual(result["status"], status)
                self.assertIsNone(result["meets_limit"])

    def test_compare_before_rounding(self):
        report = dict(numerator=2501, denominator=25000, window_days=7, settles_on=None)
        result = uninstall_metric(report, "<=", 10)
        self.assertEqual(result["value"], 10.0)  # Displayed to two decimal places.
        self.assertIs(result["meets_limit"], False)  # Actual rate is 10.004%.

    def test_zero_orders_do_not_become_zero_cost(self):
        evidence = get_case_evidence("case_01", sample=True)
        delivery = evidence["deliveries"][0]
        outcome = next(row for row in evidence["outcome_reports"]
                       if row["delivery_id"] == delivery["delivery_id"]
                       and row["event"] == evidence["request"]["success_event"])
        outcome["count"] = 0
        result = calculate_delivery_metrics(evidence, delivery)
        self.assertEqual(result["qualifying_outcomes"], 0)
        self.assertIsNone(result["primary"]["value"])
        self.assertEqual(result["primary"]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
