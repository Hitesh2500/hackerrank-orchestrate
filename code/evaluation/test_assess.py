"""Regression checks for independent verdicts and comparison against public examples."""

import csv
import json
import sys
import unittest
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_evidence import DATASET, get_case_evidence
from evaluation.assess import Audit, assess, assess_test_cost, compare_sample
from evaluation.quoted_tests import check_required_quotes
from main import build_plan


class WholeAgentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (DATASET / "sample_marketing_requests.csv").open(newline="", encoding="utf-8-sig") as stream:
            cases = list(csv.DictReader(stream))
        # Choose examples by schema metadata. Reference output is only used after a plan is built.
        cls.examples = {}
        for name in ("cost_per_outcome", "max_confirmed_outcomes", "net_value"):
            request = next(r for r in cases if r["objective"] == name)
            evidence = get_case_evidence(request["case_id"], sample=True)
            plan, trace = build_plan(evidence)
            cls.examples[name] = evidence, plan, trace

    def test_corrupt_primary_for_each_objective(self):
        for name, (evidence, plan, trace) in self.examples.items():
            with self.subTest(name=name):
                self.assertFalse(assess(evidence, plan, trace)["failures"])
                altered = deepcopy(plan)
                row = next(m for m in altered["decision_metrics_json"] if m["primary"]["value"] is not None)
                row["primary"]["value"] += 1
                findings = assess(evidence, altered, trace)
                self.assertTrue(any("primary" in issue for issue in findings["failures"]))

    def test_invalid_citation_and_late_retrieval(self):
        evidence, plan, trace = self.examples["cost_per_outcome"]
        p = deepcopy(plan)
        e = deepcopy(evidence)
        p["evidence_refs_json"].append({"source_id": "missing_record", "detail": "unsupported"})
        e["outcome_reports"][0]["reported_on"] = "2099-01-01"
        result = assess(e, p, trace)
        self.assertTrue(any("as-of breach" in error for error in result["failures"]))
        self.assertTrue(any("missing_record" in error for error in result["failures"]))

    def test_budget_and_trace_mutations(self):
        evidence, plan, trace = self.examples["cost_per_outcome"]
        p = deepcopy(plan)
        p["unallocated_budget_usd"] += 1
        t = deepcopy(trace)
        t["evidence"]["secondary_reports"].pop()
        findings = assess(evidence, p, t)
        self.assertTrue(any("reconcile" in issue for issue in findings["failures"]))
        self.assertTrue(any("trace evidence" in issue for issue in findings["failures"]))

    def test_no_free_test_or_same_day_readout(self):
        ev = {
            "request": {"question": "A test needs $12 of media per arm plus a one-time $5 setup fee."},
            "ad_limits": [],
        }
        test = dict(
            estimated_cost_usd=24,
            available_for_test_usd=24,
            fits_budget=True,
            media_per_arm_usd=12,
            setup_fee_usd=5,
            start_date="2026-06-01",
            required_per_arm=24,
            daily_per_arm=12,
            delivery_days=2,
            review_days=3,
            result_date="2026-06-03",
            result_deadline="2026-06-04",
            fits_deadline=True,
        )
        verdict = Audit()
        assess_test_cost(test, ev, Decimal(24), verdict)
        self.assertTrue(any("29" in issue for issue in verdict.fail))
        self.assertTrue(any("reporting time" in issue for issue in verdict.fail))
        self.assertTrue(any("deadline" in issue for issue in verdict.fail))

    def test_infeasible_signed_slots_still_require_a_costed_proposal(self):
        terms = (
            "Start February 22 and allow two more days after delivery. "
            "Standard costs $28 total, needs 24 assigned users per arm, has 30 available per arm in total, "
            "and delivers 12 per arm per day. Faster costs $22 total, needs 16 per arm, can deliver "
            "16 per arm per day, and has 13 approved unique users per arm in total."
        )
        evidence = {
            "request": {
                "as_of": "2026-02-21",
                "question": "Can the opening-copy test be ready for the February 25 readout? Choose the larger sample.",
            },
            "ad_limits": [
                dict(
                    scope_id="scope",
                    ad_id="ad",
                    limit_id="quote",
                    reason=terms,
                    reported_on="2026-02-21",
                    effective_on="2026-02-21",
                )
            ],
        }
        plan = {"unallocated_budget_usd": 30}

        def check(proposals):
            audit = Audit()
            check_required_quotes(evidence, plan, proposals, audit)
            return audit.fail

        self.assertTrue(check([]))
        self.assertTrue(check([{"estimated_cost_usd": 28, "source_ids": ["quote"]}]))
        common = dict(
            available_for_test_usd=30,
            fits_budget=True,
            start_date="2026-02-22",
            result_deadline="2026-02-25",
            review_days=2,
        )
        options = [
            dict(
                common,
                slot="Standard",
                estimated_cost_usd=28,
                required_per_arm=24,
                available_per_arm=30,
                daily_per_arm=12,
                delivery_days=2,
                result_date="2026-02-26",
                fits_inventory=True,
                fits_deadline=False,
            ),
            dict(
                common,
                slot="Faster",
                estimated_cost_usd=22,
                required_per_arm=16,
                available_per_arm=13,
                daily_per_arm=16,
                delivery_days=1,
                result_date="2026-02-25",
                fits_inventory=False,
                fits_deadline=True,
            ),
        ]
        proposal = dict(
            estimated_cost_usd=22, source_ids=["quote"], selected_slot=None, slot_options=options
        )
        self.assertEqual(check([proposal]), [])
        for field, bad in [
            ("fits_inventory", True),
            ("available_per_arm", 17),
            ("review_days", 0),
            ("result_date", "2026-02-23"),
            ("estimated_cost_usd", 2),
        ]:
            with self.subTest(field=field):
                changed = deepcopy(proposal)
                changed["slot_options"][1][field] = bad
                self.assertTrue(check([changed]))
        self.assertTrue(check([dict(proposal, selected_slot="Faster")]))

    def test_reference_comparison_catches_changed_count(self):
        with (DATASET / "sample_output.csv").open(newline="", encoding="utf-8-sig") as stream:
            raw = next(
                r for r in csv.DictReader(stream) if "qualifying_outcomes" in r["decision_metrics_json"]
            )
        changed = dict(raw)
        rows = json.loads(raw["decision_metrics_json"])
        rows[0]["qualifying_outcomes"] += 1
        changed["decision_metrics_json"] = json.dumps(rows)
        self.assertTrue(compare_sample(raw, raw)["metrics_exact"])
        self.assertFalse(compare_sample(changed, raw)["reference_metrics_matched"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
