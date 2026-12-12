from __future__ import annotations

import csv
import json
import sys
import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

from campaign_pipeline import (  # noqa: E402
    CampaignBrief,
    CaseEvidence,
    EvidenceRetriever,
    MarketingRequest,
    allocate_budget,
    calculate_decision_metrics,
    load_dataset,
)


AS_OF = date(2026, 1, 1)


def _case_evidence(
    objective: str,
    candidates: list[dict[str, Any]],
    *,
    budget: str = "100",
    secondary_limit: str = "10",
) -> CaseEvidence:
    scope_caps: dict[str, Decimal | None] = {}
    ads: dict[str, dict[str, str]] = {}
    deliveries: list[dict[str, Any]] = []
    outcome_reports: list[dict[str, Any]] = []
    secondary_reports: list[dict[str, Any]] = []
    ad_limits: list[dict[str, Any]] = []

    for candidate in candidates:
        ad_id = candidate["ad_id"]
        scope_id = candidate.get("scope_id", "scope_a")
        delivery_id = f"delivery-{ad_id}-{scope_id}"
        ads[ad_id] = {"ad_id": ad_id, "ad_source": "campaign"}
        scope_caps[scope_id] = candidate.get(
            "scope_cap", scope_caps.get(scope_id)
        )
        deliveries.append(
            {
                "delivery_id": delivery_id,
                "ad_id": ad_id,
                "scope_id": scope_id,
                "delivery_date": "2025-12-20",
                "spend_usd": candidate["spend_usd"],
                "evidence_roles": ["case_scope"],
            }
        )
        outcome_reports.append(
            {
                "report_id": f"outcome-report-{ad_id}",
                "delivery_id": delivery_id,
                "event": "qualified_event",
                "stage": "outcome",
                "count": candidate["outcomes"],
                "reported_on": candidate.get("outcome_reported_on", "2025-12-22"),
                "measurement_definition": candidate.get("measurement_definition"),
            }
        )
        secondary_reports.append(
            {
                "report_id": f"secondary-report-{ad_id}",
                "delivery_id": delivery_id,
                "metric": "risk_rate",
                "numerator": candidate.get("secondary_numerator", 0),
                "denominator": candidate.get("secondary_denominator", 10),
                "window_days": candidate.get("window_days", 7),
                "reported_on": candidate.get(
                    "secondary_reported_on", "2025-12-22"
                ),
            }
        )
        if "ad_cap" in candidate or "remaining_capacity" in candidate:
            ad_limits.append(
                {
                    "limit_id": f"ad-limit-{ad_id}",
                    "scope_id": scope_id,
                    "ad_id": ad_id,
                    "max_spend_usd": candidate.get("ad_cap"),
                    "remaining_capacity": candidate.get("remaining_capacity"),
                    "effective_on": candidate.get("limit_effective_on", "2025-12-20"),
                    "reported_on": candidate.get("limit_reported_on", "2025-12-20"),
                    "reason": "Synthetic dollar cap test",
                    "is_current": candidate.get("is_current", True),
                }
            )

    request = MarketingRequest(
        case_id="case_synthetic",
        campaign_id="campaign_synthetic",
        question="Allocate based on confirmed historical results.",
        as_of=AS_OF,
        decision_deadline=AS_OF,
        budget_usd=Decimal(budget),
        objective=objective,
        success_event="qualified_event",
        outcome_value_usd=Decimal("30") if objective == "net_value" else None,
        incentive_cost_usd=None,
        secondary_metric="risk_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal(secondary_limit),
    )
    case_scopes = tuple(
        {
            "scope_id": scope_id,
            "case_id": request.case_id,
            "eligible": 1,
            "max_spend_usd": cap,
        }
        for scope_id, cap in sorted(scope_caps.items())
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
        ads=tuple(ads.values()),
        deliveries=tuple(deliveries),
        outcome_reports=tuple(outcome_reports),
        secondary_reports=tuple(secondary_reports),
        ad_limits=tuple(ad_limits),
        ab_tests=(),
        video_segments=(),
    )


class BudgetAllocationTests(unittest.TestCase):
    def test_allocates_every_scored_request_within_limits(self) -> None:
        dataset = load_dataset(REPOSITORY_ROOT / "dataset")
        for evidence in EvidenceRetriever(dataset).retrieve_all():
            with self.subTest(case_id=evidence.request.case_id):
                plan = allocate_budget(evidence)
                self.assertEqual(
                    sum(
                        (
                            allocation.allocation_usd
                            for allocation in plan.allocations
                        ),
                        start=plan.unallocated_budget_usd,
                    ),
                    plan.request_budget_usd,
                )
                self.assertTrue(
                    all(allocation.evidence_refs for allocation in plan.allocations)
                )

                totals_by_scope: dict[str, Decimal] = {}
                for allocation in plan.allocations:
                    totals_by_scope[allocation.scope_id] = (
                        totals_by_scope.get(allocation.scope_id, Decimal(0))
                        + allocation.allocation_usd
                    )
                scopes = {row["scope_id"]: row for row in evidence.case_scopes}
                for scope_id, total in totals_by_scope.items():
                    scope_cap = scopes[scope_id]["max_spend_usd"]
                    if scope_cap is not None:
                        self.assertLessEqual(total, Decimal(str(scope_cap)))

                limits_by_pair: dict[tuple[str, str], list[Decimal]] = {}
                for limit in evidence.ad_limits:
                    if limit["is_current"]:
                        cap = limit["max_spend_usd"]
                        if cap is not None:
                            limits_by_pair.setdefault(
                                (limit["ad_id"], limit["scope_id"]), []
                            ).append(Decimal(str(cap)))
                for allocation in plan.allocations:
                    caps = limits_by_pair.get(
                        (allocation.ad_variant_id, allocation.scope_id), []
                    )
                    if caps:
                        self.assertLessEqual(
                            allocation.allocation_usd, min(caps)
                        )

    def test_ranks_all_three_objectives(self) -> None:
        candidates = [
            {"ad_id": "ad_a", "spend_usd": 100, "outcomes": 20},
            {"ad_id": "ad_b", "spend_usd": 20, "outcomes": 10},
        ]
        expected_first = {
            "cost_per_outcome": "ad_b",
            "max_confirmed_outcomes": "ad_b",
            "net_value": "ad_a",
        }

        for objective, ad_id in expected_first.items():
            with self.subTest(objective=objective):
                plan = allocate_budget(
                    _case_evidence(objective, candidates, budget="40")
                )
                self.assertEqual(plan.allocations[0].ad_variant_id, ad_id)
                self.assertEqual(plan.allocations[0].allocation_usd, Decimal("40.00"))
                self.assertEqual(plan.unallocated_budget_usd, Decimal("0.00"))

    def test_ranks_net_value_per_dollar_when_requested(self) -> None:
        evidence = _case_evidence(
            "net_value",
            [
                {"ad_id": "ad_more_total", "spend_usd": 100, "outcomes": 20},
                {"ad_id": "ad_more_efficient", "spend_usd": 20, "outcomes": 10},
            ],
            budget="40",
        )
        evidence = replace(
            evidence,
            request=replace(
                evidence.request,
                question="Rank by net contribution per dollar of observed ad spend.",
            ),
        )

        plan = allocate_budget(evidence)

        self.assertEqual(plan.allocations[0].ad_variant_id, "ad_more_efficient")
        self.assertEqual(plan.allocations[0].allocation_usd, Decimal("40.00"))

    def test_signed_booking_alternatives_allocate_best_positive_option(self) -> None:
        expected = {
            "case_59": ("ad_101", "scope_340", "135.00"),
            "case_145": ("ad_92", "scope_389", "125.00"),
            "case_245": ("ad_33", "scope_449", "150.00"),
            "case_282": ("ad_34", "scope_471", "150.00"),
            "case_291": ("ad_128", "scope_475", "160.00"),
            "case_343": ("ad_82", "scope_500", "160.00"),
            "case_346": ("ad_93", "scope_504", "125.00"),
            "case_518": ("ad_127", "scope_594", "160.00"),
            "case_626": ("ad_81", "scope_649", "160.00"),
        }
        retriever = EvidenceRetriever(load_dataset(REPOSITORY_ROOT / "dataset"))

        for case_id, expected_allocation in expected.items():
            with self.subTest(case_id=case_id):
                plan = allocate_budget(retriever.retrieve(case_id))
                self.assertEqual(len(plan.allocations), 1)
                allocation = plan.allocations[0]
                self.assertEqual(
                    (
                        allocation.ad_variant_id,
                        allocation.scope_id,
                        allocation.allocation_usd,
                    ),
                    (
                        expected_allocation[0],
                        expected_allocation[1],
                        Decimal(expected_allocation[2]),
                    ),
                )
                self.assertEqual(plan.unallocated_budget_usd, Decimal("0.00"))
                self.assertTrue(
                    any(
                        reference.source_id.startswith("ad-limit")
                        and "Signed account finance terms" in reference.detail
                        for reference in allocation.evidence_refs
                    )
                )

        loss_case = allocate_budget(retriever.retrieve("case_470"))
        self.assertEqual(loss_case.allocations, ())
        self.assertEqual(loss_case.unallocated_budget_usd, Decimal("135.00"))

    def test_sample_case_12_uses_net_contribution_per_dollar_order(self) -> None:
        dataset = load_dataset(
            REPOSITORY_ROOT / "dataset",
            request_filename="sample_marketing_requests.csv",
        )
        evidence = EvidenceRetriever(dataset).retrieve("case_12")
        plan = allocate_budget(evidence)
        with (REPOSITORY_ROOT / "dataset/sample_output.csv").open(
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            expected_row = next(
                row
                for row in csv.DictReader(stream)
                if row["case_id"] == "case_12"
            )
        expected = json.loads(expected_row["allocations_json"])

        metrics = {
            metric["scope"]["scope_id"]: metric
            for metric in calculate_decision_metrics(evidence)
            if metric["ad_variant_id"] == "ad_53"
        }
        midwest_efficiency = (
            Decimal(str(metrics["scope_101"]["primary"]["value"]))
            / Decimal(str(metrics["scope_101"]["spend_usd"]))
        )
        northeast_efficiency = (
            Decimal(str(metrics["scope_46"]["primary"]["value"]))
            / Decimal(str(metrics["scope_46"]["spend_usd"]))
        )

        self.assertGreater(midwest_efficiency, northeast_efficiency)
        self.assertEqual(plan.allocations_json, expected)

    def test_zero_and_pending_results_are_not_funded(self) -> None:
        evidence = _case_evidence(
            "max_confirmed_outcomes",
            [
                {"ad_id": "ad_good", "spend_usd": 20, "outcomes": 10},
                {"ad_id": "ad_zero", "spend_usd": 10, "outcomes": 0},
                {"ad_id": "ad_pending", "spend_usd": 5, "outcomes": None},
                {
                    "ad_id": "ad_pending_secondary",
                    "spend_usd": 10,
                    "outcomes": 8,
                    "secondary_numerator": None,
                },
            ],
        )

        plan = allocate_budget(evidence)

        self.assertEqual(
            [allocation.ad_variant_id for allocation in plan.allocations],
            ["ad_good"],
        )

    def test_incompatible_secondary_windows_are_not_pooled(self) -> None:
        evidence = _case_evidence(
            "cost_per_outcome",
            [{"ad_id": "ad_mixed", "spend_usd": 20, "outcomes": 10}],
            budget="50",
        )
        evidence = replace(
            evidence,
            deliveries=evidence.deliveries
            + (
                {
                    "delivery_id": "delivery-second",
                    "ad_id": "ad_mixed",
                    "scope_id": "scope_a",
                    "delivery_date": "2025-12-21",
                    "spend_usd": 10,
                    "evidence_roles": ["case_scope"],
                },
            ),
            outcome_reports=evidence.outcome_reports
            + (
                {
                    "report_id": "outcome-report-second",
                    "delivery_id": "delivery-second",
                    "event": "qualified_event",
                    "stage": "outcome",
                    "count": 5,
                    "reported_on": "2025-12-22",
                    "measurement_definition": None,
                },
            ),
            secondary_reports=evidence.secondary_reports
            + (
                {
                    "report_id": "secondary-report-second",
                    "delivery_id": "delivery-second",
                    "metric": "risk_rate",
                    "numerator": 0,
                    "denominator": 10,
                    "window_days": 3,
                    "reported_on": "2025-12-22",
                },
            ),
        )

        plan = allocate_budget(evidence)

        self.assertEqual(plan.allocations, ())
        self.assertEqual(plan.unallocated_budget_usd, Decimal("50"))

    def test_secondary_failure_excludes_otherwise_best_candidate(self) -> None:
        evidence = _case_evidence(
            "cost_per_outcome",
            [
                {
                    "ad_id": "ad_best_but_fails_limit",
                    "spend_usd": 10,
                    "outcomes": 20,
                    "secondary_numerator": 2,
                },
                {"ad_id": "ad_passes_limit", "spend_usd": 100, "outcomes": 10},
            ],
            budget="25",
        )

        plan = allocate_budget(evidence)

        self.assertEqual(
            [allocation.ad_variant_id for allocation in plan.allocations],
            ["ad_passes_limit"],
        )

    def test_nonpositive_net_value_stays_unspent(self) -> None:
        evidence = _case_evidence(
            "net_value",
            [{"ad_id": "ad_loss", "spend_usd": 100, "outcomes": 1}],
            budget="50",
        )

        plan = allocate_budget(evidence)

        self.assertEqual(plan.allocations, ())
        self.assertEqual(plan.unallocated_budget_usd, Decimal("50"))

    def test_scope_and_ad_caps_reconcile_budget_without_using_capacity_as_usd(
        self,
    ) -> None:
        evidence = _case_evidence(
            "cost_per_outcome",
            [
                {
                    "ad_id": "ad_a",
                    "spend_usd": 10,
                    "outcomes": 10,
                    "scope_id": "scope_a",
                    "scope_cap": Decimal("30"),
                    "ad_cap": Decimal("25"),
                    "remaining_capacity": 1,
                },
                {
                    "ad_id": "ad_b",
                    "spend_usd": 20,
                    "outcomes": 10,
                    "scope_id": "scope_a",
                    "scope_cap": Decimal("30"),
                    "ad_cap": Decimal("50"),
                },
                {
                    "ad_id": "ad_c",
                    "spend_usd": 30,
                    "outcomes": 10,
                    "scope_id": "scope_b",
                    "scope_cap": Decimal("20"),
                    "ad_cap": Decimal("0"),
                    "is_current": False,
                },
            ],
            budget="100",
        )

        plan = allocate_budget(evidence)

        self.assertEqual(
            [
                (allocation.ad_variant_id, allocation.allocation_usd)
                for allocation in plan.allocations
            ],
            [
                ("ad_a", Decimal("25.00")),
                ("ad_b", Decimal("5.00")),
                ("ad_c", Decimal("20.00")),
            ],
        )
        self.assertEqual(plan.unallocated_budget_usd, Decimal("50.00"))
        self.assertEqual(
            sum(
                (allocation.allocation_usd for allocation in plan.allocations),
                start=plan.unallocated_budget_usd,
            ),
            plan.request_budget_usd,
        )
        first = plan.allocations[0]
        first_source_ids = {reference.source_id for reference in first.evidence_refs}
        self.assertIn("case_synthetic", first_source_ids)
        self.assertIn("delivery-ad_a-scope_a", first_source_ids)
        self.assertIn(
            "outcome-report-ad_a",
            first_source_ids,
        )
        self.assertIn(
            "secondary-report-ad_a",
            first_source_ids,
        )
        self.assertIn(
            "ad-limit-ad_a",
            first_source_ids,
        )
        output = plan.to_output_fields()
        self.assertEqual(
            set(output["allocations_json"][0]),
            {"ad_variant_id", "scope", "allocation_usd"},
        )
        self.assertTrue(output["evidence_refs_json"])


if __name__ == "__main__":
    unittest.main()
