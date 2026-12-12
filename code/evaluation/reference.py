"""Compare an already-produced plan with a published practice answer."""

import json
from collections import Counter, defaultdict
from decimal import Decimal


def decode(row):
    return {
        key: json.loads(value) if key.endswith("_json") and isinstance(value, str) else value
        for key, value in row.items()
    }


def key(row):
    return row["ad_variant_id"], row["scope"]["scope_id"]


def compare_sample(plan, expected_csv_row):
    plan, expected = decode(plan), decode(expected_csv_row)
    diffs = []

    def allocations(rows):
        by_key = defaultdict(Decimal)
        for row in rows:
            by_key[key(row)] += Decimal(str(row["allocation_usd"]))
        return by_key

    actual, target = (allocations(p["allocations_json"]) for p in (plan, expected))
    for placement in sorted(set(actual) | set(target)):
        if actual.get(placement, 0) != target.get(placement, 0):
            diffs.append(
                f"{placement}: allocated {actual.get(placement, 0)}; reference {target.get(placement, 0)}"
            )
    balance_match = Decimal(str(plan["unallocated_budget_usd"])) == Decimal(
        str(expected["unallocated_budget_usd"])
    )
    if not balance_match:
        diffs.append(
            f"unallocated {plan['unallocated_budget_usd']}; reference {expected['unallocated_budget_usd']}"
        )
    metric_rows = defaultdict(list)
    for row in plan["decision_metrics_json"]:
        metric_rows[key(row)].append(row)
    matched = 0
    metric_diffs = []

    def signal(row):
        fields = ("name", "unit", "status", "value")
        return (
            tuple(row["primary"].get(f) for f in fields),
            tuple(row["secondary"].get(f) for f in fields + ("operator", "limit", "meets_limit")),
        )

    def optional_counts_agree(candidate, reference):
        for field in ("spend_usd", "qualifying_outcomes"):
            if field in reference and candidate.get(field) != reference[field]:
                return False
        for field in ("numerator", "denominator", "window_days"):
            if (
                field in reference["secondary"]
                and candidate["secondary"].get(field, candidate.get("secondary_" + field))
                != reference["secondary"][field]
            ):
                return False
        return True

    for row in expected["decision_metrics_json"]:
        candidates = metric_rows[key(row)]
        signal_match = next(
            (
                candidate
                for candidate in candidates
                if signal(candidate) == signal(row) and optional_counts_agree(candidate, row)
            ),
            None,
        )
        if signal_match is not None:
            matched += 1
            candidates.remove(signal_match)
        else:
            target_pair = signal(row)
            actual_pairs = [signal(c) for c in candidates]
            metric_diffs.append(
                f"{key(row)}: expected primary / guardrail {target_pair}; observed {actual_pairs}"
            )
    extra = sum(map(len, metric_rows.values()))
    ref_creatives, actual_creatives = (p["creative_recommendations_json"] for p in (expected, plan))

    def comp_key(c):
        return (
            c.get("status"),
            c.get("comparison_id"),
            tuple(sorted(c["arms"])) if c.get("status") == "analyzed" else (),
        )

    ref_tests, actual_tests = (p["comparisons_json"] for p in (expected, plan))
    tests_match = Counter(map(comp_key, ref_tests)) == Counter(map(comp_key, actual_tests))
    feasibility_diffs = []
    ref_pr = [c for c in ref_tests if c.get("status") == "proposed"]
    test_fields = ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")
    for ref in ref_pr:
        fields = {k: ref[k] for k in test_fields if k in ref}
        if fields and not any(
            all(c.get(k) == v for k, v in fields.items())
            for c in actual_tests
            if c.get("status") == "proposed"
        ):
            feasibility_diffs.append(f"No proposal matched reference feasibility {fields}")
    ref_ids, actual_ids = ({r["source_id"] for r in p["evidence_refs_json"]} for p in (expected, plan))
    creatives_match = Counter(r.get("ad_variant_id") for r in ref_creatives) == Counter(
        r.get("ad_variant_id") for r in actual_creatives
    )
    rationale_exact = plan["rationale"].strip() == expected["rationale"].strip()
    return {
        "case_id": plan["case_id"],
        "case_id_exact": plan["case_id"] == expected["case_id"],
        "allocation_exact": actual == target,
        "balance_exact": balance_match,
        "allocation_and_balance_exact": actual == target and balance_match,
        "allocation_differences": diffs,
        "reference_metric_rows": len(expected["decision_metrics_json"]),
        "matched_metric_rows": matched,
        "extra_or_different_metric_rows": extra,
        "metrics_exact": not metric_diffs and not extra,
        "reference_metrics_matched": not metric_diffs,
        "metric_differences": metric_diffs,
        "creative_ad_ids_match": creatives_match,
        "creative_text_exact": actual_creatives == ref_creatives,
        "comparison_design_ids_and_arm_coverage_match": tests_match,
        "comparison_text_exact": actual_tests == ref_tests,
        "test_feasibility_differences": feasibility_diffs,
        "reference_citations": len(ref_ids),
        "matched_citations": len(ref_ids & actual_ids),
        "missing_reference_citations": sorted(ref_ids - actual_ids),
        "additional_citations": sorted(actual_ids - ref_ids),
        "rationale_exact": rationale_exact,
        "rationale_and_creative_note": "Different prose or citation selections can support the same decision; these fields require semantic review.",
    }
