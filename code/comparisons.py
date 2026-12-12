"""Reconstruct completed arms from assigned deliveries and source reports available as of the request."""

from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import re

from test_designs import proposed_tests as proposed_tests


def distinct(values):
    return list(dict.fromkeys(values))


def _field_delta(values):
    """Preserve ordered alternatives from the delivered ads, including empty/missing labels."""
    return " → ".join(str(v or "none") for v in distinct(values))


def _arm_total(deliveries, assignments, matched_unique_units):
    """Require compatible settled counts, equal measurement rules and evidence of separate subjects."""
    dimensions = {
        (
            d["ad_variant_id"],
            d["scope_id"],
            d["measurement_definition"],
            d["window_days"],
            d["secondary"]["name"],
        )
        for d in deliveries
    }
    if len(dimensions) != 1 or any(
        d["qualifying_outcomes"] is None or d["secondary"]["status"] != "confirmed" for d in deliveries
    ):
        return None
    for assignment in assignments:
        text = assignment["assignment_method"].lower()
        affirmative = re.search(
            r"\b(?:disjoint|non[- ]overlapping) (?:subjects|participants|batches|cohorts|recipients)\b"
            r"|\bdistinct eligible keys across (?:the )?(?:entire|whole) experiment\b"
            r"|\broster passed deduplication\b",
            text,
        )
        conflicts = re.search(
            r"\b(unknown|unverified|overlap|refill|additional device|expansion|repeat shoppers)\b", text
        )
        assigned_batches = (
            matched_unique_units
            and re.search(r"randomi[sz]ed|at random", text)
            and re.search(r"assigned [^.]+multiple deliveries", text)
        )
        if not (affirmative or assigned_batches) or conflicts:
            return None

    spend = round(sum(d["spend_usd"] for d in deliveries), 2)
    count = sum(d["qualifying_outcomes"] for d in deliveries)
    numerator = sum(d["secondary_numerator"] for d in deliveries)
    denominator = sum(d["secondary_denominator"] for d in deliveries)
    primary = dict(deliveries[0]["primary"])
    if primary["name"] == "cost_per_outcome":
        primary.update(
            value=round(spend / count, 2) if count else None, status="confirmed" if count else "unavailable"
        )
    elif all(d["primary"]["value"] is not None and d["primary"]["status"] == "confirmed" for d in deliveries):
        primary["value"] = round(sum(d["primary"]["value"] for d in deliveries), 2)
    else:
        return None
    secondary = dict(deliveries[0]["secondary"])
    threshold = Decimal(str(secondary["limit"])) * denominator
    secondary.update(
        value=round(100 * numerator / denominator, 2),
        status="confirmed",
        meets_limit=(
            100 * numerator <= threshold if secondary["operator"] == "<=" else 100 * numerator >= threshold
        ),
    )
    return {
        "spend_usd": spend,
        "qualifying_outcomes": count,
        "secondary_numerator": numerator,
        "secondary_denominator": denominator,
        "window_days": deliveries[0]["window_days"],
        "primary": primary,
        "secondary": secondary,
    }


def _finding_line(label, result):
    p, s = result["primary"], result["secondary"]
    spend, count = result["spend_usd"], result["qualifying_outcomes"]
    name = p["name"].replace("_", " ")
    if p["value"] is None:
        readout = f"${spend:g} spent, {count if count is not None else 'unknown'} qualifying outcomes, {name} {p['status']}"
    elif p["name"] == "cost_per_outcome":
        readout = f"${spend:g} / {count} qualifying outcomes = ${p['value']:g} per outcome"
    else:
        units = "$" if p["unit"] == "USD" else ""
        readout = f"${spend:g} spent, {count} qualifying outcomes, {name} {units}{p['value']:g}"
    n, den = result["secondary_numerator"], result["secondary_denominator"]
    label2 = s["name"].replace("_", " ").capitalize()
    verdict = {True: "passes", False: "fails", None: "undetermined"}[s["meets_limit"]]
    if s["value"] is not None:
        rate = (
            f"{n}/{den} = {s['value']:g}% ({s['status']})"
            if n is not None and den is not None
            else f"{s['value']:g}% ({s['status']})"
        )
    elif s.get("best_case_pct") is not None and s.get("worst_case_pct") is not None:
        rate = (
            f"{s['best_case_pct']:g}–{s['worst_case_pct']:g}% across unresolved assignments ({s['status']})"
        )
    else:
        rate = s["status"]
    return (
        f"{label} recorded {readout}. {label2} was {rate}, {verdict} against {s['operator']} {s['limit']:g}%."
    )


def _design_details(results):
    deliveries = [d for arm in results for d in arm["deliveries"]]
    observed = {}
    for key in (
        "copy",
        "cta",
        "media_path",
        "playback_window",
        "audience_language",
        "audience",
        "placement",
        "region",
    ):
        values = distinct(d[key] for d in deliveries)
        if key == "cta" and len({(v or "").strip().casefold() for v in values}) <= 1:
            continue
        if len(values) > 1:
            observed[key] = values
    # Unmeasured windows on text/image-only ads cannot introduce a separate playback contrast.
    if any(not d["media_path"].lower().endswith(".mp4") for d in deliveries):
        observed.pop("playback_window", None)
    return observed


def analyzed_comparisons(evidence, metrics):
    """Return one descriptive readout per comparison with at least two visible assigned arms."""
    request = evidence["request"]
    metric_by_id = {m["delivery_id"]: m for m in metrics}
    outcome_by_id = {r["report_id"]: r for r in evidence["outcome_reports"]}
    secondary_by_id = {r["report_id"]: r for r in evidence["secondary_reports"]}
    scopes = {r["scope_id"]: r for r in evidence["scopes"]}
    ads = {r["ad_id"]: r for r in evidence["ads"]}
    segments = defaultdict(list)
    for seg in evidence.get("video_segment_metrics", []):
        if seg["reported_on"] <= request["as_of"]:
            segments[seg["delivery_id"]].append(seg)
    tests = defaultdict(lambda: defaultdict(list))
    for row in evidence["ab_tests"]:
        if row["reported_on"] <= request["as_of"] and row["delivery_id"] in metric_by_id:
            tests[row["comparison_id"]][row["arm_id"]].append(row)

    comparisons = []
    for test_id, arms in sorted(tests.items()):
        if len(arms) < 2:
            continue
        arm_spends = {
            sum(Decimal(str(metric_by_id[r["delivery_id"]]["spend_usd"])) for r in assignments)
            for assignments in arms.values()
        }
        all_ids = [r["delivery_id"] for assignments in arms.values() for r in assignments]
        unique_unit = re.search(
            r"\bonce (?:per|for each)\b|\bone [^.]{0,85} per (?:eligible )?(?:campaign code|subject|household|workspace|person|user)",
            request["question"],
            re.I,
        )
        matched_unique_units = bool(
            unique_unit and len(arm_spends) == 1 and len(all_ids) == len(set(all_ids))
        )
        findings, arm_results, passing, arm_totals = [], [], [], []
        for arm_id, assignments in sorted(arms.items()):
            deliveries = []
            for assignment in assignments:
                delivery_id = assignment["delivery_id"]
                row = metric_by_id[delivery_id]
                source_ids = row["report_ids"]
                outcome = next(
                    (
                        outcome_by_id[i]
                        for i in source_ids
                        if i in outcome_by_id and outcome_by_id[i]["event"] == request["success_event"]
                    ),
                    {},
                )
                review = next(
                    (
                        secondary_by_id[i]
                        for i in source_ids
                        if i in secondary_by_id
                        and secondary_by_id[i]["metric"] == request["secondary_metric"]
                    ),
                    {},
                )
                scope = scopes[row["scope"]["scope_id"]]
                ad = ads[row["ad_variant_id"]]
                clips = segments[delivery_id]
                window = (
                    (min(c["segment_start_ms"] for c in clips), max(c["segment_end_ms"] for c in clips))
                    if clips
                    else None
                )
                detail = {
                    "delivery_id": delivery_id,
                    "ad_variant_id": row["ad_variant_id"],
                    "scope_id": scope["scope_id"],
                    "spend_usd": row["spend_usd"],
                    "qualifying_outcomes": row["qualifying_outcomes"],
                    "secondary_numerator": row.get("secondary_numerator", review.get("numerator")),
                    "secondary_denominator": row.get("secondary_denominator", review.get("denominator")),
                    "window_days": review.get("window_days"),
                    "measurement_definition": outcome.get("measurement_definition"),
                    "primary": row["primary"],
                    "secondary": row["secondary"],
                    "report_ids": source_ids,
                    "copy": ad["ad_copy"],
                    "cta": ad["cta"],
                    "media_path": ad["media_path"],
                    "playback_window": window,
                    "audience_language": scope["language"],
                    "audience": scope["audience"],
                    "placement": scope["channel"],
                    "region": scope["region"],
                }
                if row["secondary"]["name"] == "seven_day_uninstall_rate":
                    detail["uninstall_numerator"] = detail["secondary_numerator"]
                    detail["uninstall_denominator"] = detail["secondary_denominator"]
                dispatch = evidence.get("placement_clearance", {}).get((scope["scope_id"], ad["ad_id"]), {})
                assets = [
                    a
                    for a in dispatch.get("assets", [])
                    if a.get("description") and (not a.get("delivery_id") or a["delivery_id"] == delivery_id)
                ]
                if "verify the treatment" in assignment["changed_element"].lower() and assets:
                    desc = []
                    for asset in assets:
                        start, end = asset.get("segment_start_ms"), asset.get("segment_end_ms")
                        span = (
                            f" ({start / 1000:g}–{end / 1000:g}s)"
                            if start is not None and end is not None
                            else ""
                        )
                        desc.append(f"{asset['media_path']}{span}: {asset['description']}")
                    detail["observed_creative"] = desc
                    findings.append(f"{arm_id} showed " + " ".join(desc))
                deliveries.append(detail)
                path = ad["media_path"]
                medium = (
                    "text only" if not path else ("video" if Path(path).suffix.lower() == ".mp4" else "image")
                )
                findings.append(
                    _finding_line(
                        f"{arm_id}, {scope['region']} {medium} ({ad['ad_id']}, {delivery_id})", detail
                    )
                )
            result = {
                "arm_id": arm_id,
                "delivery_ids": [d["delivery_id"] for d in deliveries],
                "assignment_methods": distinct(r["assignment_method"] for r in assignments),
                "deliveries": deliveries,
            }
            combined = deliveries[0]
            if len(deliveries) > 1:
                # Randomized assignment and matched spend do not establish cross-batch deduplication.
                combined = _arm_total(deliveries, assignments, False)
                assignment_text = assignments[0]["assignment_method"]
                result["pooling_evidence"] = {
                    "comparison_id": test_id,
                    "assignment_records": [
                        {
                            "arm_id": r["arm_id"],
                            "delivery_id": r["delivery_id"],
                            "reported_on": r["reported_on"],
                            "assignment_method": r["assignment_method"],
                        }
                        for r in assignments
                    ],
                    "report_ids": distinct(i for d in deliveries for i in d["report_ids"]),
                    "matching_total_arm_spend": len(arm_spends) == 1,
                    "qualifying_event": request["success_event"],
                }
                if combined is None:
                    findings.append(
                        f"{arm_id} is shown by delivery. Comparable settled, non-overlapping cohorts are unverified."
                    )
                    scenario = _arm_total(deliveries, assignments, matched_unique_units)
                    if scenario is not None:
                        # A union of counted keys contains at least the largest batch and at most their sum.
                        counts = [d["qualifying_outcomes"] for d in deliveries]
                        numerators = [d["secondary_numerator"] for d in deliveries]
                        denominators = [d["secondary_denominator"] for d in deliveries]
                        low_count, high_count = max(counts), sum(counts)
                        low_pct = 100 * max(numerators) / sum(denominators)
                        high_pct = min(100, 100 * sum(numerators) / max(denominators))
                        limit = scenario["secondary"]["limit"]
                        threshold_safe = (
                            high_pct <= limit
                            if scenario["secondary"]["operator"] == "<="
                            else low_pct >= limit
                        )
                        result["overlap_bounds"] = {
                            "min_distinct_qualifying_outcomes": low_count,
                            "max_distinct_qualifying_outcomes": high_count,
                            "spend_usd": scenario["spend_usd"],
                            "min_cost_per_outcome_usd": round(scenario["spend_usd"] / high_count, 2)
                            if high_count
                            else None,
                            "max_cost_per_outcome_usd": round(scenario["spend_usd"] / low_count, 2)
                            if low_count
                            else None,
                            "secondary_conservative_min_pct": round(low_pct, 2),
                            "secondary_conservative_max_pct": round(high_pct, 2),
                            "worst_case_establishes_limit": threshold_safe,
                        }
                        result["conditional_aggregate"] = {
                            **scenario,
                            "verified": False,
                            "use_for_allocation": False,
                            "assumption": "All qualifying events and secondary-cohort identifiers are disjoint across deliveries.",
                        }
                        findings.append(
                            f"With unknown overlap, {arm_id} supports {low_count} to {high_count} distinct qualifying outcomes "
                            f"on ${scenario['spend_usd']:g}. The upper count is conditional on disjoint identifiers. "
                            f"Conservative bounds on the combined secondary rate span {low_pct:.2f}% to {high_pct:.2f}%. "
                            "Reconcile receipt and reviewed-subject IDs across batches before using that sum to allocate."
                        )
                else:
                    result["pooled"] = combined
                    result["pooling_evidence"]["basis"] = (
                        "The recorded roster identifies distinct subjects or confirms deduplication."
                    )
                    findings.append(f"{arm_id} pooling basis in {test_id}: {assignment_text}")
                    findings.append(_finding_line(f"{arm_id} combined", combined))
            if (
                combined
                and combined["secondary"]["meets_limit"] is True
                and combined["primary"]["status"] == "confirmed"
            ):
                passing.append(arm_id)
            arm_totals.append(combined)
            arm_results.append(result)

        rows = [r for a in arms.values() for r in a]
        varied = distinct(r["changed_element"] for r in rows)
        controls = distinct(r["held_fixed"] for r in rows)
        measured = _design_details(arm_results)
        for key, values in measured.items():
            if key == "playback_window":
                if all(v is not None for v in values):
                    varied.append(
                        "Served video windows in seconds: "
                        + ", ".join(f"{a / 1000:g}–{b / 1000:g}" for a, b in values)
                    )
            elif key in ("copy", "cta", "media_path", "audience_language", "region"):
                varied.append(f"Delivered {key.replace('_', ' ')}: {_field_delta(values)}")
        if len(arm_totals) == 2 and all(arm_totals):
            a, b = arm_totals
            if all(t["qualifying_outcomes"] is not None for t in (a, b)) and a["spend_usd"] == b["spend_usd"]:
                diff = b["qualifying_outcomes"] - a["qualifying_outcomes"]
                findings.append(
                    f"At equal spend, the second listed arm delivered {diff:+d} qualifying outcomes versus the first."
                )
            if all(t["secondary"]["value"] is not None for t in (a, b)):
                change = round(b["secondary"]["value"] - a["secondary"]["value"], 2)
                findings.append(
                    f"The corresponding secondary-rate difference was {change:+g} percentage points."
                )
        elif len(arm_totals) == 2:
            for idx, arm in enumerate(arm_results):
                bounds = arm.get("overlap_bounds")
                other = arm_totals[1 - idx]
                if (
                    bounds
                    and other
                    and bounds["spend_usd"] == other["spend_usd"]
                    and other["qualifying_outcomes"] is not None
                    and bounds["min_distinct_qualifying_outcomes"] > other["qualifying_outcomes"]
                ):
                    findings.append(
                        f"Even with maximum outcome overlap, {arm['arm_id']}'s lower bound "
                        f"of {bounds['min_distinct_qualifying_outcomes']} exceeds "
                        f"{arm_results[1 - idx]['arm_id']}'s {other['qualifying_outcomes']} at equal spend. "
                        "The pooled secondary limit still needs its own check."
                    )

        differences = set(measured) - {"audience_language", "audience", "region", "placement"}
        if "media_path" in differences:
            differences.discard(
                "playback_window"
            )  # Two different assets already constitute a media contrast.
        descriptions = " ".join(varied).lower()
        context_shift = bool(set(measured) & {"audience_language", "audience", "region", "placement"})
        multi = (
            len(differences) > 1
            or (differences and context_shift)
            or re.search(
                r"both .* and |also reports a cta difference|different advertised .* and destination",
                " ".join(r["changed_element"] for r in rows).lower(),
            )
        )
        assignment = " ".join(r["assignment_method"] for r in rows).lower()
        invalid = re.search(
            r"replenish|refill|unlinked roster|repeat shoppers|cannot clear|high.intent|post.assignment|opt.in reminder",
            assignment,
        )
        if invalid:
            findings.append(
                "Assignment or cohort comparability was compromised. The observed arm totals cannot identify the effect of the edit. Randomize disjoint eligible subjects and settle both arms on the same terms before attributing a lift."
            )
        elif multi:
            findings.append(
                "Multiple features changed together. This readout compares the delivered packages and cannot identify a single element's contribution."
            )
        elif len(differences) == 1:
            findings.append(
                f"The catalogued creative contrast was {next(iter(differences)).replace('_', ' ')} within the recorded assignment and controls."
            )
        elif context_shift:
            findings.append(
                "The audience or placement changed. Scope-specific performance supports a market comparison; it does not isolate a creative change."
            )
        if "language" in descriptions or "audience_language" in measured:
            settings = distinct(
                str(d["audience_language"] or "unspecified") for a in arm_results for d in a["deliveries"]
            )
            findings.append(
                "Audience language setting(s): "
                + ", ".join(settings)
                + ". Interpret the delivered copy in those audience settings."
            )
        if passing:
            findings.append(
                "Within this readout "
                + ", ".join(passing)
                + " cleared both metric checks. Confirm eligibility and current inventory before reserving."
            )
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": test_id,
                "arms": sorted(arms),
                "varied": varied,
                "held_fixed": controls,
                "arm_results": arm_results,
                "finding": " ".join(findings),
            }
        )
    return comparisons
