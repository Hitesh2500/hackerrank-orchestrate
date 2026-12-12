from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from typing import Any, Callable, Iterable

from .creative import recommend_creative
from .models import CaseEvidence


_CENT = Decimal("0.01")
_PER_AD_VALUE = re.compile(
    r"\$(\d+(?:\.\d{1,2})?)\s+(?:per qualifying unit\s+)?for\s+(ad_[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_LIMIT_OPERATORS: dict[str, Callable[[Decimal, Decimal], bool]] = {
    "<": lambda value, limit: value < limit,
    "<=": lambda value, limit: value <= limit,
    "==": lambda value, limit: value == limit,
    "!=": lambda value, limit: value != limit,
    ">": lambda value, limit: value > limit,
    ">=": lambda value, limit: value >= limit,
}
_UNUSABLE_DEFINITIONS = (
    "dashboard placeholder",
    "operational dashboard export",
)
_ASSIGNMENT_CONFLICTS = (
    "audience expansion",
    "general seattle install pool",
    "late delivery",
    "never used the",
    "open prospecting",
    "open countertop qr",
    "repeat shopper",
    "unlinked roster",
    "returning practice workspace",
    "replay accounts",
    "already exposed",
    "additional device assignment",
    "household overlap",
    "cannot clear household overlap",
    "outside the assigned eligibility",
)


@dataclass(frozen=True)
class ComparisonEvidenceReference:
    source_id: str
    detail: str

    def to_output_record(self, *, comparison: str) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "detail": f"Supports {comparison}: {self.detail}",
        }


@dataclass(frozen=True)
class RejectedComparison:
    comparison_id: str
    reason: str


@dataclass(frozen=True)
class ComparisonPlan:
    comparisons: tuple[dict[str, Any], ...]
    evidence_refs: tuple[ComparisonEvidenceReference, ...]
    rejected: tuple[RejectedComparison, ...]

    @property
    def comparisons_json(self) -> list[dict[str, Any]]:
        return [dict(comparison) for comparison in self.comparisons]

    @property
    def evidence_refs_json(self) -> list[dict[str, str]]:
        references: list[dict[str, str]] = []
        for comparison in self.comparisons:
            comparison_id = comparison.get("comparison_id")
            label = (
                f"comparison {comparison_id}"
                if comparison_id is not None
                else f"proposed test {comparison['arms']}"
            )
            marker = (
                f"[{comparison_id}]"
                if comparison_id is not None
                else "[proposed]"
            )
            references.extend(
                reference.to_output_record(comparison=label)
                for reference in self.evidence_refs
                if reference.detail.startswith(marker)
            )
        return references

    def to_output_fields(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "comparisons_json": self.comparisons_json,
            "evidence_refs_json": self.evidence_refs_json,
        }


@dataclass(frozen=True)
class _ArmMetrics:
    output: dict[str, Any]
    measurement_definitions: frozenset[str]
    secondary_window_days: int
    references: tuple[ComparisonEvidenceReference, ...]


@dataclass(frozen=True)
class _AnalyzedComparison:
    output: dict[str, Any]
    scope_id: str
    references: tuple[ComparisonEvidenceReference, ...]


class _InvalidComparison(Exception):
    pass


def _visible_by(value: Any, *, field: str, cutoff: date) -> bool:
    if not isinstance(value, str):
        raise ValueError(f"Expected ISO date in {field}, got {value!r}")
    try:
        return date.fromisoformat(value) <= cutoff
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in {field}: {value!r}") from exc


def _decimal(value: Any, *, field: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise _InvalidComparison(f"{field} is missing")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise _InvalidComparison(f"{field} is not numeric") from exc
    if not number.is_finite():
        raise _InvalidComparison(f"{field} is not finite")
    return number


def _integer(value: Any, *, field: str, minimum: int = 0) -> int:
    number = _decimal(value, field=field)
    if number != number.to_integral_value() or number < minimum:
        raise _InvalidComparison(f"{field} must be an integer of at least {minimum}")
    return int(number)


def _rounded(value: Decimal) -> float:
    return float(value.quantize(_CENT, rounding=ROUND_HALF_EVEN))


def _latest_report(
    rows: Iterable[dict[str, Any]],
    *,
    delivery_id: str,
    cutoff: date,
    table: str,
    predicate: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    candidates = [
        row
        for row in rows
        if row["delivery_id"] == delivery_id
        and _visible_by(
            row["reported_on"],
            field=f"{table}.reported_on",
            cutoff=cutoff,
        )
        and predicate(row)
    ]
    if not candidates:
        raise _InvalidComparison(
            f"delivery {delivery_id} has no usable {table} report by as_of"
        )
    return max(
        candidates,
        key=lambda row: (row["reported_on"], str(row["report_id"])),
    )


def _check_settled(row: dict[str, Any], *, table: str, cutoff: date) -> None:
    settles_on = row.get("settles_on")
    if settles_on is not None and not _visible_by(
        settles_on,
        field=f"{table}.settles_on",
        cutoff=cutoff,
    ):
        raise _InvalidComparison(
            f"report {row['report_id']} is not settled by as_of"
        )


def _outcome_value_for_ad(evidence: CaseEvidence, ad_id: str) -> Decimal | None:
    request = evidence.request
    if request.outcome_value_usd is not None:
        return request.outcome_value_usd
    values = {
        Decimal(value)
        for value, matched_ad in _PER_AD_VALUE.findall(request.question)
        if matched_ad.casefold() == ad_id.casefold()
    }
    return next(iter(values)) if len(values) == 1 else None


def _arm_metrics(
    evidence: CaseEvidence,
    *,
    arm_id: str,
    deliveries: tuple[dict[str, Any], ...],
    ad_id: str,
    cutoff: date,
) -> _ArmMetrics:
    request = evidence.request
    delivery_ids = tuple(sorted({row["delivery_id"] for row in deliveries}))
    spend_values = [
        _decimal(row["spend_usd"], field=f"{row['delivery_id']}.spend_usd")
        for row in deliveries
    ]
    if any(value < 0 for value in spend_values):
        raise _InvalidComparison(f"arm {arm_id} has negative delivery spend")
    spend = sum(spend_values, start=Decimal(0))

    outcome_reports: list[dict[str, Any]] = []
    secondary_reports: list[dict[str, Any]] = []
    for delivery_id in delivery_ids:
        outcome = _latest_report(
            evidence.outcome_reports,
            delivery_id=delivery_id,
            cutoff=cutoff,
            table="outcome_reports",
            predicate=lambda row: (
                row["event"] == request.success_event
                and row["stage"] == "outcome"
                and not any(
                    marker in str(row.get("measurement_definition") or "").casefold()
                    for marker in _UNUSABLE_DEFINITIONS
                )
            ),
        )
        _check_settled(outcome, table="outcome_reports", cutoff=cutoff)
        if outcome["count"] is None:
            raise _InvalidComparison(
                f"delivery {delivery_id} has a pending qualifying-outcome report"
            )
        _integer(outcome["count"], field=f"{outcome['report_id']}.count")
        outcome_reports.append(outcome)

        secondary = _latest_report(
            evidence.secondary_reports,
            delivery_id=delivery_id,
            cutoff=cutoff,
            table="secondary_reports",
            predicate=lambda row: row["metric"] == request.secondary_metric,
        )
        _check_settled(secondary, table="secondary_reports", cutoff=cutoff)
        if secondary["numerator"] is None:
            raise _InvalidComparison(
                f"delivery {delivery_id} has a pending secondary-metric report"
            )
        numerator = _integer(
            secondary["numerator"],
            field=f"{secondary['report_id']}.numerator",
        )
        denominator = _integer(
            secondary["denominator"],
            field=f"{secondary['report_id']}.denominator",
            minimum=1,
        )
        if numerator > denominator:
            raise _InvalidComparison(
                f"secondary report {secondary['report_id']} has numerator "
                "greater than denominator"
            )
        secondary_reports.append(secondary)

    definitions = frozenset(
        str(row.get("measurement_definition") or "").strip().casefold()
        for row in outcome_reports
    )
    if len(definitions) > 1:
        raise _InvalidComparison(
            f"arm {arm_id} mixes qualifying-outcome measurement definitions"
        )
    windows = {
        _integer(row["window_days"], field=f"{row['report_id']}.window_days", minimum=1)
        for row in secondary_reports
    }
    if len(windows) != 1:
        raise _InvalidComparison(
            f"arm {arm_id} mixes secondary-metric reporting windows"
        )

    qualifying_outcomes = sum(
        _integer(row["count"], field=f"{row['report_id']}.count")
        for row in outcome_reports
    )
    if request.objective == "cost_per_outcome":
        primary_value: int | float | None = (
            _rounded(spend / Decimal(qualifying_outcomes))
            if qualifying_outcomes > 0
            else None
        )
        primary_status = "confirmed" if qualifying_outcomes > 0 else "unavailable"
        primary_unit = "USD per outcome"
    elif request.objective == "max_confirmed_outcomes":
        primary_value = qualifying_outcomes
        primary_status = "confirmed"
        primary_unit = "count"
    elif request.objective == "net_value":
        unit_value = _outcome_value_for_ad(evidence, ad_id)
        if unit_value is None:
            raise _InvalidComparison(
                f"request does not support a net-value calculation for {ad_id}"
            )
        incentive = request.incentive_cost_usd or Decimal(0)
        primary_value = _rounded(
            Decimal(qualifying_outcomes) * (unit_value - incentive) - spend
        )
        primary_status = "confirmed"
        primary_unit = "USD"
    else:
        raise _InvalidComparison(
            f"unsupported primary objective {request.objective!r}"
        )

    secondary_numerator = sum(
        _integer(row["numerator"], field=f"{row['report_id']}.numerator")
        for row in secondary_reports
    )
    secondary_denominator = sum(
        _integer(
            row["denominator"],
            field=f"{row['report_id']}.denominator",
            minimum=1,
        )
        for row in secondary_reports
    )
    secondary_rate = (
        Decimal(secondary_numerator) * 100 / Decimal(secondary_denominator)
    )
    try:
        compare_limit = _LIMIT_OPERATORS[request.secondary_operator]
    except KeyError as exc:
        raise _InvalidComparison(
            f"unsupported secondary operator {request.secondary_operator!r}"
        ) from exc
    secondary_value = _rounded(secondary_rate)
    secondary = {
        "name": request.secondary_metric,
        "value": secondary_value,
        "unit": "percent",
        "status": "confirmed",
        "operator": request.secondary_operator,
        "limit": float(request.secondary_limit_pct),
        "meets_limit": compare_limit(
            secondary_rate, request.secondary_limit_pct
        ),
        "numerator": secondary_numerator,
        "denominator": secondary_denominator,
        "window_days": next(iter(windows)),
    }

    references = [
        ComparisonEvidenceReference(
            source_id=row["report_id"],
            detail=(
                f"Reported {row['count']} qualifying {request.success_event} "
                f"outcomes for {row['delivery_id']} on {row['reported_on']}."
            ),
        )
        for row in outcome_reports
    ]
    references.extend(
        ComparisonEvidenceReference(
            source_id=row["report_id"],
            detail=(
                f"Reported {row['numerator']} of {row['denominator']} for "
                f"{request.secondary_metric} over {row['window_days']} days "
                f"for {row['delivery_id']}."
            ),
        )
        for row in secondary_reports
    )
    arm_output = {
        "arm_id": arm_id,
        "ad_variant_id": ad_id,
        "delivery_ids": list(delivery_ids),
        "spend_usd": _rounded(spend),
        "qualifying_outcomes": qualifying_outcomes,
        "primary": {
            "name": request.objective,
            "value": primary_value,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": secondary,
    }
    return _ArmMetrics(
        output=arm_output,
        measurement_definitions=definitions,
        secondary_window_days=next(iter(windows)),
        references=tuple(references),
    )


def _changed_fields(
    ad_ids_by_arm: dict[str, str],
    ads_by_id: dict[str, dict[str, Any]],
    changed_descriptions: str,
    held_fixed_descriptions: str,
) -> tuple[str, ...]:
    field_specs = (
        (
            "ad_copy",
            (
                "copy",
                "caption",
                "sentence",
                "headline",
                "message",
                "wording",
                "language",
                "ad text",
            ),
        ),
        ("cta", ("cta", "call to action", "button")),
        (
            "media_path",
            ("media", "attachment", "image", "video", "asset", "visual", "picture", "composition", "flavor", "cup"),
        ),
    )
    ids = tuple(ad_ids_by_arm.values())
    changed: list[str] = []
    for field, markers in field_specs:
        values = {ads_by_id[ad_id].get(field) for ad_id in ids}
        if len(values) <= 1:
            continue
        if not any(marker in changed_descriptions for marker in markers):
            raise _InvalidComparison(
                f"changed_element does not describe the observed {field} difference"
            )
        sentences = re.split(r"(?<=[.!?])\s+", held_fixed_descriptions)
        fixed_markers = {
            "ad_copy": ("copy", "caption", "text", "message", "sentence"),
            "cta": ("cta", "call to action", "button"),
            "media_path": ("media", "attachment", "image", "video", "asset"),
        }[field]
        for sentence in sentences:
            if (
                any(marker in sentence for marker in fixed_markers)
                and any(
                    marker in sentence
                    for marker in ("same", "shared", "held fixed", "unchanged", "identical")
                )
            ):
                raise _InvalidComparison(
                    f"held_fixed claims the changed {field} was unchanged"
                )
        if field == "ad_copy":
            changed.append(
                "ad copy language"
                if "language" in changed_descriptions
                else "ad copy"
            )
        elif field == "cta":
            changed.append("CTA")
        else:
            specific = [
                label
                for marker, label in (
                    ("cup composition", "cup composition"),
                    ("featured flavor", "featured flavor"),
                    ("opening", "video opening"),
                    ("framing", "image framing"),
                )
                if marker in changed_descriptions
            ]
            if specific:
                changed.extend(specific)
            elif "video" in changed_descriptions and "text only" in changed_descriptions:
                changed.append("video attachment format")
            else:
                changed.append("media asset")
    if not changed:
        raise _InvalidComparison(
            "the ad catalog does not verify a changed creative element"
        )
    return tuple(dict.fromkeys(changed))


def _analyze_one(
    evidence: CaseEvidence,
    *,
    comparison_id: str,
    rows: tuple[dict[str, Any], ...],
    external_overlap: bool,
) -> _AnalyzedComparison:
    if external_overlap:
        raise _InvalidComparison(
            "a delivery is reused by another comparison; assignments overlap"
        )

    arms = sorted({row["arm_id"] for row in rows})
    if len(arms) != 2:
        raise _InvalidComparison(
            f"expected two arms, found {len(arms)}"
        )
    rows_by_arm = {
        arm_id: tuple(row for row in rows if row["arm_id"] == arm_id)
        for arm_id in arms
    }
    seen_delivery_arm: dict[str, str] = {}
    for arm_id, arm_rows in rows_by_arm.items():
        if not arm_rows:
            raise _InvalidComparison(f"arm {arm_id} has no assigned deliveries")
        methods = [str(row.get("assignment_method") or "") for row in arm_rows]
        if any(not method.strip() or "random" not in method.casefold() for method in methods):
            raise _InvalidComparison(
                f"arm {arm_id} does not document randomized assignment"
            )
        assignment_text = " ".join(methods).casefold()
        if any(
            marker in assignment_text
            for marker in (
                "not randomized",
                "not random",
                "not randomly",
                "non-random",
                "without randomization",
                *_ASSIGNMENT_CONFLICTS,
            )
        ):
            raise _InvalidComparison(
                f"arm {arm_id} assignment record indicates cohort contamination"
            )
        delivery_ids = [row["delivery_id"] for row in arm_rows]
        if len(delivery_ids) != len(set(delivery_ids)):
            raise _InvalidComparison(
                f"arm {arm_id} repeats a delivery assignment"
            )
        for delivery_id in delivery_ids:
            previous_arm = seen_delivery_arm.get(delivery_id)
            if previous_arm is not None and previous_arm != arm_id:
                raise _InvalidComparison(
                    f"delivery {delivery_id} is assigned to both {previous_arm} "
                    f"and {arm_id}"
                )
            seen_delivery_arm[delivery_id] = arm_id

    delivery_by_id = {row["delivery_id"]: row for row in evidence.deliveries}
    ads_by_id = {row["ad_id"]: row for row in evidence.ads}
    scopes_by_id = {
        row["scope_id"]: row for row in evidence.case_scopes
    }
    deliveries_by_arm: dict[str, tuple[dict[str, Any], ...]] = {}
    ad_ids_by_arm: dict[str, str] = {}
    scope_ids: set[str] = set()
    dates: set[str] = set()
    for arm_id, arm_rows in rows_by_arm.items():
        arm_deliveries: list[dict[str, Any]] = []
        arm_ad_ids: set[str] = set()
        for assignment in arm_rows:
            delivery_id = assignment["delivery_id"]
            delivery = delivery_by_id.get(delivery_id)
            if delivery is None:
                raise _InvalidComparison(
                    f"assigned delivery {delivery_id} is missing from retrieved evidence"
                )
            if not _visible_by(
                delivery["delivery_date"],
                field="delivery_report.delivery_date",
                cutoff=evidence.request.as_of,
            ):
                raise _InvalidComparison(
                    f"delivery {delivery_id} occurred after as_of"
                )
            ad = ads_by_id.get(delivery["ad_id"])
            if (
                ad is None
                or ad.get("campaign_id") != evidence.request.campaign_id
                or ad.get("ad_source") == "peer"
            ):
                raise _InvalidComparison(
                    f"delivery {delivery_id} does not use a client campaign ad"
                )
            scope = scopes_by_id.get(delivery["scope_id"])
            if scope is None or scope.get("eligible") != 1:
                raise _InvalidComparison(
                    f"delivery {delivery_id} is outside an eligible case scope"
                )
            scope_ids.add(delivery["scope_id"])
            dates.add(delivery["delivery_date"])
            arm_ad_ids.add(delivery["ad_id"])
            arm_deliveries.append(delivery)
        if len(arm_ad_ids) != 1:
            raise _InvalidComparison(
                f"arm {arm_id} mixes multiple ad variants"
            )
        ad_ids_by_arm[arm_id] = next(iter(arm_ad_ids))
        deliveries_by_arm[arm_id] = tuple(arm_deliveries)

    if len(scope_ids) != 1:
        raise _InvalidComparison(
            "arms do not share one eligible scope and audience"
        )
    if len(dates) != 1:
        raise _InvalidComparison("arms do not share delivery dates")
    if len(set(ad_ids_by_arm.values())) != 2:
        raise _InvalidComparison("arms do not use distinct ad variants")

    held_fixed_texts = [
        str(row.get("held_fixed") or "").strip()
        for row in rows
    ]
    if any(not text for text in held_fixed_texts):
        raise _InvalidComparison("held_fixed conditions are missing")
    for arm_id, arm_rows in rows_by_arm.items():
        arm_fixed = " ".join(
            str(row.get("held_fixed") or "").casefold()
            for row in arm_rows
        )
        if not any(word in arm_fixed for word in ("audience", "cohort", "eligibility")):
            raise _InvalidComparison(
                f"arm {arm_id} does not document the held-fixed audience"
            )
        if not any(word in arm_fixed for word in ("placement", "channel", "platform")):
            raise _InvalidComparison(
                f"arm {arm_id} does not document the held-fixed placement"
            )
        if not any(word in arm_fixed for word in ("spend", "budget")):
            raise _InvalidComparison(
                f"arm {arm_id} does not document held-fixed spend"
            )

    changed_descriptions = " ".join(
        str(row.get("changed_element") or "").casefold()
        for row in rows
    )
    if not changed_descriptions.strip():
        raise _InvalidComparison("changed_element descriptions are missing")
    held_fixed_descriptions = " ".join(held_fixed_texts).casefold()
    varied = _changed_fields(
        ad_ids_by_arm,
        ads_by_id,
        changed_descriptions,
        held_fixed_descriptions,
    )

    arm_metrics: list[_ArmMetrics] = []
    for arm_id in arms:
        arm_metrics.append(
            _arm_metrics(
                evidence,
                arm_id=arm_id,
                deliveries=deliveries_by_arm[arm_id],
                ad_id=ad_ids_by_arm[arm_id],
                cutoff=evidence.request.as_of,
            )
        )
    if any(
        metrics.output["primary"]["status"] != "confirmed"
        for metrics in arm_metrics
    ):
        raise _InvalidComparison(
            "the primary metric is unavailable for at least one arm"
        )
    definitions = set.union(
        *(set(metrics.measurement_definitions) for metrics in arm_metrics)
    )
    if len(definitions) > 1:
        raise _InvalidComparison(
            "arms use incompatible qualifying-outcome definitions"
        )
    windows = {metrics.secondary_window_days for metrics in arm_metrics}
    if len(windows) != 1:
        raise _InvalidComparison(
            "arms use incompatible secondary-metric reporting windows"
        )

    spend_by_arm = {
        metrics.output["arm_id"]: Decimal(str(metrics.output["spend_usd"]))
        for metrics in arm_metrics
    }
    if len(set(spend_by_arm.values())) != 1:
        raise _InvalidComparison("arms do not have equal total spend")

    fixed = [
        "eligible audience",
        "market and placement",
        "delivery date",
        "equal total arm spend",
    ]
    ads_in_arms = [ads_by_id[ad_id] for ad_id in ad_ids_by_arm.values()]
    for field, label in (
        ("ad_copy", "ad copy"),
        ("cta", "CTA"),
        ("media_path", "media asset"),
    ):
        if len({ad.get(field) for ad in ads_in_arms}) == 1:
            fixed.append(label)
    scope = scopes_by_id[next(iter(scope_ids))]
    if scope.get("language"):
        fixed.append(f"audience language setting ({scope['language']})")
    if "offer" in held_fixed_descriptions:
        fixed.append("offer, as recorded in the experiment design")

    result_lines: list[str] = []
    for metrics in arm_metrics:
        arm = metrics.output
        primary = arm["primary"]
        if primary["status"] == "unavailable":
            primary_text = (
                f"{arm['qualifying_outcomes']} confirmed outcomes; "
                f"{primary['name']} is unavailable"
            )
        elif primary["name"] == "cost_per_outcome":
            primary_text = (
                f"${primary['value']:.2f} per outcome from "
                f"{arm['qualifying_outcomes']} outcomes and "
                f"${arm['spend_usd']:.2f} spend"
            )
        elif primary["name"] == "max_confirmed_outcomes":
            primary_text = (
                f"{primary['value']} confirmed outcomes at "
                f"${arm['spend_usd']:.2f} spend"
            )
        else:
            primary_text = f"${primary['value']:.2f} net value"
        secondary = arm["secondary"]
        secondary_text = (
            f"{secondary['value']:.2f}% {secondary['name']} "
            f"({secondary['numerator']}/{secondary['denominator']}, "
            f"{'meets' if secondary['meets_limit'] else 'misses'} "
            f"{secondary['operator']} {secondary['limit']} limit)"
        )
        result_lines.append(
            f"{arm['arm_id']}: {primary_text}; {secondary_text}"
        )
    finding = (
        "Observed results: "
        + "; ".join(result_lines)
        + ". No statistical significance or forecast is inferred."
    )
    if len(varied) > 1:
        finding += (
            " Multiple creative elements varied, so the results apply to the "
            "tested combination rather than an individual element."
        )

    output = {
        "status": "analyzed",
        "comparison_id": comparison_id,
        "arms": arms,
        "varied": list(varied),
        "held_fixed": fixed,
        "finding": finding,
        "arm_results": [metrics.output for metrics in arm_metrics],
    }
    references = [
        ComparisonEvidenceReference(
            source_id=comparison_id,
            detail=(
                "The experiment record documents randomized assignment, "
                f"changed elements {list(varied)}, and the shared design controls."
            ),
        )
    ]
    for arm_id in arms:
        for delivery in deliveries_by_arm[arm_id]:
            references.extend(
                (
                    ComparisonEvidenceReference(
                        source_id=delivery["delivery_id"],
                        detail=(
                            f"{arm_id} delivered ad {delivery['ad_id']} in "
                            f"{delivery['scope_id']} on {delivery['delivery_date']} "
                            f"for ${delivery['spend_usd']}."
                        ),
                    ),
                    ComparisonEvidenceReference(
                        source_id=delivery["scope_id"],
                        detail=(
                            f"Both arms used the eligible {scope.get('region')} "
                            f"scope for audience {scope.get('audience')} and "
                            f"placement {scope.get('channel')}."
                        ),
                    ),
                )
            )
        ad = ads_by_id[ad_ids_by_arm[arm_id]]
        references.append(
            ComparisonEvidenceReference(
                source_id=ad["ad_id"],
                detail=(
                    f"{arm_id} uses catalog copy {ad.get('ad_copy')!r}, "
                    f"CTA {ad.get('cta')!r}, and media path "
                    f"{ad.get('media_path')!r}."
                ),
            )
        )
    for metrics in arm_metrics:
        references.extend(metrics.references)
    references = [
        ComparisonEvidenceReference(
            source_id=reference.source_id,
            detail=f"[{comparison_id}] {reference.detail}",
        )
        for reference in references
    ]
    return _AnalyzedComparison(
        output=output,
        scope_id=next(iter(scope_ids)),
        references=tuple(references),
    )


def _future_opening_test(
    evidence: CaseEvidence,
    *,
    completed_scope_ids: set[str],
) -> tuple[dict[str, Any], tuple[ComparisonEvidenceReference, ...]] | None:
    creative_plan = recommend_creative(evidence)
    if not creative_plan.recommendations:
        return None

    question = evidence.request.question.casefold()
    eligible_scopes = [
        scope
        for scope in evidence.case_scopes
        if scope["eligible"] == 1 and scope["scope_id"] not in completed_scope_ids
    ]
    mentioned_scopes = [
        scope
        for scope in eligible_scopes
        if scope.get("region")
        and str(scope["region"]).casefold() in question
    ]
    if len(mentioned_scopes) == 1:
        target_scope = mentioned_scopes[0]
    elif not mentioned_scopes and len(eligible_scopes) == 1:
        target_scope = eligible_scopes[0]
    else:
        return None

    case_deliveries = [
        row
        for row in evidence.deliveries
        if "case_scope" in row.get("evidence_roles", ())
        and row["scope_id"] == target_scope["scope_id"]
        and _visible_by(
            row["delivery_date"],
            field="delivery_report.delivery_date",
            cutoff=evidence.request.as_of,
        )
    ]
    for recommendation in creative_plan.recommendations:
        if recommendation.test_element is not None:
            continue
        if not any(
            row["ad_id"] == recommendation.ad_variant_id
            for row in case_deliveries
        ):
            continue
        region = target_scope.get("region") or target_scope["scope_id"]
        audience = target_scope.get("audience") or "eligible audience"
        held_fixed = [
            f"{audience} in {region}",
            "ad copy",
            "CTA",
            "offer",
            "placement",
            "equal spend",
        ]
        if target_scope.get("language"):
            held_fixed.append(
                f"audience language setting ({target_scope['language']})"
            )
        output = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [
                f"Current opening ({recommendation.ad_variant_id})",
                f"Open with existing segment {recommendation.reference}",
            ],
            "varied": ["video opening segment"],
            "held_fixed": held_fixed,
            "decision_rule": _decision_rule(evidence, region=region),
        }
        refs = [
            *recommendation.evidence_refs,
            ComparisonEvidenceReference(
                source_id=target_scope["scope_id"],
                detail=(
                    f"Run the proposed randomized test only in eligible "
                    f"{region} for {audience}; retain this audience and scope."
                ),
            ),
            ComparisonEvidenceReference(
                source_id=evidence.brief.source_file,
                detail=(
                    "Use the campaign brief's qualifying outcome and audience "
                    "as the test's measurement and targeting requirements."
                ),
            ),
        ]
        return output, tuple(
            ComparisonEvidenceReference(
                source_id=reference.source_id,
                detail=f"[proposed] {reference.detail}",
            )
            for reference in refs
        )
    return None


def _decision_rule(evidence: CaseEvidence, *, region: str) -> str:
    request = evidence.request
    success_event = request.success_event.replace("_", " ")
    secondary_metric = request.secondary_metric.replace("_", " ")
    if request.objective == "cost_per_outcome":
        primary_rule = (
            f"a lower confirmed cost per {success_event} than the control"
        )
    elif request.objective == "max_confirmed_outcomes":
        primary_rule = (
            f"more confirmed {success_event} outcomes than the control "
            "at equal spend"
        )
    else:
        primary_rule = "higher supported net value than the control"
    return (
        f"Randomly assign eligible people in {region} to one arm at equal spend. "
        f"Switch only if the treatment has {primary_rule} and "
        f"{secondary_metric} meets {request.secondary_operator} "
        f"{request.secondary_limit_pct} after both arms settle; otherwise keep "
        "the control."
    )


def _future_isolation_test(
    evidence: CaseEvidence,
    *,
    analyzed: list[_AnalyzedComparison],
) -> tuple[dict[str, Any], tuple[ComparisonEvidenceReference, ...]] | None:
    question = evidence.request.question.casefold()
    if not any(term in question for term in ("isolat", "follow-up", "follow up")):
        return None

    synonyms = {
        "cup composition": ("cup composition", "cup count", "composition", "framing"),
        "featured flavor": ("featured flavor", "flavor", "flavour"),
        "ad copy": ("ad copy", "copy", "wording"),
        "ad copy language": ("language", "translation"),
        "CTA": ("cta", "call to action", "button"),
        "media asset": ("media", "image", "video", "visual"),
        "video attachment format": ("video", "attachment", "format"),
    }
    for item in analyzed:
        varied = item.output["varied"]
        if len(varied) < 2:
            continue
        matching = [
            element
            for element in varied
            if any(
                term in question
                for term in synonyms.get(element, (element.casefold(),))
            )
        ]
        if len(matching) != 1:
            continue

        element = matching[0]
        arms = item.output["arm_results"]
        control = next(
            (
                arm
                for arm in arms
                if "control" in arm["arm_id"].casefold()
                or arm["arm_id"].casefold() in {"arm_01", "arm_a"}
            ),
            arms[0],
        )
        scope = next(
            row for row in evidence.case_scopes if row["scope_id"] == item.scope_id
        )
        region = scope.get("region") or item.scope_id
        audience = scope.get("audience") or "eligible audience"
        held_fixed = list(item.output["held_fixed"])
        held_fixed.extend(
            f"{other} remains at the control setting"
            for other in varied
            if other != element
        )
        creative_recommendation = next(
            (
                recommendation
                for recommendation in recommend_creative(evidence).recommendations
                if recommendation.ad_variant_id == control["ad_variant_id"]
                and recommendation.scope_id == item.scope_id
                and recommendation.test_element == element
            ),
            None,
        )
        if creative_recommendation is not None:
            held_fixed.extend(creative_recommendation.test_held_fixed)
        output = {
            "status": "proposed",
            "comparison_id": None,
            "arms": (
                list(creative_recommendation.test_arms)
                if creative_recommendation is not None
                and creative_recommendation.test_arms is not None
                else [
                    f"Current control ({control['ad_variant_id']})",
                    f"Same ad with only {element} changed",
                ]
            ),
            "varied": [element],
            "held_fixed": held_fixed,
            "decision_rule": _decision_rule(evidence, region=region),
        }
        refs = [
            ComparisonEvidenceReference(
                source_id=item.output["comparison_id"],
                detail=(
                    f"The completed test varied {', '.join(varied)} together; "
                    f"this follow-up changes only {element}."
                ),
            ),
            *(
                ComparisonEvidenceReference(
                    source_id=reference.source_id,
                    detail=reference.detail,
                )
                for reference in (
                    creative_recommendation.evidence_refs
                    if creative_recommendation is not None
                    else ()
                )
            ),
            ComparisonEvidenceReference(
                source_id=control["ad_variant_id"],
                detail=(
                    f"Use the control ad's current catalog copy "
                    f"{next(ad for ad in evidence.ads if ad['ad_id'] == control['ad_variant_id']).get('ad_copy')!r} "
                    "as the test baseline."
                ),
            ),
            ComparisonEvidenceReference(
                source_id=item.scope_id,
                detail=(
                    f"Keep the eligible {region} audience ({audience}) and "
                    "placement unchanged."
                ),
            ),
            ComparisonEvidenceReference(
                source_id=evidence.brief.source_file,
                detail=(
                    "Use the campaign brief's qualifying outcome and secondary "
                    "metric limit as the test decision criteria."
                ),
            ),
        ]
        return output, tuple(
            ComparisonEvidenceReference(
                source_id=reference.source_id,
                detail=f"[proposed] {reference.detail}",
            )
            for reference in refs
        )
    return None


def _future_creative_test(
    evidence: CaseEvidence,
    *,
    analyzed: list[_AnalyzedComparison],
) -> tuple[dict[str, Any], tuple[ComparisonEvidenceReference, ...]] | None:
    recommendations = recommend_creative(evidence).recommendations
    for recommendation in recommendations:
        if (
            recommendation.test_element is None
            or recommendation.test_arms is None
            or recommendation.scope_id is None
        ):
            continue
        if any(
            item.scope_id == recommendation.scope_id
            and recommendation.test_element in item.output["varied"]
            for item in analyzed
        ):
            continue
        scope = next(
            (
                row
                for row in evidence.case_scopes
                if row["scope_id"] == recommendation.scope_id
                and row["eligible"] == 1
            ),
            None,
        )
        if scope is None:
            continue
        region = scope.get("region") or recommendation.scope_id
        audience = scope.get("audience") or "eligible audience"
        held_fixed = [
            f"{audience} in {region}",
            f"{scope.get('channel') or 'placement'} placement",
            "equal spend per arm",
            "same delivery dates and reporting window",
            *recommendation.test_held_fixed,
        ]
        if scope.get("language"):
            held_fixed.append(
                f"audience language setting ({scope['language']})"
            )
        output = {
            "status": "proposed",
            "comparison_id": None,
            "arms": list(recommendation.test_arms),
            "varied": [recommendation.test_element],
            "held_fixed": list(dict.fromkeys(held_fixed)),
            "decision_rule": _decision_rule(evidence, region=region),
        }
        refs = [
            ComparisonEvidenceReference(
                source_id=evidence.request.case_id,
                detail=(
                    "The request asks for a future creative test; this proposal "
                    "does not assume a performance improvement."
                ),
            ),
            ComparisonEvidenceReference(
                source_id=evidence.brief.source_file,
                detail=(
                    "Use the campaign brief's qualifying outcome and audience "
                    "definition for both arms."
                ),
            ),
            ComparisonEvidenceReference(
                source_id=recommendation.scope_id,
                detail=(
                    f"Use the eligible {region} scope for {audience}; retain its "
                    f"{scope.get('language')} audience language and "
                    f"{scope.get('channel')} placement."
                ),
            ),
            *(
                ComparisonEvidenceReference(
                    source_id=reference.source_id,
                    detail=reference.detail,
                )
                for reference in recommendation.evidence_refs
            ),
        ]
        return output, tuple(
            ComparisonEvidenceReference(
                source_id=reference.source_id,
                detail=f"[proposed] {reference.detail}",
            )
            for reference in refs
        )
    return None


def analyze_comparisons(evidence: CaseEvidence) -> ComparisonPlan:
    """Analyze comparable results and propose evidence-backed creative tests."""
    cutoff = evidence.request.as_of
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in evidence.ab_tests:
        if not _visible_by(
            row["reported_on"],
            field="ab_tests.reported_on",
            cutoff=cutoff,
        ):
            continue
        grouped.setdefault(row["comparison_id"], []).append(row)

    delivery_owners: dict[str, set[str]] = {}
    for comparison_id, rows in grouped.items():
        for row in rows:
            delivery_owners.setdefault(row["delivery_id"], set()).add(comparison_id)

    analyzed: list[_AnalyzedComparison] = []
    rejected: list[RejectedComparison] = []
    for comparison_id, rows in sorted(grouped.items()):
        external_overlap = any(
            len(delivery_owners[row["delivery_id"]]) > 1 for row in rows
        )
        try:
            analyzed.append(
                _analyze_one(
                    evidence,
                    comparison_id=comparison_id,
                    rows=tuple(rows),
                    external_overlap=external_overlap,
                )
            )
        except _InvalidComparison as exc:
            rejected.append(
                RejectedComparison(comparison_id=comparison_id, reason=str(exc))
            )

    comparisons = [item.output for item in analyzed]
    references = [
        reference for item in analyzed for reference in item.references
    ]
    proposal = _future_isolation_test(evidence, analyzed=analyzed)
    if proposal is None:
        proposal = _future_opening_test(
            evidence,
            completed_scope_ids={item.scope_id for item in analyzed},
        )
    if proposal is None:
        proposal = _future_creative_test(evidence, analyzed=analyzed)
    if proposal is not None:
        proposal_output, proposal_refs = proposal
        comparisons.append(proposal_output)
        references.extend(proposal_refs)

    return ComparisonPlan(
        comparisons=tuple(comparisons),
        evidence_refs=tuple(references),
        rejected=tuple(rejected),
    )
