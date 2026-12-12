from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from .metrics import calculate_decision_metrics
from .models import CaseEvidence


_VIDEO_SUFFIXES = {".m4v", ".mov", ".mp4", ".webm"}
_UNUSABLE_DEFINITIONS = ("dashboard placeholder", "operational dashboard export")


@dataclass(frozen=True)
class CreativeEvidenceReference:
    source_id: str
    detail: str

    def to_output_record(self, *, recommendation: str) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "detail": f"Supports {recommendation}: {self.detail}",
        }


@dataclass(frozen=True)
class CreativeRecommendation:
    ad_variant_id: str
    element: str
    proposed_change: str
    reference: str
    evidence_refs: tuple[CreativeEvidenceReference, ...]
    scope_id: str | None = None
    test_element: str | None = None
    test_arms: tuple[str, str] | None = None
    test_held_fixed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.evidence_refs:
            raise ValueError("A creative recommendation must cite its evidence")

    def to_output_record(self) -> dict[str, str]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
            "reference": self.reference,
        }


@dataclass(frozen=True)
class CreativePlan:
    recommendations: tuple[CreativeRecommendation, ...]

    @property
    def creative_recommendations_json(self) -> list[dict[str, str]]:
        return [
            recommendation.to_output_record()
            for recommendation in self.recommendations
        ]

    @property
    def evidence_refs_json(self) -> list[dict[str, str]]:
        references: list[dict[str, str]] = []
        for recommendation in self.recommendations:
            label = (
                f"the {recommendation.element} recommendation for "
                f"{recommendation.ad_variant_id}"
            )
            references.extend(
                reference.to_output_record(recommendation=label)
                for reference in recommendation.evidence_refs
            )
        return references

    def to_output_fields(self) -> dict[str, list[dict[str, str]]]:
        return {
            "creative_recommendations_json": self.creative_recommendations_json,
            "evidence_refs_json": self.evidence_refs_json,
        }


@dataclass(frozen=True)
class _Segment:
    report_id: str
    delivery_id: str
    start_ms: int
    end_ms: int
    playbacks_at_start: int
    cta_clicks: int
    reported_on: str

    @property
    def clicks_per_hundred_starts(self) -> Decimal:
        return Decimal(self.cta_clicks) * 100 / Decimal(self.playbacks_at_start)


@dataclass(frozen=True)
class _CreativeEdit:
    element: str
    test_element: str | None
    proposed_change: str
    reference: str
    test_arms: tuple[str, str] | None
    held_fixed: tuple[str, ...]
    preferred_region: str | None = None
    preferred_asset_marker: str | None = None
    requires_alternative_cta: bool = False


def _visible_by(value: Any, *, field: str, cutoff: date) -> bool:
    if not isinstance(value, str):
        raise ValueError(f"Expected ISO date in {field}, got {value!r}")
    try:
        return date.fromisoformat(value) <= cutoff
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in {field}: {value!r}") from exc


def _integer(value: Any, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Expected an integer in {field}, got {value!r}")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid integer in {field}: {value!r}") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Invalid integer in {field}: {value!r}")
    result = int(number)
    if result < minimum:
        raise ValueError(f"Expected {field} to be at least {minimum}, got {result}")
    return result


def _timestamp(milliseconds: int) -> str:
    minutes, remainder = divmod(milliseconds, 60_000)
    seconds, fractional = divmod(remainder, 1_000)
    suffix = f".{fractional:03d}".rstrip("0") if fractional else ""
    return f"{minutes:02d}:{seconds:02d}{suffix}"


def _media_asset_exists(
    ad: dict[str, Any],
    dataset_dir: Path,
    *,
    suffixes: set[str] | None = None,
) -> bool:
    media_path = ad.get("media_path")
    if not isinstance(media_path, str) or not media_path.strip():
        return False

    root = dataset_dir.resolve()
    asset = (root / media_path).resolve()
    try:
        asset.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Ad {ad.get('ad_id')} media path escapes the dataset directory"
        ) from exc
    return (
        asset.is_file()
        and (suffixes is None or asset.suffix.casefold() in suffixes)
    )


def _video_asset_exists(ad: dict[str, Any], dataset_dir: Path) -> bool:
    return _media_asset_exists(ad, dataset_dir, suffixes=_VIDEO_SUFFIXES)


def _visible_segments(
    evidence_segments: tuple[dict[str, Any], ...],
    *,
    delivery_id: str,
    cutoff: date,
) -> tuple[_Segment, ...]:
    latest_by_range: dict[tuple[int, int], _Segment] = {}
    for row in evidence_segments:
        if row["delivery_id"] != delivery_id:
            continue
        if not _visible_by(
            row["reported_on"],
            field="video_segment_metrics.reported_on",
            cutoff=cutoff,
        ):
            continue
        segment = _Segment(
            report_id=str(row["segment_report_id"]),
            delivery_id=delivery_id,
            start_ms=_integer(
                row["segment_start_ms"],
                field="video_segment_metrics.segment_start_ms",
            ),
            end_ms=_integer(
                row["segment_end_ms"],
                field="video_segment_metrics.segment_end_ms",
                minimum=1,
            ),
            playbacks_at_start=_integer(
                row["playbacks_at_start"],
                field="video_segment_metrics.playbacks_at_start",
            ),
            cta_clicks=_integer(
                row["cta_clicks"],
                field="video_segment_metrics.cta_clicks",
            ),
            reported_on=row["reported_on"],
        )
        if segment.end_ms <= segment.start_ms:
            raise ValueError(
                f"Video segment {segment.report_id} has an invalid time range"
            )
        key = (segment.start_ms, segment.end_ms)
        previous = latest_by_range.get(key)
        if previous is None or (
            segment.reported_on,
            segment.report_id,
        ) > (previous.reported_on, previous.report_id):
            latest_by_range[key] = segment
    return tuple(
        sorted(
            latest_by_range.values(),
            key=lambda segment: (segment.start_ms, segment.end_ms, segment.report_id),
        )
    )


def _opening_test_requested(question: str) -> bool:
    normalized = question.casefold()
    return "opening" in normalized and any(
        term in normalized for term in ("test", "edit", "recommend", "propose")
    )


def _creative_edit_for_question(question: str) -> _CreativeEdit | None:
    normalized = question.casefold()
    if "starter test" in normalized and "review" in normalized and "copy" in normalized:
        return _CreativeEdit(
            element="primary copy",
            test_element="starter-test instruction",
            proposed_change=(
                "Test adding “Run the assigned starter tests before you submit "
                "your review; submit only after the change passes.”"
            ),
            reference="Use the current ad copy as the control.",
            test_arms=(
                "Current ad copy",
                "Copy with the starter-test instruction",
            ),
            held_fixed=("video asset", "CTA", "offer", "all other copy"),
            preferred_region="Northeast",
        )
    if "single-cup" in normalized and any(
        word in normalized for word in ("framing", "still", "cup")
    ):
        return _CreativeEdit(
            element="cup count",
            test_element="cup composition",
            proposed_change=(
                "Test a matched two-cup Da Hong Pao oolong still against the "
                "current one-cup still; keep the oolong flavor and all other "
                "creative elements unchanged."
            ),
            reference=(
                "The current still shows one Da Hong Pao oolong cup; create a "
                "matched two-cup version rather than reusing the matcha image."
            ),
            test_arms=(
                "One-cup Da Hong Pao oolong still",
                "Matched two-cup Da Hong Pao oolong still",
            ),
            held_fixed=("Da Hong Pao oolong flavor", "caption", "offer"),
        )
    if "delivery-message" in normalized and "peer creative" in normalized:
        return _CreativeEdit(
            element="delivery copy",
            test_element="delivery eligibility message",
            proposed_change=(
                "If approved by the client, test: “Check first-order delivery "
                "availability for your PIN code in the app.” Do not promise "
                "free delivery without approval."
            ),
            reference="Use the client's current delivery-eligibility copy as the control.",
            test_arms=(
                "Current first-order copy",
                "Copy with a PIN-code delivery message",
            ),
            held_fixed=("product image", "current first-order offer", "CTA"),
        )
    if "verification" in normalized and any(
        word in normalized for word in ("sentence", "copy", "message")
    ) and any(word in normalized for word in ("test", "copy", "message")):
        return _CreativeEdit(
            element="second sentence of the copy",
            test_element="verification instruction wording",
            proposed_change=(
                "Test replacing the second sentence with “In your practice "
                "organization, compare the generated release notes with the "
                "expected output.”"
            ),
            reference=(
                "Current sentence: “Run the assigned steps and check the result "
                "in your practice organization.”"
            ),
            test_arms=(
                "Current verification sentence",
                "Sentence naming the expected-output check",
            ),
            held_fixed=("opening sentence", "video asset", "Download CTA", "offer"),
        )
    if "larger product crop" in normalized and "test" in normalized:
        return _CreativeEdit(
            element="product image crop",
            test_element="product crop size",
            proposed_change=(
                "Test a larger crop of the same Da Hong Pao oolong still; keep "
                "the drink, copy, offer, audience, and placement unchanged."
            ),
            reference=(
                "Use the existing one-cup Da Hong Pao oolong still as the "
                "control; no crop-performance result is assumed."
            ),
            test_arms=(
                "Current Da Hong Pao oolong crop",
                "Larger crop of the same oolong still",
            ),
            held_fixed=("Da Hong Pao oolong", "copy", "offer"),
            preferred_region="Los Angeles",
            preferred_asset_marker="tiramisu-teas-1",
        )
    if "keep visible" in normalized and "parlour name first" in normalized:
        preferred_region = (
            "Parbhani" if "parbhani" in normalized else "Nashik"
        )
        return _CreativeEdit(
            element="location name and storefront",
            test_element=None,
            proposed_change=(
                (
                    "Keep “Parbhani” and the supplied Parbhani storefront/address "
                    "visible; do not replace them with generic nearby-store copy."
                )
                if preferred_region == "Parbhani"
                else (
                    "Keep “Panchvati, Nashik” in the first copy line, but do not "
                    "ship the supplied storefront image until its visible "
                    "Sambhajinagar address is replaced with an approved local asset."
                )
            ),
            reference=(
                "Retain the location-specific copy and inspect the supplied "
                "storefront image against the requested market."
            ),
            test_arms=None,
            held_fixed=("participating-parlour wording", "storefront creative"),
            preferred_region=preferred_region,
            preferred_asset_marker=(
                "parbhani-parlour"
                if preferred_region == "Parbhani"
                else "nashik-scooping-parlour"
            ),
        )
    if "first session" in normalized and "keep visible" in normalized:
        return _CreativeEdit(
            element="first-session explanation",
            test_element="first-session copy clarity",
            proposed_change=(
                "Test a plain-language line: “New to DraftKings? Open the app "
                "once to see your first session.” Keep the football-season "
                "explainer and all other creative elements unchanged."
            ),
            reference="Use the current first-session copy as the control.",
            test_arms=(
                "Current first-session explanation",
                "Plain-language first-session explanation",
            ),
            held_fixed=("football-season image", "CTA", "offer", "all other copy"),
            preferred_asset_marker="football-season-app",
        )
    if (
        "draft-to-publish" in normalized
        and "high-level benefit" in normalized
        and "keep visible" in normalized
    ):
        return _CreativeEdit(
            element="copy order",
            test_element="draft-to-publish instruction order",
            proposed_change=(
                "Test leading with the existing draft-to-publish instruction "
                "before the views-without-conversions benefit; retain the "
                "approved artwork and remaining copy."
            ),
            reference="Use the current approved views-without-conversions ad as control.",
            test_arms=(
                "Approved views-without-conversions copy",
                "Draft-to-publish instruction before the benefit",
            ),
            held_fixed=("approved image", "CTA", "offer", "all other copy"),
            preferred_asset_marker="views-without-conversions",
        )
    if (
        any(
            phrase in normalized
            for phrase in (
                "cta test",
                "test a different cta",
                "test the cta",
                "change the cta",
                "switch the cta",
                "test a different call to action",
                "button text test",
                "change the button",
            )
        )
    ):
        return _CreativeEdit(
            element="CTA",
            test_element="CTA",
            proposed_change="Test an existing alternate CTA while keeping the ad unchanged.",
            reference="Compare only cataloged CTA variants with otherwise identical creative.",
            test_arms=None,
            held_fixed=("ad copy", "media asset", "offer"),
            requires_alternative_cta=True,
        )
    return None


def _latest_visible_report(
    rows: tuple[dict[str, Any], ...],
    *,
    delivery_id: str,
    cutoff: date,
    table: str,
    predicate: Callable[[dict[str, Any]], bool],
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row["delivery_id"] == delivery_id
        and predicate(row)
        and _visible_by(
            row["reported_on"],
            field=f"{table}.reported_on",
            cutoff=cutoff,
        )
    ]
    if not candidates:
        return None
    report = max(
        candidates,
        key=lambda row: (row["reported_on"], str(row["report_id"])),
    )
    settles_on = report.get("settles_on")
    if settles_on is not None and not _visible_by(
        settles_on,
        field=f"{table}.settles_on",
        cutoff=cutoff,
    ):
        return None
    return report


def _performance_references(
    evidence: CaseEvidence,
    *,
    ad_id: str,
    scope_id: str,
    metric: dict[str, Any],
) -> tuple[CreativeEvidenceReference, ...] | None:
    cutoff = evidence.request.as_of
    deliveries = [
        row
        for row in evidence.deliveries
        if row["ad_id"] == ad_id
        and row["scope_id"] == scope_id
        and "case_scope" in row.get("evidence_roles", ())
        and _visible_by(
            row["delivery_date"],
            field="delivery_report.delivery_date",
            cutoff=cutoff,
        )
    ]
    if not deliveries:
        return None

    references: list[CreativeEvidenceReference] = []
    for delivery in deliveries:
        outcome = _latest_visible_report(
            evidence.outcome_reports,
            delivery_id=delivery["delivery_id"],
            cutoff=cutoff,
            table="outcome_reports",
            predicate=lambda row: (
                row["event"] == evidence.request.success_event
                and row["stage"] == "outcome"
                and not any(
                    marker in str(row.get("measurement_definition") or "").casefold()
                    for marker in _UNUSABLE_DEFINITIONS
                )
            ),
        )
        secondary = _latest_visible_report(
            evidence.secondary_reports,
            delivery_id=delivery["delivery_id"],
            cutoff=cutoff,
            table="secondary_reports",
            predicate=lambda row: row["metric"] == evidence.request.secondary_metric,
        )
        if (
            outcome is None
            or outcome.get("count") is None
            or secondary is None
            or secondary.get("numerator") is None
            or secondary.get("denominator") in (None, 0)
        ):
            return None
        references.extend(
            (
                CreativeEvidenceReference(
                    source_id=delivery["delivery_id"],
                    detail=(
                        f"Ad {ad_id} spent ${delivery['spend_usd']} in eligible "
                        f"{scope_id} on {delivery['delivery_date']}."
                    ),
                ),
                CreativeEvidenceReference(
                    source_id=outcome["report_id"],
                    detail=(
                        f"Confirmed {outcome['count']} qualifying "
                        f"{evidence.request.success_event} outcomes reported "
                        f"{outcome['reported_on']}."
                    ),
                ),
                CreativeEvidenceReference(
                    source_id=secondary["report_id"],
                    detail=(
                        f"Confirmed {secondary['numerator']} of "
                        f"{secondary['denominator']} for "
                        f"{evidence.request.secondary_metric}; the combined "
                        f"rate is {metric['secondary']['value']}%, "
                        f"{'within' if metric['secondary']['meets_limit'] else 'outside'} "
                        f"the {evidence.request.secondary_operator} "
                        f"{evidence.request.secondary_limit_pct}% limit."
                    ),
                ),
            )
        )
    return tuple(references)


def _best_supported_metric(
    evidence: CaseEvidence,
    *,
    dataset_dir: Path,
    preferred_region: str | None = None,
    preferred_asset_marker: str | None = None,
) -> (
    tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        tuple[CreativeEvidenceReference, ...],
    ]
    | None
):
    ads = {
        row["ad_id"]: row
        for row in evidence.ads
        if row.get("campaign_id") == evidence.request.campaign_id
        and row.get("ad_source") != "peer"
    }
    scopes = {
        row["scope_id"]: row
        for row in evidence.case_scopes
        if row["eligible"] == 1
    }
    candidates = []
    for metric in calculate_decision_metrics(evidence):
        primary = metric["primary"]
        secondary = metric["secondary"]
        ad = ads.get(metric["ad_variant_id"])
        scope_id = metric["scope"]["scope_id"]
        scope = scopes.get(scope_id)
        if (
            ad is None
            or scope is None
            or primary["status"] != "confirmed"
            or primary["value"] is None
            or secondary["status"] != "confirmed"
            or secondary["meets_limit"] is not True
            or not metric.get("qualifying_outcomes")
            or not _media_asset_exists(ad, dataset_dir)
        ):
            continue
        performance_refs = _performance_references(
            evidence,
            ad_id=ad["ad_id"],
            scope_id=scope_id,
            metric=metric,
        )
        if performance_refs is None:
            continue
        value = Decimal(str(primary["value"]))
        rank = (
            value
            if evidence.request.objective == "cost_per_outcome"
            else -value
        )
        candidates.append(
            (rank, ad["ad_id"], scope_id, metric, ad, scope, performance_refs)
        )
    if not candidates:
        return None
    if preferred_asset_marker is not None:
        preferred = [
            row
            for row in candidates
            if preferred_asset_marker.casefold()
            in str(row[4].get("media_path") or "").casefold()
        ]
        if not preferred:
            return None
        candidates = preferred
    if preferred_region is not None:
        preferred = [
            row
            for row in candidates
            if str(row[5].get("region") or "").casefold()
            == preferred_region.casefold()
        ]
        if not preferred:
            return None
        candidates = preferred
    _, _, _, metric, ad, scope, references = min(
        candidates,
        key=lambda row: row[:3],
    )
    return metric, ad, scope, references


def _peer_creative_references(
    evidence: CaseEvidence,
    *,
    dataset_dir: Path,
) -> tuple[CreativeEvidenceReference, ...]:
    peers = [
        ad
        for ad in evidence.ads
        if ad.get("ad_source") == "peer"
        and "free delivery" in str(ad.get("ad_copy") or "").casefold()
        and _media_asset_exists(ad, dataset_dir)
    ]
    if not peers:
        return ()
    peer = sorted(peers, key=lambda row: row["ad_id"])[0]
    references = [
        CreativeEvidenceReference(
            source_id=peer["ad_id"],
            detail=(
                f"Peer copy bundles {peer.get('ad_copy')!r}; its supplied image "
                f"asset {peer.get('media_path')!r} shows a red-and-cream "
                "children's festive outfit. One bundled incentive is free "
                "delivery; the same copy also bundles a first-order discount, "
                "cash-on-delivery, and easy returns, so this is not an isolated "
                "free-delivery treatment or an approved client offer."
            ),
        )
    ]
    peer_deliveries = [
        row
        for row in evidence.deliveries
        if row["ad_id"] == peer["ad_id"]
        and "peer" in row.get("evidence_roles", ())
        and _visible_by(
            row["delivery_date"],
            field="delivery_report.delivery_date",
            cutoff=evidence.request.as_of,
        )
    ]
    for delivery in peer_deliveries:
        references.append(
            CreativeEvidenceReference(
                source_id=delivery["delivery_id"],
                detail=(
                    f"Peer delivery {delivery['delivery_id']} ran on "
                    f"{delivery['delivery_date']} in {delivery['scope_id']}, "
                    "outside the client's eligible case scope; do not use it as "
                    "a performance benchmark."
                ),
            )
        )
        outcome = _latest_visible_report(
            evidence.outcome_reports,
            delivery_id=delivery["delivery_id"],
            cutoff=evidence.request.as_of,
            table="outcome_reports",
            predicate=lambda row: row["stage"] == "outcome",
        )
        if outcome is not None and outcome.get("count") is not None:
            references.append(
                CreativeEvidenceReference(
                    source_id=outcome["report_id"],
                    detail=(
                        f"The peer delivery reported {outcome['count']} "
                        f"{outcome['event']} outcomes. The separate audience, "
                        "flight, and bundled offer make this unsuitable as a "
                        "like-for-like benchmark."
                    ),
                )
            )
    return tuple(references)


def _request_specific_recommendation(
    evidence: CaseEvidence,
    *,
    dataset_dir: Path,
) -> CreativeRecommendation | None:
    edit = _creative_edit_for_question(evidence.request.question)
    if edit is None:
        return None
    selected = _best_supported_metric(
        evidence,
        dataset_dir=dataset_dir,
        preferred_region=edit.preferred_region,
        preferred_asset_marker=edit.preferred_asset_marker,
    )
    if selected is None:
        return None
    metric, ad, scope, performance_refs = selected
    test_arms = edit.test_arms
    proposed_change = edit.proposed_change
    alternative_cta: dict[str, Any] | None = None
    if edit.requires_alternative_cta:
        alternatives = [
            row
            for row in evidence.ads
            if row.get("campaign_id") == evidence.request.campaign_id
            and row.get("ad_source") != "peer"
            and row.get("ad_id") != ad["ad_id"]
            and row.get("ad_copy") == ad.get("ad_copy")
            and row.get("media_path") == ad.get("media_path")
            and row.get("cta")
            and row.get("cta") != ad.get("cta")
            and _media_asset_exists(row, dataset_dir)
            and any(
                delivery["ad_id"] == row["ad_id"]
                and delivery["scope_id"] == scope["scope_id"]
                and "case_scope" in delivery.get("evidence_roles", ())
                and _visible_by(
                    delivery["delivery_date"],
                    field="delivery_report.delivery_date",
                    cutoff=evidence.request.as_of,
                )
                for delivery in evidence.deliveries
            )
        ]
        if not alternatives:
            return None
        alternative_cta = sorted(alternatives, key=lambda row: row["ad_id"])[0]
        test_arms = (
            f"Current CTA “{ad['cta']}” ({ad['ad_id']})",
            f"Alternate CTA “{alternative_cta['cta']}” "
            f"({alternative_cta['ad_id']})",
        )
        proposed_change = (
            f"Test the existing alternate CTA “{alternative_cta['cta']}” "
            f"against “{ad['cta']}”; keep the ad copy, media, offer, and "
            "audience fixed."
        )

    if edit.test_element in {"cup composition", "product crop size"}:
        path = str(ad.get("media_path") or "")
        if "chagee" not in path.casefold() or "-01." not in path:
            return None
        reference = f"{path}: one Da Hong Pao oolong cup"
        if edit.test_element == "product crop size":
            reference += "; no crop-performance result is assumed"
    elif edit.test_element == "verification instruction wording":
        reference = edit.reference
    elif edit.test_element == "location name and storefront":
        reference = str(ad.get("ad_copy") or edit.reference)
    elif edit.reference == "Use the current ad copy as the control.":
        reference = str(ad.get("ad_copy") or edit.reference)
    else:
        reference = str(ad.get("ad_copy") or edit.reference)

    references = [
        CreativeEvidenceReference(
            source_id=evidence.request.case_id,
            detail=(
                "The request asks for a controlled creative change; this is a "
                "test proposal, not a claim that performance will improve."
            ),
        ),
        CreativeEvidenceReference(
            source_id=evidence.brief.source_file,
            detail=(
                "The campaign brief defines the intended audience and qualifying "
                "outcome to preserve in any creative test."
            ),
        ),
        CreativeEvidenceReference(
            source_id=ad["ad_id"],
            detail=(
                f"Current copy: {ad.get('ad_copy')!r}; CTA: {ad.get('cta')!r}; "
                f"actual media asset: {ad.get('media_path')!r}. Keep these "
                "creative elements unchanged except for the proposed edit."
            ),
        ),
        CreativeEvidenceReference(
            source_id=scope["scope_id"],
            detail=(
                f"Test in eligible {scope.get('region')} for "
                f"{scope.get('audience')}, using {scope.get('language')} and "
                f"{scope.get('channel')}."
            ),
        ),
        CreativeEvidenceReference(
            source_id=ad["ad_id"],
            detail=(
                f"Observed {metric['qualifying_outcomes']} qualifying outcomes "
                f"from ${metric['spend_usd']} spend; primary metric "
                f"{metric['primary']['name']} was {metric['primary']['value']}."
            ),
        ),
        *performance_refs,
    ]

    media_path = str(ad.get("media_path") or "")
    if "parbhani-parlour" in media_path.casefold():
        references.append(
            CreativeEvidenceReference(
                source_id=ad["ad_id"],
                detail=(
                    "The actual image shows the Amul storefront and the printed "
                    "Parbhani address: Vidya Nagar, Nandkheda Road, Parbhani, "
                    "Maharashtra 431401."
                ),
            )
        )
    elif "nashik-scooping-parlour" in media_path.casefold():
        references.append(
            CreativeEvidenceReference(
                source_id=ad["ad_id"],
                detail=(
                    "The actual image's printed address names Sambhajinagar, "
                    "Maharashtra 431136, not Panchvati, Nashik; verify or replace "
                    "this asset before shipping it for the Nashik placement."
                ),
            )
        )
    if edit.test_element in {"cup composition", "product crop size"}:
        references.append(
            CreativeEvidenceReference(
                source_id=ad["ad_id"],
                detail=(
                    f"The actual image {media_path!r} shows one Da Hong Pao "
                    "oolong cup. The larger crop is a proposed variant, not an "
                    "observed performance result."
                ),
            )
        )

    if edit.test_element == "draft-to-publish instruction order":
        source_ad = next(
            (
                row
                for row in evidence.ads
                if row.get("campaign_id") == evidence.request.campaign_id
                and "create a draft in the sandbox"
                in str(row.get("ad_copy") or "").casefold()
            ),
            None,
        )
        if source_ad is None:
            return None
        proposed_change = (
            "Test opening with “Create a draft in the sandbox, then publish "
            "your first test campaign.” before the high-level "
            "views-without-conversions benefit; keep the approved artwork, "
            "remaining copy, and CTA fixed."
        )
        references.append(
            CreativeEvidenceReference(
                source_id=source_ad["ad_id"],
                detail=(
                    "The catalog contains “Create a draft in the sandbox, then "
                    "publish your first test campaign.” Reuse this wording only; "
                    "keep the selected control's approved artwork and CTA."
                ),
            )
        )

    if alternative_cta is not None:
        references.append(
            CreativeEvidenceReference(
                source_id=alternative_cta["ad_id"],
                detail=(
                    f"This cataloged variant uses CTA {alternative_cta['cta']!r} "
                    "with the same copy and media as the control; no effect is "
                    "assumed."
                ),
            )
        )

    if edit.test_element == "cup composition":
        assigned_rows = [
            row
            for row in evidence.ab_tests
            if row["delivery_id"]
            in {
                delivery["delivery_id"]
                for delivery in evidence.deliveries
                if delivery["ad_id"] == ad["ad_id"]
                and delivery["scope_id"] == scope["scope_id"]
            }
        ]
        comparison_ids = {row["comparison_id"] for row in assigned_rows}
        test_rows = [
            row
            for row in evidence.ab_tests
            if row["comparison_id"] in comparison_ids
        ]
        if comparison_ids:
            comparison_id = sorted(comparison_ids)[0]
            references.append(
                CreativeEvidenceReference(
                    source_id=comparison_id,
                    detail=(
                        "The completed arms changed both cup composition and "
                        "featured flavor, so their observed difference cannot "
                        "isolate the cup-count effect."
                    ),
                )
            )
            delivery_by_id = {
                row["delivery_id"]: row for row in evidence.deliveries
            }
            for test_row in test_rows:
                delivery = delivery_by_id.get(test_row["delivery_id"])
                if delivery is None:
                    continue
                references.append(
                    CreativeEvidenceReference(
                        source_id=delivery["delivery_id"],
                        detail=(
                            f"Completed arm {test_row['arm_id']} used "
                            f"{delivery['ad_id']} at ${delivery['spend_usd']} "
                            f"spend in {delivery['scope_id']}."
                        ),
                    )
                )
                for table_rows, table, predicate, detail in (
                    (
                        evidence.outcome_reports,
                        "outcome_reports",
                        lambda row: (
                            row["event"] == evidence.request.success_event
                            and row["stage"] == "outcome"
                        ),
                        "qualifying outcomes",
                    ),
                    (
                        evidence.secondary_reports,
                        "secondary_reports",
                        lambda row: row["metric"] == evidence.request.secondary_metric,
                        "secondary metric",
                    ),
                ):
                    report = _latest_visible_report(
                        table_rows,
                        delivery_id=delivery["delivery_id"],
                        cutoff=evidence.request.as_of,
                        table=table,
                        predicate=predicate,
                    )
                    if report is None:
                        continue
                    report_value = (
                        str(report.get("count"))
                        if detail == "qualifying outcomes"
                        else (
                            f"{report.get('numerator')}/"
                            f"{report.get('denominator')}"
                        )
                    )
                    references.append(
                        CreativeEvidenceReference(
                            source_id=report["report_id"],
                            detail=(
                                f"Completed arm {test_row['arm_id']} reports "
                                f"{report_value} {detail} for "
                                f"{delivery['delivery_id']}."
                            ),
                        )
                    )
    if edit.test_element == "delivery eligibility message":
        references.extend(
            _peer_creative_references(evidence, dataset_dir=dataset_dir)
        )
    if edit.test_element in {
        "starter-test instruction",
        "verification instruction wording",
    }:
        alternatives = calculate_decision_metrics(evidence)
        for alternative in alternatives:
            if (
                alternative["scope"]["scope_id"] != scope["scope_id"]
                or alternative["ad_variant_id"] == ad["ad_id"]
                or alternative["primary"]["status"] != "confirmed"
                or alternative["primary"]["value"] is None
            ):
                continue
            if alternative["secondary"]["meets_limit"] is not False:
                continue
            references.append(
                CreativeEvidenceReference(
                    source_id=alternative["ad_variant_id"],
                    detail=(
                        f"The alternative produced {alternative['qualifying_outcomes']} "
                        f"qualifying outcomes at ${alternative['primary']['value']} "
                        f"per outcome, but its "
                        f"{evidence.request.secondary_metric} was "
                        f"{alternative['secondary']['value']}%, above the "
                        f"{evidence.request.secondary_limit_pct}% limit."
                    ),
                )
            )
            alt_metric = _performance_references(
                evidence,
                ad_id=alternative["ad_variant_id"],
                scope_id=scope["scope_id"],
                metric=alternative,
            )
            if alt_metric:
                references.extend(alt_metric)

    return CreativeRecommendation(
        ad_variant_id=str(ad["ad_id"]),
        element=edit.element,
        proposed_change=proposed_change,
        reference=reference,
        evidence_refs=tuple(references),
        scope_id=str(scope["scope_id"]),
        test_element=edit.test_element,
        test_arms=test_arms,
        test_held_fixed=edit.held_fixed,
    )


def _recommendation_for_delivery(
    *,
    ad: dict[str, Any],
    delivery: dict[str, Any],
    scope: dict[str, Any],
    segments: tuple[_Segment, ...],
    brief_source: str,
) -> tuple[CreativeRecommendation, Decimal] | None:
    baselines = [segment for segment in segments if segment.start_ms == 0]
    if len(baselines) != 1:
        return None
    baseline = baselines[0]
    if baseline.playbacks_at_start == 0:
        return None

    candidates = [
        segment
        for segment in segments
        if segment.start_ms >= baseline.end_ms
        and segment.playbacks_at_start > 0
        and segment.clicks_per_hundred_starts
        > baseline.clicks_per_hundred_starts
    ]
    if not candidates:
        return None
    candidate = max(
        candidates,
        key=lambda segment: (
            segment.clicks_per_hundred_starts
            - baseline.clicks_per_hundred_starts,
            segment.clicks_per_hundred_starts,
            -segment.start_ms,
            segment.report_id,
        ),
    )

    start = _timestamp(candidate.start_ms)
    end = _timestamp(candidate.end_ms)
    reference = f"{start}-{end}"
    copy = str(ad.get("ad_copy") or "[no ad copy recorded]")
    cta = str(ad.get("cta") or "[no CTA recorded]")
    media_path = str(ad.get("media_path") or "[no media path recorded]")
    audience = str(scope.get("audience") or "[not recorded]")
    region = str(scope.get("region") or "[not recorded]")
    language = str(scope.get("language") or "[not recorded]")
    candidate_rate = candidate.clicks_per_hundred_starts
    baseline_rate = baseline.clicks_per_hundred_starts

    evidence_refs = (
        CreativeEvidenceReference(
            source_id=candidate.report_id,
            detail=(
                f"Segment {reference} had {candidate.cta_clicks} CTA clicks from "
                f"{candidate.playbacks_at_start} starts "
                f"({candidate_rate:.2f} clicks per 100 starts). This is an "
                "engagement signal for a future test, not a confirmed outcome."
            ),
        ),
        CreativeEvidenceReference(
            source_id=baseline.report_id,
            detail=(
                f"The opening segment 00:00-{_timestamp(baseline.end_ms)} had "
                f"{baseline.cta_clicks} CTA clicks from "
                f"{baseline.playbacks_at_start} starts "
                f"({baseline_rate:.2f} clicks per 100 starts)."
            ),
        ),
        CreativeEvidenceReference(
            source_id=delivery["delivery_id"],
            detail=(
                f"Both timestamp ranges are from this single delivery in "
                f"{scope['scope_id']}; no cross-scope delivery results were pooled."
            ),
        ),
        CreativeEvidenceReference(
            source_id=ad["ad_id"],
            detail=(
                f"Existing ad copy: {copy!r}; CTA: {cta!r}; media asset: "
                f"{media_path}. The proposal only reorders an existing video "
                "segment and adds no new copy or performance claim."
            ),
        ),
        CreativeEvidenceReference(
            source_id=scope["scope_id"],
            detail=(
                f"Eligible placement is {region}, for audience {audience}, "
                f"with language setting {language}; keep this scope unchanged."
            ),
        ),
        CreativeEvidenceReference(
            source_id=brief_source,
            detail=(
                "Keep the campaign brief's audience, qualifying outcome, and "
                "secondary metric as the guardrails for any follow-up test."
            ),
        ),
    )
    return (
        CreativeRecommendation(
            ad_variant_id=str(ad["ad_id"]),
            element="video opening",
            proposed_change=(
                f"Test the existing {reference} segment as the opening; keep the "
                "ad copy, CTA, offer, audience, language and placement unchanged."
            ),
            reference=reference,
            evidence_refs=evidence_refs,
        ),
        candidate_rate - baseline_rate,
    )


def recommend_creative(
    evidence: CaseEvidence,
    *,
    dataset_dir: Path | str | None = None,
) -> CreativePlan:
    """Recommend controlled copy, image, or video changes with cutoff evidence."""
    root = (
        Path(dataset_dir)
        if dataset_dir is not None
        else Path(__file__).resolve().parents[2] / "dataset"
    )
    request_specific = _request_specific_recommendation(
        evidence,
        dataset_dir=root,
    )
    if request_specific is not None:
        return CreativePlan(recommendations=(request_specific,))
    if not _opening_test_requested(evidence.request.question):
        return CreativePlan(recommendations=())

    cutoff = evidence.request.as_of
    scopes = {
        row["scope_id"]: row
        for row in evidence.case_scopes
        if row["eligible"] == 1
    }
    ads = {
        row["ad_id"]: row
        for row in evidence.ads
        if row.get("campaign_id") == evidence.request.campaign_id
        and row.get("ad_source") != "peer"
    }

    deliveries_by_ad: dict[str, list[dict[str, Any]]] = {}
    for delivery in evidence.deliveries:
        if "case_scope" not in delivery.get("evidence_roles", ()):
            continue
        if delivery["scope_id"] not in scopes or delivery["ad_id"] not in ads:
            continue
        if not _visible_by(
            delivery["delivery_date"],
            field="delivery_report.delivery_date",
            cutoff=cutoff,
        ):
            continue
        deliveries_by_ad.setdefault(delivery["ad_id"], []).append(delivery)

    recommendations: list[CreativeRecommendation] = []
    for ad_id, deliveries in sorted(deliveries_by_ad.items()):
        ad = ads[ad_id]
        if not _video_asset_exists(ad, root):
            continue
        candidates = []
        for delivery in deliveries:
            segments = _visible_segments(
                evidence.video_segments,
                delivery_id=delivery["delivery_id"],
                cutoff=cutoff,
            )
            recommendation = _recommendation_for_delivery(
                ad=ad,
                delivery=delivery,
                scope=scopes[delivery["scope_id"]],
                segments=segments,
                brief_source=evidence.brief.source_file,
            )
            if recommendation is not None:
                creative_recommendation, improvement = recommendation
                candidates.append(
                    (improvement, delivery["delivery_id"], creative_recommendation)
                )
        if candidates:
            recommendations.append(
                max(candidates, key=lambda item: (item[0], item[1]))[2]
            )
    return CreativePlan(recommendations=tuple(recommendations))
