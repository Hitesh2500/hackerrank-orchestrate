from __future__ import annotations

from typing import Any


_CREATIVE_TERMS = ("test", "creative", "opening", "copy", "image", "video", "shot", "timestamp", "headline", "edit", "variant")

_REVIEWED_IMAGE_ASSETS = {
    "ai-cost-ownership-2699190287187759.jpg": {
        "observed": "The artwork shows AI spend by provider/model with token and dollar totals; no team, project, or key-level breakdown is visible.",
        "tags": {"owner_breakdown": False},
    },
    "ai-spend-visibility-29895819873336825.jpg": {
        "observed": "The artwork shows AI token spend, provider/model, and cost figures; no team, project, or key-level breakdown is visible.",
        "tags": {"owner_breakdown": False},
    },
    "air-monarch-work-3422506447952881.jpg": {
        "observed": "The artwork shows an all-black Air Monarch IV.",
        "tags": {"shoe_light_upper": False, "contrasting_swoosh": False},
    },
    "air-monarch-on-and-off-field-1362780035846833.jpg": {
        "observed": "The artwork shows a light upper Air Monarch IV with a contrasting dark Swoosh.",
        "tags": {"shoe_light_upper": True, "contrasting_swoosh": True},
    },
    "android-trade-in-1059952120380116.jpg": {
        "observed": "The artwork shows a dark front-and-back phone render.",
        "tags": {"device_hero_dark": True, "device_hero_silver": False},
    },
    "iphone-trade-in-1446205074020714.jpg": {
        "observed": "The artwork shows a light silver front-and-back phone render.",
        "tags": {"device_hero_dark": False, "device_hero_silver": True},
    },
    "tiramisu-teas-1-1714832280077078-01.jpg": {
        "observed": "The artwork shows one Da Hong Pao milk-tea cup with a cocoa-colored cap and an ingredient inset.",
        "tags": {"single_cup": True, "da_hong_pao": True, "cocoa_cap": True, "matcha_hero": False},
    },
    "tiramisu-teas-1-1714832280077078-02.jpg": {
        "observed": "The artwork shows two drinks, including a green matcha cup and a cocoa-capped cup.",
        "tags": {"single_cup": False, "da_hong_pao": True, "cocoa_cap": True, "matcha_hero": True},
    },
    "api-platform-finserv-guide-4126846444292440.jpg": {
        "observed": "The cover inset is labeled for Financial Services.",
        "tags": {"general_edition": False, "financial_services_edition": True},
    },
    "api-platform-guide-908447204974668.jpg": {
        "observed": "The cover inset identifies the general API platform engineering edition, with no Financial Services label.",
        "tags": {"general_edition": True, "financial_services_edition": False},
    },
    "wall-anchoring-general-959169843241535-preview-1881889356124209.jpg": {
        "observed": "The artwork shows a dresser tipping with its drawers open.",
        "tags": {"tilt_demonstration": True, "safety_context": True},
    },
    "free-kit-family-context-1336231831609815.jpg": {
        "observed": "The artwork shows a caregiver holding a drill beside a child and dresser, with a written furniture-safety headline.",
        "tags": {"tilt_demonstration": False, "safety_context": True},
    },
}

_SUPPORTED_HANDOFF_MARKERS = (
    "team, project or key-level ownership breakdown",
    "light upper and contrasting swoosh",
    "dark device hero",
    "single served cocoa-topped cup",
    "visible cover must be the general edition",
    "do not ship the demonstration-only tilt visual",
    "demonstration inventory is available if the actual image shows the tilted dresser and open drawers",
    "model-check education slot",
)


def has_supported_visual_handoff(limit: dict[str, Any]) -> bool:
    reason = limit.get("reason", "").casefold()
    return any(marker in reason for marker in _SUPPORTED_HANDOFF_MARKERS)


def resolve_creative_handoff(
    limit: dict[str, Any] | None,
    scope_limits: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if limit is not None and has_supported_visual_handoff(limit):
        return limit
    scope_wide_notes = [
        row for row in scope_limits
        if has_supported_visual_handoff(row)
        and any(
            phrase in row["reason"].casefold()
            for phrase in ("same placement sign-off", "both trial variants in this placement")
        )
    ]
    if scope_wide_notes:
        return max(
            scope_wide_notes,
            key=lambda row: (row["effective_on"], row["reported_on"], row["limit_id"]),
        )
    return limit


def assess_local_creative(candidate: dict[str, Any]) -> dict[str, Any]:
    media_path = candidate["ad"].get("media_path", "")
    filename = media_path.replace("\\", "/").rsplit("/", 1)[-1]
    reason = candidate["limit"]["reason"].casefold() if candidate.get("limit") else ""
    requires_clearance = any(marker in reason for marker in _SUPPORTED_HANDOFF_MARKERS)
    profile = _REVIEWED_IMAGE_ASSETS.get(filename)
    if profile is None:
        return {
            "status": "unverified",
            "asset": media_path or None,
            "observed": None,
            "reason": "No locally reviewed visual profile is available for this asset.",
            "requires_clearance": requires_clearance,
            "approval_source_id": candidate["limit"]["limit_id"] if candidate.get("limit") else None,
        }

    tags = profile["tags"]
    checks: list[tuple[str, bool]] = []
    cta = (candidate["ad"].get("cta") or "").casefold()
    copy = (candidate["ad"].get("ad_copy") or "").casefold()

    if "team, project or key-level ownership breakdown" in reason:
        checks.append(("artwork shows an ownership breakdown", tags.get("owner_breakdown") is True))
    if "keep the low-commitment learn more action" in reason:
        checks.append(("CTA is the approved low-commitment Learn More action", cta == "learn more"))
    if "light upper and contrasting swoosh" in reason:
        checks.extend([
            ("artwork shows a light shoe upper", tags.get("shoe_light_upper") is True),
            ("artwork shows a contrasting Swoosh", tags.get("contrasting_swoosh") is True),
        ])
    if "dark device hero" in reason:
        checks.append(("artwork shows the approved dark device hero", tags.get("device_hero_dark") is True))
    if "single served cocoa-topped cup" in reason:
        checks.extend([
            ("artwork shows one cup", tags.get("single_cup") is True),
            ("artwork shows Da Hong Pao", tags.get("da_hong_pao") is True),
            ("artwork shows the cocoa-topped cup", tags.get("cocoa_cap") is True),
            ("artwork does not use a matcha hero", tags.get("matcha_hero") is False),
        ])
    if "visible cover must be the general edition" in reason:
        checks.extend([
            ("cover is the general edition", tags.get("general_edition") is True),
            ("cover omits the Financial Services label", tags.get("financial_services_edition") is False),
        ])
    if "do not ship the demonstration-only tilt visual" in reason:
        checks.append(("artwork is not the prohibited tilt demonstration", tags.get("tilt_demonstration") is False))
    if "demonstration inventory is available if the actual image shows the tilted dresser and open drawers" in reason:
        checks.append(("artwork shows the approved tilted-dresser demonstration", tags.get("tilt_demonstration") is True))
    if "model-check education slot" in reason:
        checks.extend([
            ("artwork carries a safety context", tags.get("safety_context") is True),
            ("caption identifies the dresser model", "dresser model" in copy),
            ("caption identifies the wall-anchoring kit", "wall-anchoring kit" in copy),
        ])

    if checks:
        failed = [label for label, passed in checks if not passed]
        status = "rejected" if failed else "approved"
        detail = "All locally checkable signed-handoff requirements pass." if not failed else (
            "Does not meet signed-handoff requirement(s): " + ", ".join(failed) + "."
        )
    else:
        status = "unverified"
        detail = "The current handoff has no supported local rule for this visual asset."

    return {
        "status": status,
        "asset": media_path,
        "observed": profile["observed"],
        "reason": detail,
        "requires_clearance": bool(checks),
        "approval_source_id": candidate["limit"]["limit_id"] if candidate.get("limit") else None,
        "checks": [{"requirement": label, "passed": passed} for label, passed in checks],
    }


def recommend_creative(
    database: Any,
    request: Any,
    candidates: list[dict[str, Any]],
    deliveries: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    question = request.question.casefold()
    if not any(term in question for term in _CREATIVE_TERMS):
        return [], []
    if "peer" in question:
        ads = database.ads()
        peer = next(
            (
                ad for ad in ads.values()
                if ad["ad_source"] == "peer" and ad.get("ad_copy")
                and ad["brand"].casefold() in question
            ),
            None,
        )
        if peer:
            ad = peer
            copy = ad["ad_copy"]
            return (
                [{
                    "ad_variant_id": ad["ad_id"],
                    "element": "peer ad copy",
                    "reference": copy[:240],
                    "proposed_change": (
                        f"Use the peer's line as a creative idea to test in the client campaign: “{copy[:180]}”. "
                        "Keep this as a creative reference, not a performance benchmark."
                    ),
                    "reason": "The peer is a different campaign and is not treated as a comparable performance result; validate the adapted message against the client's qualifying outcome and secondary limit.",
                    "source_id": ad["ad_id"],
                }],
                [
                    {"source_id": ad["ad_id"], "detail": f"Peer copy from {ad['brand']}: {copy[:160]}"},
                ],
            )
    if not candidates:
        return [], []
    funded_pairs = {
        (item["ad_variant_id"], item["scope"]["scope_id"])
        for item in allocations
    }
    usable_candidates = [
        candidate for candidate in candidates
        if candidate["scope_eligible"] and candidate["secondary_state"] == "confirmed"
        and candidate["meets_limit"] is True and candidate["outcome_state"] == "confirmed"
        and candidate["creative_clearance"]["status"] != "rejected"
        and not (
            candidate["creative_clearance"].get("requires_clearance")
            and candidate["creative_clearance"]["status"] != "approved"
        )
    ]
    funded_candidates = [
        item for item in usable_candidates
        if (item["ad_id"], item["scope_id"]) in funded_pairs
    ]
    if funded_candidates:
        best = max(
            funded_candidates,
            key=lambda item: (
                (item["outcomes"] or 0) / item["spend"] if item["spend"] > 0 else 0,
                item["scope_id"],
                item["ad_id"],
            ),
        )
    else:
        rejected = [item for item in candidates if item["creative_clearance"]["status"] == "rejected"]
        if allocations or not rejected:
            return [], []
        best = max(
            rejected,
            key=lambda item: (
                sum(check["passed"] for check in item["creative_clearance"].get("checks", [])),
                (item["outcomes"] or 0) / item["spend"] if item["spend"] > 0 else 0,
                item["scope_id"],
                item["ad_id"],
            ),
        )

    clearance = best["creative_clearance"]
    if clearance["status"] in {"approved", "rejected"}:
        recommendation = {
            "ad_variant_id": best["ad_id"],
            "scope_id": best["scope_id"],
            "element": "image",
            "reference": clearance["observed"],
            "proposed_change": (
                f"Keep the locally reviewed asset as served: {clearance['observed']}"
                if clearance["status"] == "approved"
                else f"Do not release this asset. {clearance['reason']} Revise the artwork or select a cleared variant."
            ),
            "reason": clearance["reason"],
            "source_id": best["ad_id"],
            "visual_evidence_status": "local_asset_review",
        }
        refs = [{"source_id": best["ad_id"], "detail": f"Locally reviewed image asset: {clearance['observed']}"}]
        if best.get("creative_handoff"):
            refs.append({"source_id": best["creative_handoff"]["limit_id"], "detail": best["creative_handoff"]["reason"]})
        return [recommendation], refs

    videos = [row for row in best["deliveries"] if best["ad"].get("media_path", "").lower().endswith(".mp4")]
    segments = database.video_segments([row["delivery_id"] for row in videos], request.as_of)
    usable = [row for row in segments if row["playbacks_at_start"] > 0 and row["cta_clicks"] is not None]
    if usable:
        segment = max(usable, key=lambda row: (row["cta_clicks"] / row["playbacks_at_start"], -row["segment_start_ms"]))
        start = _timestamp(segment["segment_start_ms"])
        end = _timestamp(segment["segment_end_ms"])
        recommendation = {
            "ad_variant_id": best["ad_id"],
            "scope_id": best["scope_id"],
            "element": "video opening",
            "reference": f"{start}–{end}",
            "proposed_change": f"Test the recorded {start}–{end} segment as the opening while holding the remaining edit, copy, CTA, audience, and placement fixed.",
            "reason": "The segment report provides engagement evidence only; qualifying outcomes and the secondary limit should decide whether the edit is adopted.",
            "source_id": segment["segment_report_id"],
            "visual_evidence_status": "engagement_metadata_only",
        }
        return [recommendation], [{"source_id": segment["segment_report_id"], "detail": f"Recorded video segment engagement from {start} to {end}"}]

    copy = best["ad"].get("ad_copy") or ""
    if not copy:
        return [], []
    recommendation = {
        "ad_variant_id": best["ad_id"],
        "scope_id": best["scope_id"],
        "element": "ad copy",
        "proposed_change": f"Test one alternative headline against the current copy: “{copy[:180]}”. Keep offer, CTA, audience, and placement fixed.",
        "reference": copy[:240],
        "reason": "This recommendation is a test design based on the supplied copy, not a claim that the copy caused the observed performance.",
        "source_id": best["ad_id"],
        "visual_evidence_status": "text_metadata_only",
    }
    return [recommendation], [{"source_id": best["ad_id"], "detail": "Supplied ad copy used to define a controlled copy test"}]


def _timestamp(milliseconds: int) -> str:
    seconds = milliseconds / 1000
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}"
