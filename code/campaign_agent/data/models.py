"""Frozen dataclasses mirroring dataset tables/CSV columns."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str | None
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    is_sample: bool = False


@dataclass(frozen=True, slots=True)
class Scope:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: float | None


@dataclass(frozen=True, slots=True)
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: str
    brand: str


@dataclass(frozen=True, slots=True)
class Delivery:
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True, slots=True)
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None


@dataclass(frozen=True, slots=True)
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: str
    settles_on: str | None


@dataclass(frozen=True, slots=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str


@dataclass(frozen=True, slots=True)
class ABTestRow:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True, slots=True)
class VideoSegment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: str
