from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Mapping


@dataclass(frozen=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: str
    success_event: str
    outcome_value_usd: Decimal | None
    incentive_cost_usd: Decimal | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: Decimal


@dataclass(frozen=True)
class CampaignBrief:
    campaign_id: str
    source_file: str
    text: str


@dataclass(frozen=True)
class Dataset:
    requests: tuple[MarketingRequest, ...]
    requests_by_case: Mapping[str, MarketingRequest]
    briefs: Mapping[str, CampaignBrief]
    tables: Mapping[str, tuple[dict[str, Any], ...]]

    def table(self, name: str) -> tuple[dict[str, Any], ...]:
        try:
            return self.tables[name]
        except KeyError as exc:
            raise KeyError(f"Dataset table is not loaded: {name}") from exc


@dataclass(frozen=True)
class CaseEvidence:
    request: MarketingRequest
    brief: CampaignBrief
    case_scopes: tuple[dict[str, Any], ...]
    related_scopes: tuple[dict[str, Any], ...]
    ads: tuple[dict[str, Any], ...]
    deliveries: tuple[dict[str, Any], ...]
    outcome_reports: tuple[dict[str, Any], ...]
    secondary_reports: tuple[dict[str, Any], ...]
    ad_limits: tuple[dict[str, Any], ...]
    ab_tests: tuple[dict[str, Any], ...]
    video_segments: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def json_safe(value: Any) -> Any:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value
