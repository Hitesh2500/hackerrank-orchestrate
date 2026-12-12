from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CampaignRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


def load_requests(path: Path) -> list[CampaignRequest]:
    requests: list[CampaignRequest] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            case_id = (row.get("case_id") or "").strip()
            if not case_id:
                raise ValueError(f"{path}:{line}: missing case_id")
            if case_id in seen:
                raise ValueError(f"{path}:{line}: duplicate case_id {case_id}")
            seen.add(case_id)
            try:
                budget = float(row["budget_usd"])
                limit = float(row["secondary_limit_pct"])
                value = _optional_float(row.get("outcome_value_usd"))
                incentive = _optional_float(row.get("incentive_cost_usd"))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid numeric request field: {exc}") from exc
            if budget < 0:
                raise ValueError(f"{path}:{line}: budget must not be negative")
            if row.get("secondary_operator") not in {"<=", ">="}:
                raise ValueError(f"{path}:{line}: unsupported secondary_operator")
            for field in ("campaign_id", "question", "as_of", "objective", "success_event", "secondary_metric"):
                if not (row.get(field) or "").strip():
                    raise ValueError(f"{path}:{line}: missing {field}")
            requests.append(
                CampaignRequest(
                    case_id=case_id,
                    campaign_id=row["campaign_id"],
                    question=row["question"],
                    as_of=row["as_of"],
                    decision_deadline=row.get("decision_deadline", ""),
                    budget_usd=budget,
                    objective=row["objective"],
                    success_event=row["success_event"],
                    outcome_value_usd=value,
                    incentive_cost_usd=incentive,
                    secondary_metric=row["secondary_metric"],
                    secondary_operator=row["secondary_operator"],
                    secondary_limit_pct=limit,
                )
            )
    return requests


def _optional_float(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None
