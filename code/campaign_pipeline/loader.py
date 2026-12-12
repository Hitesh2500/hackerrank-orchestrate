from __future__ import annotations

import csv
import re
import sqlite3
from contextlib import closing
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .models import CampaignBrief, Dataset, MarketingRequest


REQUEST_FIELDS = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)

DATABASE_TABLES = {
    "ads.sqlite": "ads",
    "case_scopes.sqlite": "case_scopes",
    "delivery_report.sqlite": "delivery_report",
    "outcome_reports.sqlite": "outcome_reports",
    "secondary_reports.sqlite": "secondary_reports",
    "ad_limits.sqlite": "ad_limits",
    "ab_tests.sqlite": "ab_tests",
    "video_segment_metrics.sqlite": "video_segment_metrics",
}

TABLE_ORDER_COLUMNS = {
    "ads": ("ad_id",),
    "case_scopes": ("scope_id",),
    "delivery_report": ("delivery_id",),
    "outcome_reports": ("report_id",),
    "secondary_reports": ("report_id",),
    "ad_limits": ("limit_id",),
    "ab_tests": ("comparison_id", "arm_id", "delivery_id"),
    "video_segment_metrics": ("segment_report_id",),
}

_CAMPAIGN_ID = re.compile(
    r"^\s*-\s+\*\*Campaign ID\*\*\s+`([^`]+)`\s*$", re.MULTILINE
)


def _required_text(row: dict[str, str], field: str, line_number: int) -> str:
    value = row.get(field)
    if value is None or not value.strip():
        raise ValueError(f"Request row {line_number} has an empty {field}")
    return value.strip()


def _parse_decimal(
    value: str | None, *, field: str, line_number: int, optional: bool = False
) -> Decimal | None:
    if value is None or not value.strip():
        if optional:
            return None
        raise ValueError(f"Request row {line_number} has an empty {field}")
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation as exc:
        raise ValueError(
            f"Request row {line_number} has invalid {field}: {value!r}"
        ) from exc
    if not parsed.is_finite():
        raise ValueError(f"Request row {line_number} has non-finite {field}")
    return parsed


def _parse_date(value: str, *, field: str, line_number: int) -> date:
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(
            f"Request row {line_number} has invalid {field}: {value!r}"
        ) from exc


def _load_requests(path: Path) -> tuple[MarketingRequest, ...]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != REQUEST_FIELDS:
            raise ValueError(
                f"Unexpected request header in {path}: {reader.fieldnames!r}"
            )

        requests: list[MarketingRequest] = []
        seen_case_ids: set[str] = set()
        for line_number, raw_row in enumerate(reader, start=2):
            row = {key: value for key, value in raw_row.items() if key is not None}
            case_id = _required_text(row, "case_id", line_number)
            if case_id in seen_case_ids:
                raise ValueError(f"Duplicate case_id in requests: {case_id}")
            seen_case_ids.add(case_id)

            requests.append(
                MarketingRequest(
                    case_id=case_id,
                    campaign_id=_required_text(row, "campaign_id", line_number),
                    question=_required_text(row, "question", line_number),
                    as_of=_parse_date(
                        _required_text(row, "as_of", line_number),
                        field="as_of",
                        line_number=line_number,
                    ),
                    decision_deadline=_parse_date(
                        _required_text(row, "decision_deadline", line_number),
                        field="decision_deadline",
                        line_number=line_number,
                    ),
                    budget_usd=_parse_decimal(
                        row.get("budget_usd"),
                        field="budget_usd",
                        line_number=line_number,
                    ),
                    objective=_required_text(row, "objective", line_number),
                    success_event=_required_text(row, "success_event", line_number),
                    outcome_value_usd=_parse_decimal(
                        row.get("outcome_value_usd"),
                        field="outcome_value_usd",
                        line_number=line_number,
                        optional=True,
                    ),
                    incentive_cost_usd=_parse_decimal(
                        row.get("incentive_cost_usd"),
                        field="incentive_cost_usd",
                        line_number=line_number,
                        optional=True,
                    ),
                    secondary_metric=_required_text(
                        row, "secondary_metric", line_number
                    ),
                    secondary_operator=_required_text(
                        row, "secondary_operator", line_number
                    ),
                    secondary_limit_pct=_parse_decimal(
                        row.get("secondary_limit_pct"),
                        field="secondary_limit_pct",
                        line_number=line_number,
                    ),
                )
            )

    if not requests:
        raise ValueError(f"No requests found in {path}")
    return tuple(requests)


def _load_briefs(directory: Path) -> dict[str, CampaignBrief]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Campaign brief directory not found: {directory}")

    briefs: dict[str, CampaignBrief] = {}
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = _CAMPAIGN_ID.search(text)
        if match is None:
            raise ValueError(f"Campaign ID not found in brief: {path}")
        campaign_id = match.group(1)
        if campaign_id in briefs:
            raise ValueError(f"Duplicate campaign brief for {campaign_id}")
        briefs[campaign_id] = CampaignBrief(
            campaign_id=campaign_id,
            source_file=path.name,
            text=text,
        )
    return briefs


def _load_sqlite_table(path: Path, table_name: str) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")

    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if table_name not in tables:
            raise ValueError(f"Table {table_name!r} not found in {path}")
        order_by = ", ".join(
            f'"{column}"' for column in TABLE_ORDER_COLUMNS[table_name]
        )
        rows = connection.execute(
            f'SELECT * FROM "{table_name}" ORDER BY {order_by}'
        )
        return tuple(dict(row) for row in rows)


def load_dataset(
    dataset_dir: Path | str | None = None,
    *,
    request_filename: str = "marketing_requests.csv",
) -> Dataset:
    """Load request, brief, and SQLite evidence without modifying source files."""
    if dataset_dir is None:
        dataset_dir = Path(__file__).resolve().parents[2] / "dataset"
    dataset_path = Path(dataset_dir).resolve()

    requests = _load_requests(dataset_path / request_filename)
    briefs = _load_briefs(dataset_path / "campaign_briefs")
    missing_briefs = sorted(
        {request.campaign_id for request in requests} - briefs.keys()
    )
    if missing_briefs:
        raise ValueError(f"Missing campaign briefs for: {', '.join(missing_briefs)}")

    tables = {
        table_name: _load_sqlite_table(dataset_path / filename, table_name)
        for filename, table_name in DATABASE_TABLES.items()
    }

    return Dataset(
        requests=requests,
        requests_by_case={request.case_id: request for request in requests},
        briefs=briefs,
        tables=tables,
    )
