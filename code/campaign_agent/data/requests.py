"""Load marketing request CSVs into :class:`Request` objects."""

from __future__ import annotations

import csv
from pathlib import Path

from campaign_agent.paths import DEFAULT_REQUESTS_PATH, SAMPLE_REQUESTS_PATH

from .models import Request


def _opt_str(v: str | None) -> str | None:
    v = (v or "").strip()
    return v or None


def _opt_float(v: str | None) -> float | None:
    v = _opt_str(v)
    return None if v is None else float(v)


def _row_to_request(row: dict[str, str], is_sample: bool) -> Request:
    return Request(
        case_id=row["case_id"].strip(),
        campaign_id=row["campaign_id"].strip(),
        question=row["question"],
        as_of=row["as_of"].strip(),
        decision_deadline=_opt_str(row["decision_deadline"]),
        budget_usd=float(row["budget_usd"]),
        objective=row["objective"].strip(),
        success_event=row["success_event"].strip(),
        outcome_value_usd=_opt_float(row["outcome_value_usd"]),
        incentive_cost_usd=_opt_float(row["incentive_cost_usd"]),
        secondary_metric=row["secondary_metric"].strip(),
        secondary_operator=row["secondary_operator"].strip(),
        secondary_limit_pct=float(row["secondary_limit_pct"]),
        is_sample=is_sample,
    )


def load_requests(path: Path | str, is_sample: bool | None = None) -> list[Request]:
    """Load a request CSV. ``is_sample`` defaults to True iff the file is the sample file."""
    p = Path(path)
    if is_sample is None:
        is_sample = p.name == SAMPLE_REQUESTS_PATH.name
    with p.open(newline="", encoding="utf-8") as f:
        return [_row_to_request(r, is_sample) for r in csv.DictReader(f)]


def load_all_requests() -> dict[str, Request]:
    """Scored + sample requests keyed by case_id."""
    out: dict[str, Request] = {}
    for r in load_requests(DEFAULT_REQUESTS_PATH, False) + load_requests(SAMPLE_REQUESTS_PATH, True):
        out[r.case_id] = r
    return out
