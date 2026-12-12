from __future__ import annotations

import sqlite3
import re
from pathlib import Path
from typing import Any


class CampaignDatabase:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.connections: dict[str, sqlite3.Connection] = {}
        self.brief_cache: dict[str, str] = {}

    def campaign_brief(self, campaign_id: str) -> str:
        if campaign_id not in self.brief_cache:
            brief_dir = self.dataset_dir / "campaign_briefs"
            for path in brief_dir.glob("*.md"):
                text = path.read_text(encoding="utf-8")
                if re.search(rf"`{re.escape(campaign_id)}`", text):
                    self.brief_cache[campaign_id] = text
                    break
            else:
                raise FileNotFoundError(f"No campaign brief found for {campaign_id} in {brief_dir}")
        return self.brief_cache[campaign_id]

    def close(self) -> None:
        for connection in self.connections.values():
            connection.close()
        self.connections.clear()

    def __enter__(self) -> "CampaignDatabase":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def rows(self, database: str, table: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        connection = self._connection(database)
        cursor = connection.execute(sql, params)
        names = [column[0] for column in cursor.description or ()]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def _connection(self, database: str) -> sqlite3.Connection:
        if database not in self.connections:
            path = self.dataset_dir / f"{database}.sqlite"
            if not path.is_file():
                raise FileNotFoundError(f"Required challenge database not found: {path}")
            uri = path.resolve().as_uri() + "?mode=ro"
            self.connections[database] = sqlite3.connect(uri, uri=True)
        return self.connections[database]

    def scopes(self, case_id: str) -> list[dict[str, Any]]:
        return self.rows("case_scopes", "case_scopes", "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,))

    def deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        marks = ",".join("?" for _ in scope_ids)
        return self.rows(
            "delivery_report",
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({marks}) AND delivery_date <= ? "
            "ORDER BY delivery_date, delivery_id",
            (*scope_ids, as_of),
        )

    def ads(self) -> dict[str, dict[str, Any]]:
        return {row["ad_id"]: row for row in self.rows("ads", "ads", "SELECT * FROM ads")}

    def limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        marks = ",".join("?" for _ in scope_ids)
        return self.rows(
            "ad_limits",
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({marks}) AND effective_on <= ? AND reported_on <= ? "
            "ORDER BY effective_on, reported_on, limit_id",
            (*scope_ids, as_of, as_of),
        )

    def outcome_reports(self, delivery_ids: list[str], event: str, as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        marks = ",".join("?" for _ in delivery_ids)
        return self.rows(
            "outcome_reports",
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({marks}) AND event = ? ORDER BY reported_on, report_id",
            (*delivery_ids, event),
        )

    def all_outcome_reports(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        marks = ",".join("?" for _ in delivery_ids)
        return self.rows(
            "outcome_reports",
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({marks}) ORDER BY reported_on, report_id",
            tuple(delivery_ids),
        )

    def secondary_reports(self, delivery_ids: list[str], metric: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        marks = ",".join("?" for _ in delivery_ids)
        return self.rows(
            "secondary_reports",
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({marks}) AND metric = ? ORDER BY reported_on, report_id",
            (*delivery_ids, metric),
        )

    def video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        marks = ",".join("?" for _ in delivery_ids)
        return self.rows(
            "video_segment_metrics",
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({marks}) AND reported_on <= ? "
            "ORDER BY segment_start_ms, segment_end_ms",
            (*delivery_ids, as_of),
        )

    def ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        marks = ",".join("?" for _ in delivery_ids)
        return self.rows(
            "ab_tests",
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE delivery_id IN ({marks}) AND reported_on <= ? "
            "ORDER BY comparison_id, arm_id, delivery_id",
            (*delivery_ids, as_of),
        )
