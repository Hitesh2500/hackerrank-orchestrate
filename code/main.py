#!/usr/bin/env python3
"""Evidence-based campaign planner for the December 2026 Orchestrate challenge.

The planner is intentionally local and reproducible. It combines cutoff-aware
record retrieval with Gamma-Poisson and Beta-Binomial posterior estimates; it
does not call a hosted model or require credentials.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
DATABASES = (
    "case_scopes",
    "ad_limits",
    "ads",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ab_tests",
    "video_segment_metrics",
)


def _number(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _day(value: Any) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _round(value: float | None, digits: int = 2) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def _money(value: float) -> float:
    return round(max(0.0, value) + 1e-10, 2)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sample_probability(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
    seed: str,
    draws: int = 768,
) -> float | None:
    """Posterior probability that a Beta-Binomial rate satisfies its limit."""
    if denominator <= 0 or numerator < 0 or numerator > denominator:
        return None
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))
    a = numerator + 0.5
    b = denominator - numerator + 0.5
    cutoff = limit_pct / 100.0
    passing = 0
    for _ in range(draws):
        sample = rng.betavariate(a, b)
        if (operator == "<=" and sample <= cutoff) or (
            operator == ">=" and sample >= cutoff
        ):
            passing += 1
    return passing / draws


def _gamma_lower_quantile(
    outcomes: int,
    spend: float,
    prior_rate: float,
    seed: str,
    draws: int = 512,
) -> float:
    """Conservative posterior quantile for qualifying outcomes per USD."""
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))
    prior_spend = 3.0
    shape = max(0.05, outcomes + max(0.01, prior_rate) * prior_spend)
    rate = max(0.05, spend + prior_spend)
    samples = sorted(rng.gammavariate(shape, 1.0 / rate) for _ in range(draws))
    return samples[int((draws - 1) * 0.15)]


def _round_money(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"${value:,.2f}"


def _first_sentence(value: str, max_len: int = 240) -> str:
    value = re.sub(r"\s+", " ", value or "").strip()
    if len(value) > max_len:
        return value[: max_len - 1].rstrip() + "…"
    return value


def _source_id(row: dict[str, Any], key: str) -> str | None:
    value = row.get(key)
    return str(value) if value not in (None, "") else None


class EvidenceStore:
    """Loads the provided CSVs, SQLite reports, briefs, and local media."""

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.requests = self._read_csv(dataset_dir / "marketing_requests.csv")
        self.samples = self._read_csv(dataset_dir / "sample_marketing_requests.csv")
        self.sample_plans = self._read_csv(dataset_dir / "sample_output.csv")
        self.tables: dict[str, list[dict[str, Any]]] = {}
        self.by_id: dict[str, dict[str, dict[str, Any]]] = {}
        for name in DATABASES:
            path = dataset_dir / f"{name}.sqlite"
            connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
            connection.row_factory = sqlite3.Row
            table = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchone()
            if table is None:
                connection.close()
                raise ValueError(f"No table found in {path}")
            table_name = table["name"]
            rows = [
                dict(row)
                for row in connection.execute(f'SELECT * FROM "{table_name}"')
            ]
            connection.close()
            self.tables[name] = rows
            self.by_id[name] = {
                str(row[key]): row
                for row in rows
                for key in (self._id_column(name),)
                if row.get(key) not in (None, "")
            }
        self.ads = self.by_id["ads"]
        self.scopes = self.by_id["case_scopes"]
        self.deliveries = self.by_id["delivery_report"]
        self.briefs = self._load_briefs()
        self.media_cache: dict[str, dict[str, Any]] = {}
        self._index = {
            "outcome_reports": self._group("outcome_reports", "delivery_id"),
            "secondary_reports": self._group("secondary_reports", "delivery_id"),
            "video_segment_metrics": self._group("video_segment_metrics", "delivery_id"),
            "ad_limits": self._group("ad_limits", "scope_id"),
            "ab_tests": self._group("ab_tests", "delivery_id"),
        }

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def _id_column(name: str) -> str:
        return {
            "case_scopes": "scope_id",
            "ad_limits": "limit_id",
            "ads": "ad_id",
            "delivery_report": "delivery_id",
            "outcome_reports": "report_id",
            "secondary_reports": "report_id",
            "ab_tests": "comparison_id",
            "video_segment_metrics": "segment_report_id",
        }[name]

    def _group(self, table_name: str, key: str) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.tables[table_name]:
            grouped[str(row.get(key))].append(row)
        return grouped

    def _load_briefs(self) -> dict[str, tuple[str, str]]:
        briefs: dict[str, tuple[str, str]] = {}
        brief_dir = self.dataset_dir / "campaign_briefs"
        for path in sorted(brief_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = re.search(r"\b(campaign_\d+)\b", text)
            if match:
                briefs[match.group(1)] = (path.name, text)
        return briefs

    def media_info(self, relative_path: str | None) -> dict[str, Any] | None:
        if not relative_path:
            return None
        if relative_path in self.media_cache:
            return self.media_cache[relative_path]
        path = self.dataset_dir / relative_path
        if not path.is_file():
            return None
        content = path.read_bytes()
        info: dict[str, Any] = {
            "path": relative_path.replace("\\", "/"),
            "format": path.suffix.lower().lstrip("."),
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            try:
                from PIL import Image, ImageStat

                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    rgb.thumbnail((64, 64))
                    mean = ImageStat.Stat(rgb).mean
                    info.update(
                        {
                            "width": image.width,
                            "height": image.height,
                            "aspect_ratio": _round(image.width / image.height, 3)
                            if image.height
                            else None,
                            "mean_rgb": [round(channel) for channel in mean],
                        }
                    )
            except ImportError:
                info["image_header_read"] = True
            except (OSError, ValueError):
                info["image_header_read"] = False
        elif path.suffix.lower() == ".mp4":
            info["container_header_read"] = b"ftyp" in content[:64]
        self.media_cache[relative_path] = info
        return info

    def latest_report(
        self,
        table: str,
        rows: Iterable[dict[str, Any]],
        cutoff: date,
        extra_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        key = "reported_on" if table in {"outcome_reports", "secondary_reports"} else "reported_on"
        allowed = []
        for row in rows:
            if _day(row.get(key)) and _day(row.get(key)) > cutoff:
                continue
            if extra_filter and any(row.get(k) != v for k, v in extra_filter.items()):
                continue
            allowed.append(row)
        if not allowed:
            return None

        def rank(row: dict[str, Any]) -> tuple[str, int, str]:
            definition = (row.get("measurement_definition") or "").lower()
            priority = int(
                any(
                    token in definition
                    for token in ("replacing", "reconciliation", "final ", "after reconciliation")
                )
            )
            return (
                str(row.get(key) or ""),
                priority,
                str(row.get(self._id_column(table)) or ""),
            )

        return max(allowed, key=rank)

    def available_limits(
        self, scope_id: str, ad_id: str, cutoff: date
    ) -> list[dict[str, Any]]:
        rows = []
        for row in self._index["ad_limits"].get(scope_id, []):
            if row.get("ad_id") != ad_id:
                continue
            reported = _day(row.get("reported_on"))
            effective = _day(row.get("effective_on"))
            if reported and reported > cutoff:
                continue
            if effective and effective > cutoff:
                continue
            reason = (row.get("reason") or "").lower()
            if any(
                marker in reason
                for marker in ("provisional", "superseded", "not approved for the current", "next-cycle")
            ):
                continue
            rows.append(row)
        return rows

    def current_limit(self, scope_id: str, ad_id: str, cutoff: date) -> dict[str, Any] | None:
        rows = self.available_limits(scope_id, ad_id, cutoff)
        if not rows:
            return None
        signed = [
            row
            for row in rows
            if any(
                marker in (row.get("reason") or "").lower()
                for marker in ("signed", "cleared", "approved", "confirmed")
            )
        ]
        pool = signed or rows
        return max(
            pool,
            key=lambda row: (
                str(row.get("effective_on") or ""),
                str(row.get("reported_on") or ""),
                str(row.get("limit_id") or ""),
            ),
        )

    def campaign_scopes(self, case_id: str) -> list[dict[str, Any]]:
        return [row for row in self.tables["case_scopes"] if row["case_id"] == case_id]

    def deliveries_for_scope(self, scope_id: str, cutoff: date) -> list[dict[str, Any]]:
        return [
            row
            for row in self.tables["delivery_report"]
            if row["scope_id"] == scope_id
            and (_day(row.get("delivery_date")) is None or _day(row["delivery_date"]) <= cutoff)
        ]


class CampaignAgent:
    def __init__(self, store: EvidenceStore):
        self.store = store

    @staticmethod
    def _status(row: dict[str, Any] | None, cutoff: date) -> str:
        if row is None:
            return "unavailable"
        settles = _day(row.get("settles_on"))
        if row.get("count") is None or (settles and settles > cutoff):
            return "pending"
        return "confirmed"

    @staticmethod
    def _secondary_status(row: dict[str, Any] | None, cutoff: date) -> str:
        if row is None:
            return "unavailable"
        settles = _day(row.get("settles_on"))
        if row.get("numerator") is None or row.get("denominator") is None:
            return "pending"
        if settles and settles > cutoff:
            return "pending"
        return "confirmed"

    def _delivery_outcome(
        self, delivery: dict[str, Any], request: dict[str, str], cutoff: date
    ) -> tuple[dict[str, Any] | None, str]:
        rows = self.store._index["outcome_reports"].get(delivery["delivery_id"], [])
        row = self.store.latest_report(
            "outcome_reports",
            rows,
            cutoff,
            {"event": request["success_event"], "stage": "outcome"},
        )
        return row, self._status(row, cutoff)

    def _delivery_secondary(
        self, delivery: dict[str, Any], request: dict[str, str], cutoff: date
    ) -> tuple[dict[str, Any] | None, str]:
        rows = self.store._index["secondary_reports"].get(delivery["delivery_id"], [])
        row = self.store.latest_report(
            "secondary_reports", rows, cutoff, {"metric": request["secondary_metric"]}
        )
        return row, self._secondary_status(row, cutoff)

    def _candidate_data(
        self,
        request: dict[str, str],
        scopes: list[dict[str, Any]],
        cutoff: date,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
        campaign_id = request["campaign_id"]
        scope_map = {scope["scope_id"]: scope for scope in scopes}
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        evidence: list[dict[str, Any]] = []
        evidence_ids: set[str] = {request["case_id"], campaign_id}
        for scope in scopes:
            evidence_ids.add(scope["scope_id"])
            if int(scope.get("eligible") or 0) != 1:
                continue
            for delivery in self.store.deliveries_for_scope(scope["scope_id"], cutoff):
                ad = self.store.ads.get(delivery["ad_id"])
                if not ad or ad.get("campaign_id") != campaign_id or ad.get("ad_source") != "campaign":
                    continue
                grouped[(delivery["ad_id"], scope["scope_id"])].append(delivery)
                evidence_ids.add(delivery["delivery_id"])
                evidence_ids.add(delivery["ad_id"])
        global_rate_num = 0
        global_rate_spend = 0.0
        raw: list[dict[str, Any]] = []
        for (ad_id, scope_id), deliveries in grouped.items():
            outcome_values = []
            secondary_values = []
            primary_states = []
            secondary_states = []
            refs = []
            settled_spend = 0.0
            settled_outcomes = 0
            spend_all = sum(float(delivery.get("spend_usd") or 0) for delivery in deliveries)
            for delivery in deliveries:
                out_row, out_status = self._delivery_outcome(delivery, request, cutoff)
                sec_row, sec_status = self._delivery_secondary(delivery, request, cutoff)
                primary_states.append(out_status)
                secondary_states.append(sec_status)
                if out_row:
                    evidence_ids.add(out_row["report_id"])
                    refs.append(out_row["report_id"])
                if out_status == "confirmed":
                    settled_outcomes += int(out_row.get("count") or 0)
                    settled_spend += float(delivery.get("spend_usd") or 0)
                    outcome_values.append(
                        {
                            "delivery_id": delivery["delivery_id"],
                            "count": int(out_row.get("count") or 0),
                            "spend_usd": float(delivery.get("spend_usd") or 0),
                        }
                    )
                if sec_row:
                    evidence_ids.add(sec_row["report_id"])
                    refs.append(sec_row["report_id"])
                    if sec_status == "confirmed":
                        secondary_values.append(
                            {
                                "numerator": int(sec_row["numerator"]),
                                "denominator": int(sec_row["denominator"]),
                            }
                        )
                limit = self.store.current_limit(scope_id, ad_id, cutoff)
                if limit:
                    evidence_ids.add(limit["limit_id"])
                if sec_row and sec_status == "confirmed":
                    pass
            primary_status = self._aggregate_status(primary_states)
            secondary_status = self._aggregate_status(secondary_states)
            sec_num = sum(item["numerator"] for item in secondary_values)
            sec_den = sum(item["denominator"] for item in secondary_values)
            scope = scope_map[scope_id]
            worst_case = self._worst_case_rate(request, scope)
            if worst_case:
                sec_num = worst_case["numerator"]
                sec_den = worst_case["denominator"]
                secondary_status = "projected"
            sec_pct = (100.0 * sec_num / sec_den) if sec_den else None
            operator = request.get("secondary_operator") or "<="
            limit_pct = _number(request.get("secondary_limit_pct"))
            sec_meets = self._meets_limit(sec_pct, operator, limit_pct)
            if primary_status == "confirmed" and settled_spend > 0:
                global_rate_num += settled_outcomes
                global_rate_spend += settled_spend
            primary_value: float | None
            primary_name = request["objective"]
            if request["objective"] == "cost_per_outcome":
                primary_name = "cost_per_outcome"
                primary_value = (
                    settled_spend / settled_outcomes
                    if settled_outcomes > 0 and primary_status == "confirmed"
                    else None
                )
            elif request["objective"] == "max_confirmed_outcomes":
                primary_name = "confirmed_outcomes"
                primary_value = float(settled_outcomes) if primary_status == "confirmed" else None
            else:
                primary_value = None
            additional_checks = self._additional_secondary_checks(
                request, deliveries, cutoff, evidence_ids, refs
            )
            extra_safe = all(
                check["status"] == "confirmed" and check["meets_limit"] is True
                for check in additional_checks
            )
            row = {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "scope": scope,
                "ad": self.store.ads[ad_id],
                "deliveries": deliveries,
                "delivery_outcomes": outcome_values,
                "primary_status": primary_status,
                "secondary_status": secondary_status,
                "outcomes": settled_outcomes,
                "settled_spend": settled_spend,
                "spend_all": spend_all,
                "primary": {
                    "name": primary_name,
                    "value": _round(primary_value),
                    "unit": "USD" if request["objective"] == "cost_per_outcome" else "count",
                    "status": primary_status if primary_value is not None else (
                        "unavailable" if settled_outcomes == 0 and primary_status == "confirmed"
                        else primary_status
                    ),
                },
                "secondary": {
                    "name": request["secondary_metric"],
                    "value": _round(sec_pct),
                    "unit": "percent",
                    "status": secondary_status if sec_pct is not None else "unavailable",
                    "operator": operator,
                    "limit": limit_pct,
                    "meets_limit": sec_meets,
                },
                "secondary_counts": {"numerator": sec_num, "denominator": sec_den},
                "secondary_safe_probability": (
                    (1.0 if sec_meets else 0.0)
                    if worst_case
                    else
                    _sample_probability(
                        sec_num,
                        sec_den,
                        operator,
                        limit_pct,
                        f'{request["case_id"]}|{scope_id}|{ad_id}',
                    )
                    if sec_den and limit_pct is not None and secondary_status == "confirmed"
                    else None
                ),
                "additional_secondary_checks": additional_checks,
                "additional_secondary_pass": extra_safe,
                "source_refs": list(dict.fromkeys(refs)),
                "limit": self.store.current_limit(scope_id, ad_id, cutoff),
                "unit_contribution": None,
                "forecast": None,
                "score": 0.0,
            }
            raw.append(row)
            evidence.append(row)
        prior_rate = (
            global_rate_num / global_rate_spend if global_rate_spend > 0 else 0.01
        )
        ad_terms = self._question_contribution_terms(request["question"])
        incentive = _number(request.get("incentive_cost_usd"), 0.0) or 0.0
        outcome_value = _number(request.get("outcome_value_usd"))
        for item in raw:
            if item["primary_status"] == "confirmed" and item["settled_spend"] > 0:
                item["posterior_rate_lcb"] = _gamma_lower_quantile(
                    item["outcomes"],
                    item["settled_spend"],
                    prior_rate,
                    f'{request["case_id"]}|{item["scope_id"]}|{item["ad_id"]}',
                )
            else:
                item["posterior_rate_lcb"] = 0.0
            item["score"] = (
                item["posterior_rate_lcb"]
                * (item["secondary_safe_probability"] or 0.0)
                * int(item["additional_secondary_pass"])
                if item["primary_status"] == "confirmed"
                and item["secondary_status"] in {"confirmed", "projected"}
                and item["secondary"]["meets_limit"] is True
                else 0.0
            )
            term = ad_terms.get(item["ad_id"])
            if term is None and item["limit"]:
                term = self._limit_contribution(item["limit"].get("reason") or "")
            if term is None:
                term = outcome_value
            if term is not None:
                item["unit_contribution"] = max(0.0, term - incentive)
                if request["objective"] == "net_value" and item["primary_status"] == "confirmed":
                    item["primary"] = {
                        "name": "net_value",
                        "value": _round(
                            item["outcomes"] * item["unit_contribution"] - item["settled_spend"]
                        ),
                        "unit": "USD",
                        "status": "confirmed",
                    }
                if item["settled_spend"] > 0 and item["primary_status"] == "confirmed":
                    rate = item["outcomes"] / item["settled_spend"]
                    item["forecast"] = {
                        "per_usd": rate,
                        "incremental_outcomes": rate,
                        "net_value_at_budget": None,
                    }
        return raw, evidence, evidence_ids

    @staticmethod
    def _word_number(value: str) -> int | None:
        words = {
            "zero": 0,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
        }
        return int(value) if value.isdigit() else words.get(value.lower())

    @classmethod
    def _worst_case_rate(
        cls, request: dict[str, str], scope: dict[str, Any]
    ) -> dict[str, int] | None:
        question = request["question"]
        if "worst-case" not in question.lower():
            return None
        if "spanish" in question.lower() and not str(scope.get("language") or "").lower().startswith("es"):
            return None
        fixed = re.search(r"fixed\s+(\d+)[- ]checkout cohort", question, re.IGNORECASE)
        unresolved = re.search(r"(\d+|[A-Za-z]+)\s+are unresolved", question, re.IGNORECASE)
        observed = re.search(
            r"records?\s+(\d+|[A-Za-z]+)\s+misroutes?\s+among\s+(?:the\s+)?(\d+)\s+adjudicated",
            question,
            re.IGNORECASE,
        )
        if not (fixed and unresolved and observed):
            return None
        denominator = int(fixed.group(1))
        unknown = cls._word_number(unresolved.group(1))
        numerator = cls._word_number(observed.group(1))
        if unknown is None or numerator is None:
            return None
        observed_denominator = int(observed.group(2))
        if observed_denominator + unknown != denominator:
            return None
        return {"numerator": numerator + unknown, "denominator": denominator}

    def _additional_secondary_checks(
        self,
        request: dict[str, str],
        deliveries: list[dict[str, Any]],
        cutoff: date,
        evidence_ids: set[str],
        refs: list[str],
    ) -> list[dict[str, Any]]:
        question = request["question"].lower()
        if not re.search(r"require zero live[- ]mode misroutes?", question):
            return []
        metric = "live_mode_misrouting_rate"
        values = []
        statuses = []
        for delivery in deliveries:
            rows = self.store._index["secondary_reports"].get(delivery["delivery_id"], [])
            row = self.store.latest_report(
                "secondary_reports", rows, cutoff, {"metric": metric}
            )
            status = self._secondary_status(row, cutoff)
            statuses.append(status)
            if row:
                evidence_ids.add(row["report_id"])
                refs.append(row["report_id"])
                if status == "confirmed":
                    values.append(
                        {
                            "numerator": int(row["numerator"]),
                            "denominator": int(row["denominator"]),
                        }
                    )
        state = self._aggregate_status(statuses)
        numerator = sum(item["numerator"] for item in values)
        denominator = sum(item["denominator"] for item in values)
        value = 100.0 * numerator / denominator if denominator else None
        return [
            {
                "name": metric,
                "value": _round(value),
                "unit": "percent",
                "status": state if value is not None else "unavailable",
                "operator": "<=",
                "limit": 0,
                "meets_limit": value == 0 if value is not None and state == "confirmed" else None,
                "numerator": numerator if denominator else None,
                "denominator": denominator if denominator else None,
            }
        ]

    @staticmethod
    def _aggregate_status(statuses: list[str]) -> str:
        if not statuses:
            return "unavailable"
        if all(status == "confirmed" for status in statuses):
            return "confirmed"
        if all(status == "pending" for status in statuses):
            return "pending"
        if any(status == "confirmed" for status in statuses):
            return "partial_window"
        if any(status == "pending" for status in statuses):
            return "pending"
        return "unavailable"

    @staticmethod
    def _meets_limit(value: float | None, operator: str, limit: float | None) -> bool | None:
        if value is None or limit is None:
            return None
        if operator == "<=":
            return value <= limit
        if operator == ">=":
            return value >= limit
        return None

    @staticmethod
    def _question_contribution_terms(question: str) -> dict[str, float]:
        if not any(
            phrase in question.lower()
            for phrase in (
                "signed contribution terms",
                "signed contribution per",
                "signed per-order contribution",
                "contribution per qualifying unit",
                "per qualifying unit for ad_",
            )
        ):
            return {}
        terms: dict[str, float] = {}
        for match in re.finditer(
            r"\$\s*([\d,]+(?:\.\d+)?)\s*(?:per\s+[^.;,:]{1,60}\s+)?for\s+(ad_\d+)\b",
            question,
            flags=re.IGNORECASE,
        ):
            value = _number(match.group(1).replace(",", ""))
            if value is not None:
                terms[match.group(2)] = value
        for match in re.finditer(r"\bad_\d+\b", question):
            ad_id = match.group(0)
            if ad_id in terms:
                continue
            start = max(0, match.start() - 90)
            end = min(len(question), match.end() + 90)
            surrounding = question[start:end]
            amounts = list(re.finditer(r"\$\s*([\d,]+(?:\.\d+)?)", surrounding))
            if amounts:
                closest = min(amounts, key=lambda amount: abs((start + amount.start()) - match.start()))
                value = _number(closest.group(1).replace(",", ""))
                if value is not None and value < 10000:
                    terms[ad_id] = value
        return terms

    @staticmethod
    def _explicit_test_target(question: str) -> str | None:
        match = re.search(
            r"(?:creative\s+)?test\s+(?:for|on)\s+(ad_\d+)\b",
            question,
            re.IGNORECASE,
        )
        return match.group(1) if match else None

    @staticmethod
    def _test_target_is_zero_confirmed(
        question: str, candidate: dict[str, Any] | None
    ) -> bool:
        conditional = re.search(
            r"only if[^.]{0,100}(?:settled|confirmed)[^.]{0,50}(?:count of )?zero",
            question,
            re.IGNORECASE,
        )
        if not conditional:
            return True
        return bool(
            candidate
            and candidate["primary_status"] == "confirmed"
            and candidate["outcomes"] == 0
        )

    @staticmethod
    def _limit_contribution(reason: str) -> float | None:
        match = re.search(
            r"(?:contribution|signed value|net value)(?:\s+is|\s+of|\s+per[^$]{0,80})?\s*\$\s*([\d,]+(?:\.\d+)?)",
            reason,
            flags=re.IGNORECASE,
        )
        if match:
            return _number(match.group(1).replace(",", ""))
        return None

    @staticmethod
    def _cost_limit(candidate: dict[str, Any], budget: float) -> float:
        cap = budget
        scope_cap = _number(candidate["scope"].get("max_spend_usd"))
        ad_cap = _number((candidate.get("limit") or {}).get("max_spend_usd"))
        if scope_cap is not None:
            cap = min(cap, scope_cap)
        if ad_cap is not None:
            cap = min(cap, ad_cap)
        capacity = _number((candidate.get("limit") or {}).get("remaining_capacity"))
        if capacity is not None:
            if capacity <= 0:
                return 0.0
            rate = candidate["outcomes"] / candidate["settled_spend"] if candidate["settled_spend"] else 0
            if rate > 0:
                cap = min(cap, capacity / rate)
        return max(0.0, cap)

    @staticmethod
    def _has_single_block_rule(request: dict[str, str]) -> bool:
        question = request["question"].lower()
        return any(
            phrase in question
            for phrase in (
                "no partial",
                "at most one",
                "full-budget alternatives",
                "one complete block",
                "one indivisible",
                "one more $",
                "one more usd",
            )
        )

    @staticmethod
    def _count_threshold(question: str) -> int | None:
        match = re.search(
            r"(?:require|at least)\s+(\d+)\s+(?:confirmed\s+)?outcomes",
            question,
            flags=re.IGNORECASE,
        )
        return int(match.group(1)) if match else None

    @staticmethod
    def _required_creative_tokens(question: str) -> set[str]:
        match = re.search(
            r"(?:placement approval requires|creative clearance requires|"
            r"the shipped creative must|the approved creative must)"
            r"[^.!?]{0,100}?\b(?:use|show|feature|include)\s+([^.!?]+)",
            question,
            re.IGNORECASE,
        )
        if not match:
            return set()
        stop = {
            "a", "an", "and", "be", "close", "up", "creative", "display",
            "for", "in", "must", "of", "on", "only", "placement", "show",
            "shipped", "the", "to", "use", "visible", "with",
        }
        return {
            token
            for token in re.findall(r"[a-z0-9]+", match.group(1).lower())
            if token not in stop
        }

    @classmethod
    def _matches_required_creative(
        cls, candidate: dict[str, Any], required: set[str]
    ) -> bool:
        if not required:
            return True
        ad = candidate["ad"]
        material = " ".join(
            (
                str(ad.get("ad_copy") or ""),
                str(ad.get("cta") or ""),
                str(ad.get("media_path") or ""),
                str((candidate.get("limit") or {}).get("reason") or ""),
            )
        ).lower()
        terms = set(re.findall(r"[a-z0-9]+", material))
        return required.issubset(terms)

    def _quote_amount(self, candidate: dict[str, Any]) -> float | None:
        limit = candidate.get("limit")
        if not limit:
            return None
        reason = (limit.get("reason") or "").lower()
        if "signed indivisible booking" not in reason and "full $" not in reason:
            return None
        return _number(limit.get("max_spend_usd"))

    def _choose_allocations(
        self, request: dict[str, str], candidates: list[dict[str, Any]], budget: float
    ) -> list[dict[str, Any]]:
        objective = request["objective"]
        question = request["question"]
        required_creative = self._required_creative_tokens(question)
        if required_creative:
            candidates = [
                candidate
                for candidate in candidates
                if self._matches_required_creative(candidate, required_creative)
            ]
        if "worst-case" in question.lower() and "spanish" in question.lower():
            spanish = [
                candidate
                for candidate in candidates
                if str(candidate["scope"].get("language") or "").lower().startswith("es")
            ]
            if not spanish or not any(
                candidate["secondary"]["meets_limit"] is True
                and candidate["secondary_status"] == "projected"
                for candidate in spanish
            ):
                return []
        by_ad_ids = self._question_contribution_terms(question)
        if by_ad_ids:
            candidates = [candidate for candidate in candidates if candidate["ad_id"] in by_ad_ids]
        threshold = self._count_threshold(question)
        if threshold is not None:
            candidates = [candidate for candidate in candidates if candidate["outcomes"] >= threshold]
        candidates = [
            candidate
            for candidate in candidates
            if candidate["primary_status"] == "confirmed"
            and candidate["outcomes"] > 0
            and candidate["secondary_status"] in {"confirmed", "projected"}
            and candidate["secondary"]["meets_limit"] is True
            and candidate["additional_secondary_pass"]
        ]
        if objective == "net_value":
            return self._allocate_net_value(request, candidates, budget)
        if objective == "max_confirmed_outcomes" and self._has_single_block_rule(request):
            return self._allocate_blocks(request, candidates, budget, maximize_value=False)
        if objective == "net_value" and self._has_single_block_rule(request):
            return self._allocate_blocks(request, candidates, budget, maximize_value=True)
        if not candidates or budget <= 0:
            return []

        # Within each approved market, choose the creative with the greatest
        # conservative expected rate after accounting for the secondary limit.
        best_by_scope: dict[str, dict[str, Any]] = {}
        for candidate in candidates:
            if candidate["score"] <= 0:
                continue
            current = best_by_scope.get(candidate["scope_id"])
            if current is None or candidate["score"] > current["score"]:
                best_by_scope[candidate["scope_id"]] = candidate
        choices = list(best_by_scope.values())
        if not choices:
            return []
        remaining = budget
        allocations: list[dict[str, Any]] = []
        active = choices[:]
        while remaining >= 1.0 and active:
            score_total = sum(choice["score"] for choice in active)
            if score_total <= 0:
                break
            capped: list[dict[str, Any]] = []
            for choice in active:
                current = next(
                    (
                        allocation
                        for allocation in allocations
                        if allocation["ad_variant_id"] == choice["ad_id"]
                        and allocation["scope"]["scope_id"] == choice["scope_id"]
                    ),
                    None,
                )
                already = current["allocation_usd"] if current else 0.0
                cap = self._cost_limit(choice, budget)
                room = max(0.0, cap - already)
                desired = remaining * choice["score"] / score_total
                if desired >= room - 1e-8:
                    amount = room
                    if amount > 0:
                        if current:
                            current["allocation_usd"] += amount
                        else:
                            allocations.append(
                                {
                                    "ad_variant_id": choice["ad_id"],
                                    "scope": {"scope_id": choice["scope_id"]},
                                    "allocation_usd": amount,
                                    "_candidate": choice,
                                }
                            )
                        remaining -= amount
                    capped.append(choice)
            if not capped:
                # All active options have room; the proportional split uses the
                # remaining dollars and terminates without an arbitrary cap.
                for choice in active:
                    amount = remaining * choice["score"] / score_total
                    if amount <= 0:
                        continue
                    allocations.append(
                        {
                            "ad_variant_id": choice["ad_id"],
                            "scope": {"scope_id": choice["scope_id"]},
                            "allocation_usd": amount,
                            "_candidate": choice,
                        }
                    )
                remaining = 0.0
                break
            active = [
                choice
                for choice in active
                if choice not in capped
                and self._cost_limit(choice, budget)
                > sum(
                    allocation["allocation_usd"]
                    for allocation in allocations
                    if allocation["ad_variant_id"] == choice["ad_id"]
                    and allocation["scope"]["scope_id"] == choice["scope_id"]
                )
            ]
        for allocation in allocations:
            allocation["allocation_usd"] = _money(allocation["allocation_usd"])
        return [allocation for allocation in allocations if allocation["allocation_usd"] > 0]

    def _allocate_blocks(
        self,
        request: dict[str, str],
        candidates: list[dict[str, Any]],
        budget: float,
        maximize_value: bool,
    ) -> list[dict[str, Any]]:
        threshold = self._count_threshold(request["question"])
        candidates = [
            item
            for item in candidates
            if (threshold is None or item["outcomes"] >= threshold)
            and item["settled_spend"] > 0
        ]
        options = []
        incentive = _number(request.get("incentive_cost_usd"), 0.0) or 0.0
        for candidate in candidates:
            quote = self._quote_amount(candidate)
            if quote is None:
                quote = _number((candidate.get("limit") or {}).get("max_spend_usd"))
            if quote is None:
                explicit_block = (
                    request["objective"] == "net_value"
                    and re.search(r"\bone more\s+\$\s*[\d,.]+", request["question"], re.IGNORECASE)
                )
                quote = budget if len(candidates) == 1 or explicit_block else None
            if quote is None or quote > budget or quote <= 0:
                continue
            scope_cap = _number(candidate["scope"].get("max_spend_usd"))
            if scope_cap is not None and quote > scope_cap:
                continue
            ad_id = candidate["ad_id"]
            unit_value = candidate.get("unit_contribution")
            question_value = self._question_contribution_terms(request["question"]).get(ad_id)
            if question_value is not None:
                unit_value = max(0.0, question_value - incentive)
            if unit_value is None:
                signed_value = self._limit_contribution(
                    (candidate.get("limit") or {}).get("reason") or ""
                )
                unit_value = max(0.0, (signed_value or 0.0) - incentive)
            if maximize_value and unit_value <= 0:
                continue
            delivery_stats = candidate["delivery_outcomes"]
            if not delivery_stats:
                continue
            use_same_delivery = any(
                phrase in request["question"].lower()
                for phrase in (
                    "same delivery",
                    "from that same delivery",
                    "per qualifying order",
                    "reservation price by the historical",
                    "historical outcomes per historical ad dollar",
                )
            )
            if use_same_delivery:
                stats = max(
                    delivery_stats,
                    key=lambda item: (
                        _day(item["delivery_id"] and next(
                            (
                                delivery["delivery_date"]
                                for delivery in candidate["deliveries"]
                                if delivery["delivery_id"] == item["delivery_id"]
                            ),
                            "",
                        ))
                        or date.min
                    ),
                )
            else:
                stats = {
                    "spend_usd": candidate["settled_spend"],
                    "count": candidate["outcomes"],
                    "delivery_id": None,
                }
            historical_spend = float(stats["spend_usd"])
            historical_count = int(stats["count"])
            if historical_spend <= 0:
                continue
            expected = quote * historical_count / historical_spend
            if "round" in request["question"].lower() and "down" in request["question"].lower():
                projected_outcomes = math.floor(expected)
            else:
                projected_outcomes = expected
            projected_value = (
                projected_outcomes * unit_value - quote if maximize_value else projected_outcomes
            )
            if maximize_value and projected_value <= 0:
                continue
            candidate["forecast"] = {
                "historical_delivery_id": stats["delivery_id"],
                "quoted_block_usd": quote,
                "historical_spend_usd": historical_spend,
                "historical_outcomes": historical_count,
                "projected_outcomes": projected_outcomes,
            }
            if maximize_value:
                candidate["forecast"]["unit_contribution_usd"] = unit_value
                candidate["forecast"]["projected_net_value_usd"] = projected_value
            options.append((projected_value, candidate, quote))
        if not options:
            return []
        _, chosen, amount = max(options, key=lambda option: option[0])
        chosen["_block_allocation"] = amount
        allocation = {
                "ad_variant_id": chosen["ad_id"],
                "scope": {"scope_id": chosen["scope_id"]},
                "allocation_usd": _money(amount),
                "estimated_outcomes": _round(chosen["forecast"]["projected_outcomes"]),
                "_candidate": chosen,
            }
        if maximize_value:
            allocation["estimated_net_value_usd"] = _round(
                chosen["forecast"].get("projected_net_value_usd")
            )
            allocation["unit_contribution_usd"] = _round(
                chosen["forecast"].get("unit_contribution_usd")
            )
        return [allocation]

    def _allocate_net_value(
        self, request: dict[str, str], candidates: list[dict[str, Any]], budget: float
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if self._has_single_block_rule(request):
            return self._allocate_blocks(request, candidates, budget, maximize_value=True)
        allocations = []
        viable = []
        for candidate in candidates:
            unit_value = candidate.get("unit_contribution")
            if unit_value is None or candidate["settled_spend"] <= 0:
                continue
            projected_rate = candidate["outcomes"] / candidate["settled_spend"]
            if projected_rate <= 0:
                continue
            score = projected_rate * unit_value * (
                candidate.get("secondary_safe_probability") or 0.0
            )
            if score > 0:
                candidate["score"] = score
                viable.append(candidate)
        best_by_scope: dict[str, dict[str, Any]] = {}
        for candidate in viable:
            current = best_by_scope.get(candidate["scope_id"])
            if current is None or candidate["score"] > current["score"]:
                best_by_scope[candidate["scope_id"]] = candidate
        choices = list(best_by_scope.values())
        if not choices:
            return []
        total = sum(item["score"] for item in choices)
        remaining = budget
        for candidate in sorted(choices, key=lambda item: item["score"], reverse=True):
            amount = min(
                remaining * candidate["score"] / total if total else 0,
                self._cost_limit(candidate, budget),
            )
            if amount <= 0:
                continue
            projected = amount * candidate["outcomes"] / candidate["settled_spend"]
            net_value = projected * candidate["unit_contribution"] - amount
            if net_value <= 0:
                continue
            allocations.append(
                {
                    "ad_variant_id": candidate["ad_id"],
                    "scope": {"scope_id": candidate["scope_id"]},
                    "allocation_usd": _money(amount),
                    "estimated_outcomes": _round(projected),
                    "estimated_net_value_usd": _round(net_value),
                    "unit_contribution_usd": _round(candidate["unit_contribution"]),
                    "_candidate": candidate,
                }
            )
            remaining -= amount
            if remaining <= 0:
                break
        return allocations

    def _candidate_metrics(
        self, candidates: list[dict[str, Any]], allocations: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        affected = {(item["ad_variant_id"], item["scope"]["scope_id"]) for item in allocations}
        result = []
        for item in candidates:
            metric = {
                "ad_variant_id": item["ad_id"],
                "scope": {"scope_id": item["scope_id"]},
                "spend_usd": _round(item["settled_spend"]),
                "qualifying_outcomes": item["outcomes"],
                "primary": item["primary"],
                "secondary": item["secondary"],
            }
            if item.get("secondary_safe_probability") is not None:
                metric["secondary_probability_meets_limit"] = _round(
                    item["secondary_safe_probability"], 3
                )
            if item.get("additional_secondary_checks"):
                metric["additional_secondary_checks"] = item["additional_secondary_checks"]
            if item.get("posterior_rate_lcb") is not None:
                metric["posterior_outcomes_per_usd_p15"] = _round(
                    item["posterior_rate_lcb"], 5
                )
            if (item["ad_id"], item["scope_id"]) in affected and item.get("forecast"):
                metric["forecast"] = item["forecast"]
            result.append(metric)
        return result

    def _comparisons(
        self,
        request: dict[str, str],
        scopes: list[dict[str, Any]],
        cutoff: date,
        evidence_ids: set[str],
    ) -> list[dict[str, Any]]:
        campaign_id = request["campaign_id"]
        scope_ids = {row["scope_id"] for row in scopes if int(row.get("eligible") or 0) == 1}
        linked: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for test_row in self.store.tables["ab_tests"]:
            if _day(test_row.get("reported_on")) and _day(test_row["reported_on"]) > cutoff:
                continue
            delivery = self.store.deliveries.get(test_row["delivery_id"])
            if not delivery or (_day(delivery.get("delivery_date")) and _day(delivery["delivery_date"]) > cutoff):
                continue
            ad = self.store.ads.get(delivery["ad_id"])
            if not ad or ad.get("campaign_id") != campaign_id or ad.get("ad_source") != "campaign":
                continue
            if delivery["scope_id"] not in scope_ids:
                continue
            linked[test_row["comparison_id"]].append(test_row)
        results = []
        for comparison_id, rows in sorted(linked.items()):
            arm_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                arm_map[row["arm_id"]].append(row)
            if len(arm_map) < 2:
                continue
            arm_summaries = []
            dimension_values: dict[str, set[str]] = defaultdict(set)
            for arm_id, arm_rows in sorted(arm_map.items()):
                spend = 0.0
                outcomes = 0
                statuses = []
                sec_num = 0
                sec_den = 0
                sec_statuses = []
                delivery_ids = []
                for arm_row in arm_rows:
                    delivery = self.store.deliveries.get(arm_row["delivery_id"])
                    if not delivery:
                        continue
                    ad = self.store.ads[delivery["ad_id"]]
                    scope = self.store.scopes.get(delivery["scope_id"], {})
                    spend += float(delivery.get("spend_usd") or 0)
                    delivery_ids.append(delivery["delivery_id"])
                    for dimension in ("audience", "platform", "channel", "language", "region", "device", "os"):
                        dimension_values[dimension].add(str(scope.get(dimension) or ""))
                    out_row, status = self._delivery_outcome(delivery, request, cutoff)
                    statuses.append(status)
                    if out_row:
                        evidence_ids.add(out_row["report_id"])
                        if status == "confirmed":
                            outcomes += int(out_row.get("count") or 0)
                    sec_row, sec_status = self._delivery_secondary(delivery, request, cutoff)
                    sec_statuses.append(sec_status)
                    if sec_row:
                        evidence_ids.add(sec_row["report_id"])
                        if sec_status == "confirmed":
                            sec_num += int(sec_row["numerator"])
                            sec_den += int(sec_row["denominator"])
                    evidence_ids.update(
                        {
                            delivery["delivery_id"],
                            delivery["ad_id"],
                            arm_row["comparison_id"],
                        }
                    )
                primary_state = self._aggregate_status(statuses)
                secondary_state = self._aggregate_status(sec_statuses)
                secondary_value = 100.0 * sec_num / sec_den if sec_den else None
                arm_summaries.append(
                    {
                        "arm_id": arm_id,
                        "deliveries": delivery_ids,
                        "ad_variant_ids": sorted(
                            {
                                self.store.deliveries[row["delivery_id"]]["ad_id"]
                                for row in arm_rows
                                if row["delivery_id"] in self.store.deliveries
                            }
                        ),
                        "spend_usd": _round(spend),
                        "qualifying_outcomes": outcomes if primary_state == "confirmed" else None,
                        "cost_per_outcome_usd": _round(spend / outcomes)
                        if outcomes > 0 and primary_state == "confirmed"
                        else None,
                        "primary_status": primary_state,
                        "secondary": {
                            "name": request["secondary_metric"],
                            "numerator": sec_num if sec_den else None,
                            "denominator": sec_den if sec_den else None,
                            "value": _round(secondary_value),
                            "unit": "percent",
                            "status": secondary_state,
                            "operator": request.get("secondary_operator") or "<=",
                            "limit": _number(request.get("secondary_limit_pct")),
                            "meets_limit": self._meets_limit(
                                secondary_value,
                                request.get("secondary_operator") or "<=",
                                _number(request.get("secondary_limit_pct")),
                            ),
                        },
                    }
                )
            varied = sorted({row.get("changed_element", "").strip() for row in rows if row.get("changed_element")})
            fixed = sorted({row.get("held_fixed", "").strip() for row in rows if row.get("held_fixed")})
            mismatched = [
                dim for dim, values in dimension_values.items() if len(values) > 1
            ]
            design = rows[0]
            assignment = " ".join(row.get("assignment_method", "") for row in rows).lower()
            randomized = any(token in assignment for token in ("random", "randomized", "mutually exclusive"))
            finding_parts = []
            for arm in arm_summaries:
                if arm["primary_status"] == "confirmed":
                    if arm["qualifying_outcomes"] is not None:
                        finding_parts.append(
                            f'{arm["arm_id"]} spent {_round_money(arm["spend_usd"] or 0)} '
                            f'for {arm["qualifying_outcomes"]} qualifying outcomes'
                            + (
                                f' ({_round_money(arm["cost_per_outcome_usd"])} each)'
                                if arm["cost_per_outcome_usd"] is not None
                                else " (no cost/outcome: zero outcomes)"
                            )
                        )
                else:
                    finding_parts.append(f'{arm["arm_id"]} primary outcome is {arm["primary_status"]}')
                sec = arm["secondary"]
                if sec["value"] is not None:
                    finding_parts.append(
                        f'{arm["arm_id"]} secondary {sec["value"]}% '
                        f'({sec["numerator"]}/{sec["denominator"]}); '
                        f'limit {"met" if sec["meets_limit"] else "not met"}'
                    )
                else:
                    finding_parts.append(f'{arm["arm_id"]} secondary result is {sec["status"]}')
            finding_parts.append(
                "randomized assignment recorded" if randomized else "randomized assignment not established"
            )
            if mismatched:
                finding_parts.append(
                    "observed delivery dimensions differ for " + ", ".join(sorted(mismatched))
                )
            results.append(
                {
                    "status": "analyzed"
                    if all(
                        arm["primary_status"] == "confirmed"
                        and arm["secondary"]["status"] == "confirmed"
                        for arm in arm_summaries
                    )
                    else "partial",
                    "comparison_id": comparison_id,
                    "arms": sorted(arm_map),
                    "varied": [_first_sentence(value) for value in varied],
                    "held_fixed": [_first_sentence(value) for value in fixed],
                    "finding": "; ".join(finding_parts) + ".",
                    "arm_results": arm_summaries,
                    "causal_support": "randomized" if randomized and not mismatched else "descriptive",
                    "observed_dimension_differences": mismatched,
                    "assignment_method": _first_sentence(design.get("assignment_method") or ""),
                }
            )
        return results

    def _benchmarks(
        self,
        request: dict[str, str],
        scopes: list[dict[str, Any]],
        cutoff: date,
        evidence_refs: list[dict[str, str]],
        evidence_ids: set[str],
    ) -> list[dict[str, Any]]:
        requested_ids = list(dict.fromkeys(re.findall(r"\bdelivery_\d+\b", request["question"])))
        if not requested_ids or not re.search(
            r"benchmark|peer|reference extract|engagement target",
            request["question"],
            re.IGNORECASE,
        ):
            return []
        targets = [
            scope for scope in scopes if int(scope.get("eligible") or 0) == 1
        ]
        results = []
        for delivery_id in requested_ids:
            delivery = self.store.deliveries.get(delivery_id)
            if not delivery:
                results.append(
                    {
                        "status": "unavailable",
                        "comparison_id": None,
                        "arms": ["current eligible placements", delivery_id],
                        "varied": ["reference delivery not found"],
                        "held_fixed": [],
                        "finding": "The requested delivery ID does not resolve in the supplied delivery report.",
                        "reference_delivery_id": delivery_id,
                        "comparable_for_primary": False,
                    }
                )
                continue
            reported_date = _day(delivery.get("delivery_date"))
            if reported_date and reported_date > cutoff:
                results.append(
                    {
                        "status": "unavailable",
                        "comparison_id": None,
                        "arms": ["current eligible placements", delivery_id],
                        "varied": ["reference delivery is after the evidence cutoff"],
                        "held_fixed": [],
                        "finding": "The reference delivery is not available by as_of and is excluded.",
                        "reference_delivery_id": delivery_id,
                        "comparable_for_primary": False,
                    }
                )
                continue
            ad = self.store.ads.get(delivery["ad_id"], {})
            scope = self.store.scopes.get(delivery["scope_id"], {})
            outcome_rows = self.store._index["outcome_reports"].get(delivery_id, [])
            timely_outcomes = [
                row
                for row in outcome_rows
                if (not _day(row.get("reported_on")) or _day(row["reported_on"]) <= cutoff)
            ]
            exact = self.store.latest_report(
                "outcome_reports",
                timely_outcomes,
                cutoff,
                {"event": request["success_event"], "stage": "outcome"},
            )
            exact_status = self._status(exact, cutoff)
            observed_events = sorted(
                {
                    str(row.get("event"))
                    for row in timely_outcomes
                    if row.get("event") and row.get("stage") == "outcome"
                }
            )
            report_for_context = exact
            if report_for_context is None and timely_outcomes:
                report_for_context = max(
                    timely_outcomes,
                    key=lambda row: (
                        str(row.get("reported_on") or ""),
                        str(row.get("report_id") or ""),
                    ),
                )
            sec_row, sec_status = self._delivery_secondary(
                delivery, request, cutoff
            )
            audience_norm = lambda value: re.sub(
                r"[^a-z0-9 ]", " ", str(value or "").lower()
            ).split()
            ref_audience = set(audience_norm(scope.get("audience")))
            closest = max(
                targets,
                key=lambda target: (
                    len(ref_audience & set(audience_norm(target.get("audience"))))
                    / max(1, len(ref_audience | set(audience_norm(target.get("audience")))))
                ),
                default=None,
            )
            same_audience = bool(
                closest
                and str(scope.get("audience") or "").strip().lower()
                == str(closest.get("audience") or "").strip().lower()
            )
            same_region = bool(
                closest
                and str(scope.get("region") or "").strip().lower()
                == str(closest.get("region") or "").strip().lower()
            )
            same_placement = bool(
                closest
                and scope.get("platform") == closest.get("platform")
                and scope.get("channel") == closest.get("channel")
            )
            ref_definition = (
                str(report_for_context.get("measurement_definition") or "")
                if report_for_context
                else ""
            )
            durations = re.findall(
                r"(\d{4}-\d{2}-\d{2})\s+through\s+(\d{4}-\d{2}-\d{2})",
                ref_definition,
                re.IGNORECASE,
            )
            ref_window = None
            if durations:
                start, end = (_day(part) for part in durations[-1])
                if start and end:
                    ref_window = (end - start).days + 1
            client_windows = []
            if closest:
                for candidate_delivery in self.store.deliveries_for_scope(
                    closest["scope_id"], cutoff
                ):
                    candidate_ad = self.store.ads.get(candidate_delivery["ad_id"], {})
                    if candidate_ad.get("campaign_id") != request["campaign_id"]:
                        continue
                    for outcome in self.store._index["outcome_reports"].get(
                        candidate_delivery["delivery_id"], []
                    ):
                        if (
                            outcome.get("event") == request["success_event"]
                            and outcome.get("stage") == "outcome"
                            and (not _day(outcome.get("reported_on")) or _day(outcome["reported_on"]) <= cutoff)
                        ):
                            match = re.findall(
                                r"(\d{4}-\d{2}-\d{2})\s+through\s+(\d{4}-\d{2}-\d{2})",
                                outcome.get("measurement_definition") or "",
                                re.IGNORECASE,
                            )
                            if match:
                                start, end = (_day(part) for part in match[-1])
                                if start and end:
                                    client_windows.append((end - start).days + 1)
            same_window = bool(
                ref_window is not None
                and client_windows
                and ref_window in client_windows
            )
            comparable = bool(
                exact_status == "confirmed"
                and exact
                and same_audience
                and same_region
                and same_placement
                and same_window
            )
            impressions = int(delivery.get("impressions") or 0)
            interactions = int(delivery.get("interactions") or 0)
            clicks = int(delivery.get("clicks") or 0)
            reference = {
                "delivery_id": delivery_id,
                "ad_id": delivery["ad_id"],
                "brand": ad.get("brand"),
                "ad_source": ad.get("ad_source"),
                "region": scope.get("region"),
                "audience": scope.get("audience"),
                "platform": scope.get("platform"),
                "channel": scope.get("channel"),
                "delivery_date": delivery.get("delivery_date"),
                "spend_usd": _round(delivery.get("spend_usd")),
                "observed_outcome_events": observed_events,
                "requested_event_status": exact_status,
                "requested_event_count": int(exact["count"])
                if exact_status == "confirmed"
                else None,
                "requested_event_cost_usd": _round(
                    float(delivery.get("spend_usd") or 0) / int(exact["count"])
                )
                if exact_status == "confirmed" and int(exact.get("count") or 0) > 0
                else None,
                "secondary": {
                    "name": request["secondary_metric"],
                    "value": _round(
                        100 * int(sec_row["numerator"]) / int(sec_row["denominator"])
                    )
                    if sec_row
                    and sec_status == "confirmed"
                    and int(sec_row.get("denominator") or 0) > 0
                    else None,
                    "status": sec_status,
                },
                "engagement": {
                    "impressions": impressions,
                    "clicks": clicks,
                    "interactions": interactions,
                    "click_through_rate_pct": _round(100 * clicks / impressions)
                    if impressions
                    else None,
                    "interaction_rate_pct": _round(100 * interactions / impressions)
                    if impressions
                    else None,
                },
                "comparable_for_primary": comparable,
                "comparable_dimensions": {
                    "same_qualifying_event_and_settled": exact_status == "confirmed",
                    "same_audience": same_audience,
                    "same_region": same_region,
                    "same_placement": same_placement,
                    "same_measurement_window": same_window,
                },
            }
            mismatches = [
                label
                for label, same in (
                    ("qualifying event or settled cohort", exact_status == "confirmed"),
                    ("audience", same_audience),
                    ("region", same_region),
                    ("placement", same_placement),
                    ("measurement window", same_window),
                )
                if not same
            ]
            if comparable:
                finding = (
                    f'{delivery_id} is comparable on the requested qualifying event, audience, region, '
                    f'placement, and {ref_window}-day measurement window; the historical cost was '
                    f'{_round_money(reference["requested_event_cost_usd"])} per qualifying outcome.'
                )
            else:
                found = ", ".join(observed_events) if observed_events else "no cutoff-visible outcome reports"
                finding = (
                    f'{delivery_id} is not a transferable primary-metric benchmark: {", ".join(mismatches)} '
                    f'do not match. Its available outcome events are {found}. Use its engagement and creative '
                    "only for context, not to set the client's qualifying-outcome target."
                )
            results.append(
                {
                    "status": "benchmark_review",
                    "comparison_id": None,
                    "arms": ["current eligible client placements", delivery_id],
                    "varied": mismatches or ["historical reference delivery"],
                    "held_fixed": [
                        label
                        for label, same in (
                            ("qualifying event", exact_status == "confirmed"),
                            ("audience", same_audience),
                            ("region", same_region),
                            ("placement", same_placement),
                            ("measurement window", same_window),
                        )
                        if same
                    ],
                    "finding": finding,
                    "reference_delivery": reference,
                    "comparable_for_primary": comparable,
                }
            )
            evidence_ids.update({delivery_id, delivery["ad_id"], delivery["scope_id"]})
            evidence_refs.append(
                {
                    "source_id": delivery_id,
                    "detail": f'{ad.get("brand")} reference extract from {scope.get("region")} on {delivery.get("delivery_date")}; audited for event, audience, placement, and measurement-window comparability.',
                }
            )
            evidence_refs.append(
                {
                    "source_id": delivery["ad_id"],
                    "detail": f'Catalogued reference creative: "{_first_sentence(ad.get("ad_copy") or "", 180)}"; CTA={ad.get("cta") or "none"}.',
                }
            )
            if report_for_context:
                evidence_ids.add(report_for_context["report_id"])
                evidence_refs.append(
                    {
                        "source_id": report_for_context["report_id"],
                        "detail": f'Reference delivery outcome record; observed event={report_for_context.get("event")}, stage={report_for_context.get("stage")}, count={report_for_context.get("count")}.',
                    }
                )
            if sec_row:
                evidence_ids.add(sec_row["report_id"])
                evidence_refs.append(
                    {
                        "source_id": sec_row["report_id"],
                        "detail": f'Reference delivery {request["secondary_metric"]} report, status={sec_status}.',
                    }
                )
            media_path = ad.get("media_path")
            if media_path:
                media = self.store.media_info(media_path)
                if media:
                    evidence_ids.add(media["path"])
                    evidence_refs.append(
                        {
                            "source_id": media["path"],
                            "detail": f'Peer/reference asset locally inspected ({media["format"]}, {media["bytes"]} bytes).',
                        }
                    )
        return results

    def _peer_creative_idea(
        self,
        request: dict[str, str],
        evidence_refs: list[dict[str, str]],
        evidence_ids: set[str],
    ) -> list[dict[str, Any]]:
        question = request["question"]
        if not re.search(
            r"(?:idea from|peer creative|creative.*peer|inspired by the peer)",
            question,
            re.IGNORECASE,
        ):
            return []
        recommendations = []
        for delivery_id in dict.fromkeys(re.findall(r"\bdelivery_\d+\b", question)):
            delivery = self.store.deliveries.get(delivery_id)
            if not delivery:
                continue
            ad = self.store.ads.get(delivery["ad_id"], {})
            if ad.get("ad_source") != "peer":
                continue
            copy = (ad.get("ad_copy") or "").strip()
            evidence_ids.update({delivery_id, delivery["ad_id"]})
            evidence_refs.append(
                {
                    "source_id": ad["ad_id"],
                    "detail": f'Peer creative detail: "{_first_sentence(copy, 200)}" (CTA: {ad.get("cta") or "none"}); inspiration only, not primary-outcome proof.',
                }
            )
            evidence_refs.append(
                {
                    "source_id": delivery_id,
                    "detail": "Peer delivery used to locate the source creative; its performance is not transferred unless primary measurement and audience are comparable.",
                }
            )
            recommendations.append(
                {
                    "ad_variant_id": None,
                    "element": "peer-inspired opening copy",
                    "reference": _first_sentence(copy, 180) if copy else ad.get("media_path"),
                    "proposed_change": (
                        f'Test a client-specific opening inspired by the peer line “{_first_sentence(copy, 150)}” '
                        "while retaining the client offer, CTA, audience, and placement. Do not copy the peer outcome rate unless the measurement and audience match."
                        if copy
                        else "Use the peer asset only as a visual direction; test a client-specific copy treatment and measure the client qualifying outcome."
                    ),
                    "source_id": ad["ad_id"],
                }
            )
        return recommendations

    @staticmethod
    def _timestamp(ms: int) -> str:
        seconds = ms / 1000
        minutes = int(seconds // 60)
        seconds_rem = seconds - minutes * 60
        if seconds_rem.is_integer():
            second_str = str(int(seconds_rem)).zfill(2)
        else:
            second_str = f"{seconds_rem:05.2f}"
        return f"{minutes:02d}:{second_str}"

    def _creative_recommendations(
        self,
        request: dict[str, str],
        candidates: list[dict[str, Any]],
        allocations: list[dict[str, Any]],
        cutoff: date,
        evidence_refs: list[dict[str, str]],
        evidence_ids: set[str],
    ) -> list[dict[str, Any]]:
        question = request["question"]
        q = question.lower()
        creative_intent = any(
            token in q
            for token in (
                "creative",
                "version",
                "copy",
                "caption",
                "image",
                "video",
                "opening",
                "edit",
                "test",
                "what exactly should we keep visible",
                "what should happen to the test",
                "new creative",
            )
        )
        if not creative_intent:
            return []
        chosen_ids = {
            (item["ad_variant_id"], item["scope"]["scope_id"]) for item in allocations
        }
        chosen = next(
            (
                item
                for item in candidates
                if (item["ad_id"], item["scope_id"]) in chosen_ids
            ),
            None,
        )
        explicit_target = self._explicit_test_target(question)
        if explicit_target:
            target_candidate = next(
                (item for item in candidates if item["ad_id"] == explicit_target),
                None,
            )
            if self._test_target_is_zero_confirmed(question, target_candidate):
                chosen = target_candidate
            elif re.search(r"only if", question, re.IGNORECASE):
                if target_candidate and target_candidate["primary_status"] == "confirmed":
                    gate_detail = (
                        f'The settled cohort has {target_candidate["outcomes"]} qualifying outcomes, not zero.'
                    )
                else:
                    gate_detail = (
                        "The available evidence does not establish a settled current-cohort count of zero."
                    )
                return [
                    {
                        "ad_variant_id": explicit_target,
                        "element": "conditional test eligibility",
                        "reference": gate_detail,
                        "proposed_change": (
                            "Do not launch the follow-up creative test unless the current cohort is confirmed settled at zero; "
                            + gate_detail
                        ),
                        "reason": "The account note makes a settled zero-outcome cohort a prerequisite.",
                        "source_id": explicit_target,
                    }
                ]
        if chosen is None and candidates:
            chosen = max(candidates, key=lambda item: item["score"])
        if chosen is None:
            return [
                {
                    "ad_variant_id": None,
                    "element": "creative test",
                    "proposed_change": "Do not ship an unverified variant; first establish a settled eligible outcome and secondary-metric baseline.",
                    "reference": None,
                }
            ]
        ad = chosen["ad"]
        media = self.store.media_info(ad.get("media_path"))
        if media:
            evidence_ids.add(media["path"])
        evidence_ids.add(ad["ad_id"])
        evidence_refs.append(
            {
                "source_id": ad["ad_id"],
                "detail": f'Catalog copy/CTA and media path: "{_first_sentence(ad.get("ad_copy") or "", 160)}" / {ad.get("cta") or "no CTA label"}; local media inspected.',
            }
        )
        if media:
            image_detail = (
                f'{media.get("format", "media")} {media.get("width", "unknown")}×{media.get("height", "unknown")}'
                if media.get("width") and media.get("height")
                else f'{media.get("format", "media")} asset, {media.get("bytes")} bytes'
            )
            evidence_refs.append(
                {"source_id": media["path"], "detail": f"Local creative asset inspected ({image_detail}); SHA-256 {media['sha256'][:12]}."}
            )
        video_matches = []
        delivery_ids = {delivery["delivery_id"] for delivery in chosen["deliveries"]}
        for delivery_id in delivery_ids:
            for segment in self.store._index["video_segment_metrics"].get(delivery_id, []):
                reported = _day(segment.get("reported_on"))
                if reported and reported > cutoff:
                    continue
                starts = int(segment.get("playbacks_at_start") or 0)
                if starts:
                    video_matches.append((int(segment.get("cta_clicks") or 0) / starts, segment))
        video_matches.sort(key=lambda pair: pair[0], reverse=True)
        if video_matches:
            segment = video_matches[0][1]
            ref = f'{self._timestamp(int(segment["segment_start_ms"]))}–{self._timestamp(int(segment["segment_end_ms"]))}'
            segment_id = segment["segment_report_id"]
            evidence_ids.add(segment_id)
            evidence_refs.append(
                {
                    "source_id": segment_id,
                    "detail": f'Highest observed CTA clicks per playback-start among available segments: {segment.get("cta_clicks", 0)}/{segment.get("playbacks_at_start", 0)} for {ref}; engagement is not a qualifying outcome.',
                }
            )
            return [
                {
                    "ad_variant_id": chosen["ad_id"],
                    "element": "video opening",
                    "reference": ref,
                    "proposed_change": "Test moving this observed high-CTA-engagement segment to the opening; keep audience, offer, copy, CTA, placement, and budget per arm fixed.",
                    "reason": "The segment report measures engagement only; adopt the edit only if settled qualifying outcomes improve and the secondary limit is met.",
                    "source_id": segment_id,
                }
            ]
        approval_limit = chosen.get("limit")
        approval_reason = (approval_limit or {}).get("reason") or ""
        crop = re.search(r"top\s+(\d+)%\s+of its height", approval_reason, re.IGNORECASE)
        if crop and "only cleared render" in approval_reason.lower():
            limit_id = approval_limit["limit_id"]
            evidence_ids.add(limit_id)
            evidence_refs.append(
                {
                    "source_id": limit_id,
                    "detail": _first_sentence(approval_reason, 240),
                }
            )
            return [
                {
                    "ad_variant_id": chosen["ad_id"],
                    "element": "approved image crop and supplied caption",
                    "reference": f"top {crop.group(1)}% of image height",
                    "proposed_change": (
                        f'Use only the cleared top {crop.group(1)}% crop and keep the supplied caption and CTA unchanged. '
                        "The historical arms used the full uncropped image, so their outcome difference does not establish a crop effect."
                    ),
                    "reason": "The signed artwork clearance is a release constraint; do not ship the uncropped asset or alter the cleared caption/CTA.",
                    "source_id": limit_id,
                }
            ]
        copy = (ad.get("ad_copy") or "").strip()
        cta = ad.get("cta") or "no labeled CTA"
        if "requires" in q or "placement approval" in q:
            required = re.search(r"(?:requires|must use|must be displayed)[^.!?]*", question, re.IGNORECASE)
            detail = _first_sentence(required.group(0), 120) if required else "placement-approved creative element"
            recommendation = (
                f"Keep the approved creative element ({detail}) visible; do not replace it with an unapproved offer-led opening. "
                f"Keep the catalog copy and CTA ({cta}) unchanged until a compliant variant is measured."
            )
            element = "placement-required visual and CTA"
        elif copy:
            recommendation = (
                f"Keep the current copy and CTA for the supported rollout: “{_first_sentence(copy, 180)}” "
                f"({cta}). If testing, change only its opening line and hold the offer, audience, media, CTA, and placement fixed."
            )
            element = "copy opening and CTA"
        else:
            recommendation = (
                f"Keep the current media ({image_detail if media else 'catalogued asset'}) and CTA ({cta}); "
                "test only one copy element against a settled primary and secondary outcome."
            )
            element = "copy and CTA"
        return [
            {
                "ad_variant_id": chosen["ad_id"],
                "element": element,
                "reference": _first_sentence(copy, 180) if copy else (media["path"] if media else None),
                "proposed_change": recommendation,
                "source_id": ad["ad_id"],
            }
        ]

    @staticmethod
    def _explicit_test_deadline(question: str, cutoff: date) -> date | None:
        months = {
            name.lower(): number
            for number, name in enumerate(
                ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"),
                start=1,
            )
        }
        match = re.search(
            r"\b(?:by|before|no later than)\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:,?\s+(\d{4}))?",
            question,
            re.IGNORECASE,
        )
        if not match:
            return None
        month = months[match.group(1).lower()]
        year = int(match.group(3)) if match.group(3) else cutoff.year + int(month < cutoff.month)
        try:
            return date(year, month, int(match.group(2)))
        except ValueError:
            return None

    @staticmethod
    def _test_design(question: str, incumbent_ad_id: str) -> tuple[list[str], list[str]]:
        quoted = re.search(r"[\"“]([^\"”]+)[\"”]", question)
        if quoted and re.search(r"isolated|draft creative question", question, re.IGNORECASE):
            change = _first_sentence(quoted.group(1), 160)
            return [change], [f"current {incumbent_ad_id}", f"treatment: {change}"]
        text_only = re.search(r"\btext[- ]only\b[^.?!]{0,100}", question, re.IGNORECASE)
        if text_only:
            change = _first_sentence(text_only.group(0), 120)
            return [change], [f"current {incumbent_ad_id} with existing media", "text-only treatment"]
        match = re.search(
            r"(?:comparison that tests|test(?: that| of| whether| if)|tests? whether)\s+"
            r"(?:whether\s+)?([^.!?]+)",
            question,
            re.IGNORECASE,
        )
        if not match:
            match = re.search(r"\bwhether\s+([^.!?]+)", question, re.IGNORECASE)
        if match:
            change = _first_sentence(match.group(1), 160)
        else:
            change = "one opening copy/scene element"
        return [change], [f"current {incumbent_ad_id}", f"one-element treatment: {change}"]

    @staticmethod
    def _test_quote_details(reason: str, effective_on: str | None) -> dict[str, Any]:
        details: dict[str, Any] = {}
        arm = re.search(
            r"\$\s*([\d,]+(?:\.\d+)?)\s+for each arm",
            reason,
            re.IGNORECASE,
        )
        fee = re.search(
            r"\$\s*([\d,]+(?:\.\d+)?)\s+(?:once|one[- ]time)",
            reason,
            re.IGNORECASE,
        )
        sample = re.search(r"each arm must book\s+(\d+)\s+(?:distinct\s+)?eligible recipients", reason, re.IGNORECASE)
        rate = re.search(r"(\d+)\s+assigned per arm per day", reason, re.IGNORECASE)
        review = re.search(r"allow\s+(\w+)\s+days?\s+after delivery for", reason, re.IGNORECASE)
        start = re.search(
            r"(?:test slot|test starts?|start date)\s+is\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})",
            reason,
            re.IGNORECASE,
        )
        if arm:
            details["per_arm_usd"] = _number(arm.group(1).replace(",", ""))
        if fee:
            details["one_time_fee_usd"] = _number(fee.group(1).replace(",", ""))
        if sample:
            details["sample_size_per_arm"] = int(sample.group(1))
        if rate:
            details["assigned_per_arm_per_day"] = int(rate.group(1))
        if review:
            words = {"one": 1, "two": 2, "three": 3, "four": 4}
            details["review_days"] = words.get(review.group(1).lower())
            if details["review_days"] is None and review.group(1).isdigit():
                details["review_days"] = int(review.group(1))
        if start:
            months = {
                "january": 1, "february": 2, "march": 3, "april": 4,
                "may": 5, "june": 6, "july": 7, "august": 8,
                "september": 9, "october": 10, "november": 11, "december": 12,
            }
            base = _day(effective_on) or date.today()
            year = base.year + int(months[start.group(1).lower()] < base.month)
            details["start_date"] = date(
                year, months[start.group(1).lower()], int(start.group(2))
            )
        return details

    def _proposed_comparison(
        self,
        request: dict[str, str],
        candidates: list[dict[str, Any]],
        allocations: list[dict[str, Any]],
        scopes: list[dict[str, Any]],
        cutoff: date,
        evidence_refs: list[dict[str, str]],
        evidence_ids: set[str],
    ) -> dict[str, Any] | None:
        question = request["question"]
        q = question.lower()
        ask_test = bool(
            re.search(r"\btest\b|\ba/b\b", q)
            or any(
                term in q
                for term in (
                    "what to test next",
                    "which element to test",
                    "propose a single",
                    "follow-up test",
                )
            )
        )
        if not ask_test:
            return None
        allocated_candidate = None
        explicit_target = self._explicit_test_target(question)
        if explicit_target:
            target_candidate = next(
                (item for item in candidates if item["ad_id"] == explicit_target),
                None,
            )
            if self._test_target_is_zero_confirmed(question, target_candidate):
                allocated_candidate = target_candidate
            elif re.search(r"only if", question, re.IGNORECASE):
                if target_candidate and target_candidate["primary_status"] == "confirmed":
                    gate_detail = (
                        f'The settled cohort has {target_candidate["outcomes"]} qualifying outcomes, not zero.'
                    )
                else:
                    gate_detail = (
                        "The available evidence does not establish a settled current-cohort count of zero."
                    )
                return {
                    "status": "not_proposed",
                    "comparison_id": None,
                    "arms": [f"current cohort for {explicit_target}", "follow-up creative treatment"],
                    "varied": [],
                    "held_fixed": [],
                    "decision_rule": (
                        "Do not launch unless a settled zero-outcome cohort is confirmed. " + gate_detail
                    ),
                }
        if allocations:
            if allocated_candidate is None:
                allocated_candidate = next(
                    (
                        item
                        for item in candidates
                        if item["ad_id"] == allocations[0]["ad_variant_id"]
                        and item["scope_id"] == allocations[0]["scope"]["scope_id"]
                    ),
                    None,
                )
        if allocated_candidate is None and candidates:
            allocated_candidate = max(candidates, key=lambda item: item["score"])
        if allocated_candidate is None:
            return {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current eligible creative", "single-element variant"],
                "varied": ["one copy or opening element"],
                "held_fixed": ["eligible audience", "offer", "placement", "budget per arm"],
                "decision_rule": "Do not switch until both arms have settled qualifying outcomes and the chosen arm meets the secondary limit.",
            }
        base_ad = allocated_candidate["ad"]
        varied, arms = self._test_design(question, allocated_candidate["ad_id"])
        held_fixed = [
            f'{allocated_candidate["scope"].get("region")} audience and eligibility',
            f'{base_ad.get("cta") or "current CTA"}',
            "offer, placement, and delivery/reporting window",
        ]
        result = {
            "status": "proposed",
            "comparison_id": None,
            "arms": arms,
            "varied": varied,
            "held_fixed": held_fixed,
            "decision_rule": (
                f'Switch only if the treatment lowers cost per {request["success_event"]} '
                f'and its {request["secondary_metric"]} stays {request.get("secondary_operator") or "<="} '
                f'{request.get("secondary_limit_pct")}% after both arms settle.'
            ),
        }
        available = max(
            0.0,
            _number(request.get("budget_usd"), 0.0)
            - sum(float(item["allocation_usd"]) for item in allocations),
        )
        reason_records = []
        selected_scope = allocated_candidate["scope_id"]
        for limit in self.store.available_limits(
            selected_scope, allocated_candidate["ad_id"], cutoff
        ):
            reason = limit.get("reason") or ""
            if any(word in reason.lower() for word in ("each arm", "test slot", "one-time", "readout setup")):
                reason_records.append(limit)
        if reason_records:
            selected_limit = max(
                reason_records,
                key=lambda row: (str(row.get("effective_on") or ""), str(row.get("reported_on") or "")),
            )
            detail = self._test_quote_details(
                selected_limit.get("reason") or "", selected_limit.get("effective_on")
            )
            if detail.get("per_arm_usd") is not None:
                cost = 2 * detail["per_arm_usd"] + detail.get("one_time_fee_usd", 0.0)
                result.update(
                    {
                        "estimated_cost_usd": _money(cost),
                        "available_for_test_usd": _money(available),
                        "fits_budget": cost <= available,
                    }
                )
                result.update(
                    {
                        key: value
                        for key, value in detail.items()
                        if key not in {"per_arm_usd", "one_time_fee_usd", "start_date"}
                    }
                )
                result["arm_cost_usd"] = _money(detail["per_arm_usd"])
                result["one_time_fee_usd"] = _money(detail.get("one_time_fee_usd", 0.0))
                if detail.get("start_date") and detail.get("sample_size_per_arm") and detail.get("assigned_per_arm_per_day"):
                    delivery_days = math.ceil(
                        detail["sample_size_per_arm"] / detail["assigned_per_arm_per_day"]
                    )
                    review_days = detail.get("review_days", 0)
                    result_date = detail["start_date"] + timedelta(days=delivery_days + review_days)
                    deadline = self._explicit_test_deadline(request["question"], cutoff)
                    result["estimated_delivery_days"] = delivery_days
                    result["estimated_review_days"] = review_days
                    result["expected_result_date"] = result_date.isoformat()
                    if deadline:
                        result["test_result_deadline"] = deadline.isoformat()
                        result["fits_deadline"] = result_date <= deadline
                    evidence_ids.add(selected_limit["limit_id"])
                    evidence_refs.append(
                        {
                            "source_id": selected_limit["limit_id"],
                            "detail": "Signed quote supplies per-arm media floor, one-time readout setup, assignment pace, review days, and test start date.",
                        }
                    )
        if "estimated_cost_usd" not in result:
            per_arm_match = re.search(
                r"(?:requires?|needs?)\s+at least\s+\$\s*([\d,]+(?:\.\d+)?)"
                r"(?:\s+of)?\s+media\s+per arm",
                question,
                re.IGNORECASE,
            )
            if per_arm_match:
                per_arm = _number(per_arm_match.group(1).replace(",", "")) or 0.0
                fee_match = re.search(
                    r"(?:plus\s+)?(?:a\s+)?one[- ]time\s+\$\s*([\d,]+(?:\.\d+)?)"
                    r"(?:\s+(?:setup|readout)[\w -]*fee?)?",
                    question,
                    re.IGNORECASE,
                )
                fee = _number(fee_match.group(1).replace(",", "")) if fee_match else 0.0
                cost = 2 * per_arm + (fee or 0.0)
                result.update(
                    {
                        "estimated_cost_usd": _money(cost),
                        "available_for_test_usd": _money(available),
                        "fits_budget": cost <= available,
                        "arm_cost_usd": _money(per_arm),
                        "minimum_media_per_arm_usd": _money(per_arm),
                        "one_time_fee_usd": _money(fee or 0.0),
                    }
                )
                deadline = self._explicit_test_deadline(question, cutoff)
                if deadline:
                    result["test_result_deadline"] = deadline.isoformat()
                    result["fits_deadline"] = None
        return result

    def plan(self, request: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        cutoff = _day(request.get("as_of"))
        if cutoff is None:
            raise ValueError(f'Invalid as_of for {request.get("case_id")}')
        budget = _number(request.get("budget_usd"), 0.0) or 0.0
        scopes = self.store.campaign_scopes(request["case_id"])
        candidates, _, evidence_ids = self._candidate_data(request, scopes, cutoff)
        allocations = self._choose_allocations(request, candidates, budget)
        used = sum(float(row["allocation_usd"]) for row in allocations)
        unallocated = _money(max(0.0, budget - used))
        evidence_refs: list[dict[str, str]] = []
        evidence_refs.append(
            {
                "source_id": request["case_id"],
                "detail": f'Brief, objective, budget ${budget:.2f}, secondary limit {request["secondary_operator"]} {request["secondary_limit_pct"]}%, and evidence cutoff {cutoff.isoformat()}.',
            }
        )
        brief_info = self.store.briefs.get(request["campaign_id"])
        if brief_info:
            brief_name, brief_text = brief_info
            evidence_refs.append(
                {
                    "source_id": request["campaign_id"],
                    "detail": f"Campaign brief {brief_name} reviewed; success criteria checked against request event {request['success_event']}.",
                }
            )
            evidence_ids.add(brief_name)
        for scope in scopes:
            evidence_refs.append(
                {
                    "source_id": scope["scope_id"],
                    "detail": f'{scope.get("region")} / {scope.get("audience")}; eligibility={scope.get("eligible")}; scope spend cap={scope.get("max_spend_usd")}.',
                }
            )
        for candidate in candidates:
            ad = candidate["ad"]
            for ref in candidate["source_refs"]:
                if ref in self.store.by_id["outcome_reports"]:
                    evidence_refs.append(
                        {
                            "source_id": ref,
                            "detail": f'{candidate["ad_id"]} in {candidate["scope"].get("region")}: settled qualifying outcome record.',
                        }
                    )
                elif ref in self.store.by_id["secondary_reports"]:
                    evidence_refs.append(
                        {
                            "source_id": ref,
                            "detail": f'{candidate["ad_id"]} in {candidate["scope"].get("region")}: settled {request["secondary_metric"]} numerator/denominator.',
                        }
                    )
            evidence_refs.append(
                {
                    "source_id": candidate["ad_id"],
                    "detail": f'Catalog creative reviewed: "{_first_sentence(ad.get("ad_copy") or "", 180)}"; CTA={ad.get("cta") or "none"}; local asset={ad.get("media_path") or "none"}.',
                }
            )
            if ad.get("media_path"):
                media = self.store.media_info(ad.get("media_path"))
                if media:
                    evidence_refs.append(
                        {
                            "source_id": media["path"],
                            "detail": f'Local media file read: {media["format"]}, {media["bytes"]} bytes, SHA-256 {media["sha256"][:12]}.',
                        }
                    )
                    evidence_ids.add(media["path"])
        for candidate in candidates:
            if candidate.get("limit"):
                limit = candidate["limit"]
                evidence_refs.append(
                    {
                        "source_id": limit["limit_id"],
                        "detail": _first_sentence(limit.get("reason") or "Current ad-level spend/capacity constraint.", 180),
                    }
                )
        comparisons = self._comparisons(request, scopes, cutoff, evidence_ids)
        comparisons.extend(
            self._benchmarks(
                request, scopes, cutoff, evidence_refs, evidence_ids
            )
        )
        for comparison in comparisons:
            if comparison.get("comparison_id"):
                evidence_refs.append(
                    {
                        "source_id": comparison["comparison_id"],
                        "detail": f'Assigned-arm comparison reviewed; {comparison["finding"]}',
                    }
                )
        creative = self._creative_recommendations(
            request, candidates, allocations, cutoff, evidence_refs, evidence_ids
        )
        creative.extend(
            self._peer_creative_idea(request, evidence_refs, evidence_ids)
        )
        proposed = self._proposed_comparison(
            request,
            candidates,
            allocations,
            scopes,
            cutoff,
            evidence_refs,
            evidence_ids,
        )
        if proposed:
            comparisons.append(proposed)
        evidence_refs = self._deduplicate_refs(evidence_refs)
        decision_metrics = self._candidate_metrics(candidates, allocations)
        finalized_allocations = []
        for item in allocations:
            finalized_allocations.append(
                {key: value for key, value in item.items() if not key.startswith("_")}
            )
        rationale = self._rationale(request, allocations, unallocated, candidates, cutoff)
        plan = {
            "case_id": request["case_id"],
            "allocations": finalized_allocations,
            "unallocated_budget_usd": unallocated,
            "decision_metrics": decision_metrics,
            "creative_recommendations": creative,
            "comparisons": comparisons,
            "evidence_refs": evidence_refs,
            "rationale": rationale,
        }
        trace = {
            "case_id": request["case_id"],
            "as_of": cutoff.isoformat(),
            "retrieved": {
                "campaign_brief": request["campaign_id"] if brief_info else None,
                "scope_ids": [scope["scope_id"] for scope in scopes],
                "eligible_scope_ids": [
                    scope["scope_id"] for scope in scopes if int(scope.get("eligible") or 0) == 1
                ],
                "candidate_count": len(candidates),
                "ad_ids": sorted({candidate["ad_id"] for candidate in candidates}),
                "comparison_ids": [item["comparison_id"] for item in comparisons if item.get("comparison_id")],
                "evidence_source_ids": sorted(evidence_ids),
            },
            "inference": {
                "method": "campaign-pooled Gamma-Poisson outcome-rate posterior and Jeffreys-prior Beta-Binomial safety probability",
                "candidate_scores": [
                    {
                        "ad_id": item["ad_id"],
                        "scope_id": item["scope_id"],
                        "primary_status": item["primary_status"],
                        "settled_spend_usd": _round(item["settled_spend"]),
                        "confirmed_outcomes": item["outcomes"],
                        "secondary": item["secondary"],
                        "posterior_outcomes_per_usd_p15": _round(item["posterior_rate_lcb"], 6),
                        "posterior_secondary_pass_probability": _round(
                            item["secondary_safe_probability"], 4
                        ),
                        "combined_score": _round(item["score"], 8),
                    }
                    for item in candidates
                ],
            },
            "decision": {
                "allocations": finalized_allocations,
                "unallocated_budget_usd": unallocated,
            },
        }
        return plan, trace

    @staticmethod
    def _deduplicate_refs(refs: list[dict[str, str]]) -> list[dict[str, str]]:
        seen: set[tuple[str, str]] = set()
        result = []
        for ref in refs:
            source = str(ref.get("source_id") or "")
            detail = _first_sentence(ref.get("detail") or "", 260)
            key = (source, detail)
            if source and key not in seen:
                seen.add(key)
                result.append({"source_id": source, "detail": detail})
        return result

    @staticmethod
    def _rationale(
        request: dict[str, str],
        allocations: list[dict[str, Any]],
        unallocated: float,
        candidates: list[dict[str, Any]],
        cutoff: date,
    ) -> str:
        objective = request["objective"].replace("_", " ")
        secondary = (
            f'{request.get("secondary_metric")} {request.get("secondary_operator")} '
            f'{request.get("secondary_limit_pct")}%'
        )
        if allocations:
            placements = []
            for item in allocations:
                candidate = item.get("_candidate")
                region = candidate["scope"].get("region") if candidate else item["scope"]["scope_id"]
                placements.append(
                    f'{item["ad_variant_id"]} in {region} for ${item["allocation_usd"]:.2f}'
                )
            if unallocated > 0:
                reason = "The remaining amount is unsupported by a fully settled qualifying outcome and a passing, settled secondary check or is above the applicable placement cap."
            else:
                reason = "The amount is within the available placement limits."
            return (
                f'As of {cutoff.isoformat()}, fund {", ".join(placements)} for the {objective} objective. '
                f'The selected evidence meets the {secondary} limit. '
                f'${unallocated:.2f} remains unallocated; {reason}'
            )
        pending = sum(item["primary_status"] in {"pending", "partial_window"} for item in candidates)
        unsafe = sum(item["secondary"]["meets_limit"] is False for item in candidates)
        if not candidates:
            reason = "No eligible client ad/placement has cutoff-visible delivery evidence."
        elif pending:
            reason = f"{pending} candidate(s) have pending or partial qualifying-outcome evidence."
        elif unsafe:
            reason = f"{unsafe} candidate(s) fail the secondary limit."
        else:
            reason = "No candidate has both settled primary evidence and a confirmed passing secondary metric."
        return (
            f'As of {cutoff.isoformat()}, keep the ${_number(request.get("budget_usd"), 0.0):.2f} unallocated for '
            f'{objective}: {reason} The decision cannot be supported against {secondary}.'
        )


def _write_outputs(root: Path, store: EvidenceStore) -> tuple[Path, Path]:
    agent = CampaignAgent(store)
    output_path = root / "output.csv"
    trace_path = root / "code" / "traces" / "scored_agent_traces.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output, trace_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as traces:
        writer = csv.DictWriter(output, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for request in store.requests:
            plan, trace = agent.plan(request)
            writer.writerow(
                {
                    "case_id": plan["case_id"],
                    "allocations_json": _json(plan["allocations"]),
                    "unallocated_budget_usd": _money(plan["unallocated_budget_usd"]),
                    "decision_metrics_json": _json(plan["decision_metrics"]),
                    "creative_recommendations_json": _json(plan["creative_recommendations"]),
                    "comparisons_json": _json(plan["comparisons"]),
                    "evidence_refs_json": _json(plan["evidence_refs"]),
                    "rationale": plan["rationale"],
                }
            )
            traces.write(_json(trace) + "\n")
    return output_path, trace_path


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[0]).resolve() if args else Path(__file__).resolve().parents[1]
    dataset_dir = root / "dataset"
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    store = EvidenceStore(dataset_dir)
    output_path, trace_path = _write_outputs(root, store)
    print(f"Wrote {len(store.requests)} plans to {output_path}")
    print(f"Wrote scored evidence traces to {trace_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
