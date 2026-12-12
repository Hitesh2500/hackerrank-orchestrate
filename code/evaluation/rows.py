"""Parsing of ``output.csv`` rows for the evaluator (tolerant: never raises on bad cells)."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from campaign_agent.io.output import HEADER, JSON_COLUMNS


def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True, slots=True)
class Alloc:
    ad_id: str
    scope_id: str
    amount: float


@dataclass(slots=True)
class OutputRow:
    """One output.csv row: raw cells, parsed JSON arrays and tolerant accessors."""

    case_id: str
    raw: dict[str, str]
    parsed: dict[str, list] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: dict[str, str]) -> "OutputRow":
        row = cls(case_id=(raw.get("case_id") or "").strip(), raw=raw)
        for col in JSON_COLUMNS:
            try:
                v = json.loads(raw.get(col) or "")
            except ValueError as e:
                row.parse_errors.append(f"{col}: invalid JSON ({e})")
                continue
            if not isinstance(v, list):
                row.parse_errors.append(f"{col}: not a JSON array")
                continue
            row.parsed[col] = v
        return row

    @property
    def broken(self) -> bool:
        return bool(self.parse_errors)

    def dicts(self, col: str) -> list[dict]:
        return [x for x in self.parsed.get(col, []) if isinstance(x, dict)]

    @property
    def allocations(self) -> list[Alloc]:
        out = []
        for a in self.dicts("allocations_json"):
            sc = a.get("scope")
            sid = sc.get("scope_id") if isinstance(sc, dict) else None
            amt = a.get("allocation_usd")
            if isinstance(a.get("ad_variant_id"), str) and isinstance(sid, str) and is_num(amt):
                out.append(Alloc(a["ad_variant_id"], sid, float(amt)))
        return out

    @property
    def unallocated(self) -> float | None:
        try:
            v = float(self.raw.get("unallocated_budget_usd", ""))
        except ValueError:
            return None
        return v if math.isfinite(v) else None

    @property
    def rationale(self) -> str:
        return self.raw.get("rationale") or ""

    @property
    def evidence_ids(self) -> list[str]:
        return [e["source_id"].strip() for e in self.dicts("evidence_refs_json") if isinstance(e.get("source_id"), str)]

    def strings(self) -> list[str]:
        """Every free-text string in the row (rationale + all string leaves of the JSON columns)."""
        out = [self.rationale]

        def walk(x: Any) -> None:
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        for col in JSON_COLUMNS:
            walk(self.parsed.get(col, []))
        return out


def load_output(path: Path | str) -> tuple[dict[str, list[OutputRow]], list[str]]:
    """Return ``(rows by case_id (all occurrences), problems)``; unparseable files give no rows."""
    problems: list[str] = []
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        return {}, [f"cannot read {path}: {e}"]
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        return {}, ["output file is empty"]
    if header != HEADER:
        problems.append(f"header mismatch: {header}")
    rows: dict[str, list[OutputRow]] = {}
    for rec in reader:
        if not rec:
            continue
        raw = {h: (rec[i] if i < len(rec) else "") for i, h in enumerate(header)}
        for h in HEADER:
            raw.setdefault(h, "")
        row = OutputRow.from_raw(raw)
        rows.setdefault(row.case_id, []).append(row)
    return rows, problems
