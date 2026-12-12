"""Writer and validator for the submission ``output.csv``."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]
STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
SOURCE_ID_RE = re.compile(
    r"^(case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test"
    r"|video-segment|campaign)_[A-Za-z0-9_.\-]+$"
)
CREDENTIAL_RE = re.compile(
    r"sk-[A-Za-z0-9]{8,}|api[_-]?key|secret[_-]?key|bearer\s+[A-Za-z0-9._\-]{12,}"
    r"|password\s*[:=]|-----BEGIN",
    re.IGNORECASE,
)
TOL = 0.01


class ValidationError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s):\n" + "\n".join(problems[:50]))


@dataclass
class PlanRow:
    case_id: str
    allocations: list[dict] = field(default_factory=list)
    unallocated_budget_usd: int | float = 0
    decision_metrics: list[dict] = field(default_factory=list)
    creative_recommendations: list[dict] = field(default_factory=list)
    comparisons: list[dict] = field(default_factory=list)
    evidence_refs: list[dict] = field(default_factory=list)
    rationale: str = ""


# ---------------------------------------------------------------- writing


def _check_finite(obj: Any, where: str) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite number in {where}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_finite(v, f"{where}[{i}]")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def format_amount(value: int | float) -> str:
    """Whole numbers print as ints (``15``), others round to 2 dp."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"unallocated budget must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError("unallocated budget must be finite")
    r = round(float(value), 2)
    if r == int(r):
        return str(int(r))
    return f"{r:.2f}".rstrip("0")


def row_to_record(row: PlanRow) -> list[str]:
    for name in ("allocations", "decision_metrics", "creative_recommendations",
                 "comparisons", "evidence_refs"):
        _check_finite(getattr(row, name), f"{row.case_id}.{name}")
    return [
        row.case_id,
        _dumps(row.allocations),
        format_amount(row.unallocated_budget_usd),
        _dumps(row.decision_metrics),
        _dumps(row.creative_recommendations),
        _dumps(row.comparisons),
        _dumps(row.evidence_refs),
        row.rationale,
    ]


def read_request_ids(requests_path: Path | str) -> list[str]:
    with open(requests_path, newline="", encoding="utf-8") as f:
        return [r["case_id"] for r in csv.DictReader(f)]


def write_output(rows, path: Path | str, requests_path: Path | str | None = None) -> None:
    """Write rows atomically. Rows are ordered as in the requests file
    (default: the real requests file; unknown ids go last in given order)."""
    from campaign_agent.paths import DEFAULT_REQUESTS_PATH

    path = Path(path)
    rows = list(rows)
    order_src = Path(requests_path) if requests_path else DEFAULT_REQUESTS_PATH
    order: dict[str, int] = {}
    if order_src.exists():
        order = {c: i for i, c in enumerate(read_request_ids(order_src))}
    rows.sort(key=lambda r: order.get(r.case_id, len(order)))  # stable
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    for r in rows:
        w.writerow(row_to_record(r))
    data = buf.getvalue().encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ------------------------------------------------------------- validating


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_str(v: Any) -> bool:
    return isinstance(v, str) and v != ""


def _str_list(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _to_float(s: str | None) -> float | None:
    try:
        return float(s) if s not in (None, "") else None
    except ValueError:
        return None


def _check_allocations(cid, items, req, add, unalloc):
    total = 0.0
    for i, a in enumerate(items):
        p = f"{cid} allocations[{i}]"
        if not _is_str(a.get("ad_variant_id")):
            add(f"{p}: ad_variant_id must be a non-empty string")
        sc = a.get("scope")
        if not isinstance(sc, dict) or not _is_str(sc.get("scope_id")):
            add(f"{p}: scope.scope_id must be a non-empty string")
        amt = a.get("allocation_usd")
        if not _is_num(amt) or amt <= 0:
            add(f"{p}: allocation_usd must be a number > 0")
        else:
            total += amt
    if unalloc is not None:
        if unalloc < -TOL:
            add(f"{cid}: unallocated_budget_usd must be >= 0")
        budget = _to_float(req.get("budget_usd")) if req else None
        if budget is not None and abs(total + unalloc - budget) > TOL:
            add(f"{cid}: allocations ({total:g}) + unallocated ({unalloc:g}) != budget ({budget:g})")


def _check_metric(p, m, kind, add):
    if not isinstance(m, dict):
        add(f"{p}.{kind}: must be an object")
        return None
    if not _is_str(m.get("name")):
        add(f"{p}.{kind}.name must be a non-empty string")
    if "value" not in m:
        add(f"{p}.{kind}.value missing (use null)")
    elif m["value"] is not None and not _is_num(m["value"]):
        add(f"{p}.{kind}.value must be a number or null")
    if not _is_str(m.get("unit")):
        add(f"{p}.{kind}.unit must be a non-empty string")
    st = m.get("status")
    if st not in STATUSES:
        add(f"{p}.{kind}.status invalid: {st!r}")
    elif st in ("pending", "unavailable") and m.get("value") is not None:
        add(f"{p}.{kind}: status {st} requires value null")
    return m


def _check_metrics(cid, items, req, add):
    for i, d in enumerate(items):
        p = f"{cid} decision_metrics[{i}]"
        if not _is_str(d.get("ad_variant_id")):
            add(f"{p}: ad_variant_id must be a non-empty string")
        sc = d.get("scope")
        if not isinstance(sc, dict) or not _is_str(sc.get("scope_id")):
            add(f"{p}: scope.scope_id must be a non-empty string")
        _check_metric(p, d.get("primary"), "primary", add)
        s = _check_metric(p, d.get("secondary"), "secondary", add)
        if s is None:
            continue
        if not _is_str(s.get("operator")):
            add(f"{p}.secondary.operator must be a non-empty string")
        if not _is_num(s.get("limit")):
            add(f"{p}.secondary.limit must be a number")
        ml = s.get("meets_limit")
        if "meets_limit" not in s or not (ml is None or isinstance(ml, bool)):
            add(f"{p}.secondary.meets_limit must be true/false/null")
        if s.get("status") in ("pending", "unavailable") and ml is not None:
            add(f"{p}.secondary: status {s.get('status')} requires meets_limit null")
        if req:
            if req.get("secondary_metric") and s.get("name") != req["secondary_metric"]:
                add(f"{p}.secondary.name {s.get('name')!r} != request {req['secondary_metric']!r}")
            if req.get("secondary_operator") and s.get("operator") != req["secondary_operator"]:
                add(f"{p}.secondary.operator {s.get('operator')!r} != request {req['secondary_operator']!r}")
            lim = _to_float(req.get("secondary_limit_pct"))
            if lim is not None and _is_num(s.get("limit")) and abs(s["limit"] - lim) > 1e-9:
                add(f"{p}.secondary.limit {s['limit']} != request {lim:g}")


def _check_comparisons(cid, items, add):
    for i, c in enumerate(items):
        p = f"{cid} comparisons[{i}]"
        st = c.get("status")
        if st not in ("analyzed", "proposed"):
            add(f"{p}: status must be analyzed|proposed")
        for k in ("arms", "varied", "held_fixed"):
            if not _str_list(c.get(k)):
                add(f"{p}.{k} must be a list of strings")
        if st == "analyzed":
            if not _is_str(c.get("comparison_id")):
                add(f"{p}: analyzed requires comparison_id string")
            if not _is_str(c.get("finding")):
                add(f"{p}: analyzed requires finding")
        elif st == "proposed":
            if c.get("comparison_id") is not None:
                add(f"{p}: proposed requires comparison_id null")
            if not _is_str(c.get("decision_rule")):
                add(f"{p}: proposed requires decision_rule")
        for k in ("estimated_cost_usd", "available_for_test_usd"):
            if k in c and not _is_num(c[k]):
                add(f"{p}.{k} must be a number")
        for k in ("fits_budget", "fits_deadline"):
            if k in c and not isinstance(c[k], bool):
                add(f"{p}.{k} must be a boolean")


def _check_creative(cid, items, add):
    for i, c in enumerate(items):
        p = f"{cid} creative_recommendations[{i}]"
        if "ad_variant_id" not in c or not (c["ad_variant_id"] is None or _is_str(c["ad_variant_id"])):
            add(f"{p}: ad_variant_id must be string or null")
        if not _is_str(c.get("element")):
            add(f"{p}: element must be a non-empty string")
        if not _is_str(c.get("proposed_change")):
            add(f"{p}: proposed_change must be a non-empty string")


def _check_evidence(cid, items, add):
    for i, e in enumerate(items):
        p = f"{cid} evidence_refs[{i}]"
        sid = e.get("source_id")
        if not _is_str(sid) or not SOURCE_ID_RE.match(sid):
            add(f"{p}: unrecognized source_id {sid!r}")
        if not _is_str(e.get("detail")):
            add(f"{p}: detail must be a non-empty string")


def validate_output(path: Path | str, requests_path: Path | str, *, strict: bool = True,
                    case_ids: Iterable[str] | None = None) -> list[str]:
    """Return a list of problems (empty == valid).

    ``case_ids`` restricts the *coverage* check to those ids (a partial run); rows are still
    validated against the full request file, and rows outside the request file are flagged.

    strict=False skips cross-checks against the request (budget sum and secondary
    metric/operator/limit) and the source_id format check.
    """
    problems: list[str] = []
    add = problems.append
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        add("file starts with a UTF-8 BOM")
    if b"\r" in raw:
        add("file contains CR characters (LF line endings required)")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        return problems + [f"file is not valid UTF-8: {e}"]
    if CREDENTIAL_RE.search(text):
        add(f"credential-looking string found: {CREDENTIAL_RE.search(text).group(0)!r}")

    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        return problems + ["file is empty"]
    if header != HEADER:
        add(f"header mismatch: {header}")
        return problems

    with open(requests_path, newline="", encoding="utf-8") as f:
        requests = {r["case_id"]: r for r in csv.DictReader(f)}
    seen: set[str] = set()
    for lineno, rec in enumerate(reader, start=2):
        if not rec:
            continue
        if len(rec) != len(HEADER):
            add(f"line {lineno}: expected {len(HEADER)} columns, got {len(rec)}")
            continue
        row = dict(zip(HEADER, rec))
        cid = row["case_id"]
        if cid in seen:
            add(f"duplicate case_id {cid}")
        seen.add(cid)
        if cid not in requests:
            add(f"unexpected case_id {cid}")
        req = requests.get(cid) if strict else None

        parsed: dict[str, list] = {}
        for col in JSON_COLUMNS:
            cell = row[col]
            try:
                v = json.loads(cell, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            except ValueError as e:
                add(f"{cid} {col}: invalid JSON ({e})")
                continue
            if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
                add(f"{cid} {col}: must be a JSON array of objects")
                continue
            if "\n" in cell:
                add(f"{cid} {col}: must be single-line")
            parsed[col] = v

        unalloc = None
        try:
            unalloc = float(row["unallocated_budget_usd"])
            if not math.isfinite(unalloc):
                raise ValueError
        except ValueError:
            add(f"{cid}: unallocated_budget_usd not a finite number: {row['unallocated_budget_usd']!r}")
            unalloc = None
        if not row["rationale"].strip():
            add(f"{cid}: rationale is empty")

        if "allocations_json" in parsed:
            _check_allocations(cid, parsed["allocations_json"], req, add, unalloc)
        if "decision_metrics_json" in parsed:
            _check_metrics(cid, parsed["decision_metrics_json"], req, add)
        if "creative_recommendations_json" in parsed:
            _check_creative(cid, parsed["creative_recommendations_json"], add)
        if "comparisons_json" in parsed:
            _check_comparisons(cid, parsed["comparisons_json"], add)
        if "evidence_refs_json" in parsed:
            if strict:
                _check_evidence(cid, parsed["evidence_refs_json"], add)
            else:
                for i, e in enumerate(parsed["evidence_refs_json"]):
                    if not _is_str(e.get("source_id")) or not _is_str(e.get("detail")):
                        add(f"{cid} evidence_refs[{i}]: source_id and detail must be non-empty strings")

    for cid in (requests if case_ids is None else list(dict.fromkeys(case_ids))):
        if cid not in seen:
            add(f"missing case_id {cid}")
    return problems


def validate_output_or_raise(path, requests_path, *, strict: bool = True) -> None:
    problems = validate_output(path, requests_path, strict=strict)
    if problems:
        raise ValidationError(problems)
