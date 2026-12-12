"""Per-case agent traces (issue #27): one JSONL file per case, ``<traces_dir>/<case_id>.jsonl``.

Every line is one JSON object with the common fields ``event`` (type), ``seq`` (0-based position),
``ts`` (UTC ISO-8601) and ``case_id``.  Event types, in the order a finished trace contains them::

    run_start   case_id, as_of, mode ("llm" | "deterministic"), code_version (git short sha | "unknown"),
                started_at
    request     request (the request row as given: ids, question, as_of, budget, objective, ...)
    tool_call   name, args, ok, result_summary (<= 300 chars), source_ids (<= 40 listed, ``source_ids_total``),
                latency_ms, [error {code, message}]                      (zero or more)
    model_call  provider, model, input_tokens, output_tokens, latency_ms, cache_hit, purpose
                (none while the pipeline is deterministic; issue #28 aggregates them)   (zero or more)
    stage       name, summary (short dict/str), duration_ms              (zero or more)
    validation  name ("evidence_refs" | "output_contract" | ...), ok, problems (<= 10), problem_count
    final_row   row (the PlanRow exactly as written to ``output.csv``, as JSON columns)
    run_end     status ("ok" | "error"), duration_ms, [error]

``tool_call`` / ``model_call`` / ``stage`` / ``validation`` may interleave in any order between
``request`` and ``final_row``; ``run_start`` is always first and ``run_end`` always last.

Traces hold summaries, never full tool payloads, and are scrubbed: values under credential-looking
keys (``api_key``, ``authorization``, ``password``, ``secret``, ``cookie``, ``token`` -- but not
``*_tokens`` counters) are replaced by ``"[redacted]"`` and credential-looking strings are masked.
Nothing from the environment or request headers is ever recorded.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import Any, Mapping

from campaign_agent.paths import CODE_DIR

EVENT_TYPES = ("run_start", "request", "tool_call", "model_call", "stage", "validation", "final_row", "run_end")
MAX_SUMMARY_CHARS = 300
MAX_LISTED_SOURCE_IDS = 40
MAX_PROBLEMS = 10
MAX_STR_CHARS = 400  # per string value inside args / stage summaries

_SECRET_KEY_RE = re.compile(r"(api[_-]?key|secret|password|passwd|authorization|credential|cookie|bearer|^token$|_token$|^auth)", re.I)
_SECRET_VALUE_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}|bearer\s+[A-Za-z0-9._\-]{12,}|-----BEGIN[^-]*-----", re.I)
REDACTED = "[redacted]"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@cache
def code_version() -> str:
    """Short git sha of the checkout (read-only ``git rev-parse``), else ``'unknown'``."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=CODE_DIR, capture_output=True, text=True, timeout=5,
            env={k: v for k, v in os.environ.items() if k in ("PATH", "HOME")},
        )
        sha = out.stdout.strip()
        return sha if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{4,40}", sha) else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def scrub(obj: Any, *, max_str: int | None = MAX_STR_CHARS, _depth: int = 0) -> Any:
    """JSON-safe copy with secrets masked and long strings capped."""
    if _depth > 12:
        return "[truncated]"
    if is_dataclass(obj) and not isinstance(obj, type):
        obj = asdict(obj)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            out[ks] = REDACTED if _SECRET_KEY_RE.search(ks) else scrub(v, max_str=max_str, _depth=_depth + 1)
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=str) if isinstance(obj, (set, frozenset)) else obj
        return [scrub(v, max_str=max_str, _depth=_depth + 1) for v in items]
    if isinstance(obj, str):
        s = _SECRET_VALUE_RE.sub(REDACTED, obj)
        return s if max_str is None or len(s) <= max_str else s[: max_str - 1] + "…"
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    return scrub(str(obj), max_str=max_str, _depth=_depth + 1)


def _row_json(row: Any) -> dict[str, Any]:
    """The PlanRow as written (JSON columns), not capped: this is the submitted decision."""
    d = asdict(row) if is_dataclass(row) and not isinstance(row, type) else dict(row)
    return json.loads(json.dumps(d, ensure_ascii=False, allow_nan=False))


class Tracer:
    """Collects the events of one case; ``close()`` writes the JSONL file atomically.

    ``directory=None`` keeps the events in memory only (``.events``), which is what tests and
    ``--no-traces`` runs with an explicit tracer use.
    """

    def __init__(self, case_id: str, directory: Path | str | None = None, *, clock=time.perf_counter):
        self.case_id = case_id
        self.directory = Path(directory) if directory is not None else None
        self.events: list[dict[str, Any]] = []
        self._clock = clock
        self._t0 = clock()
        self._closed = False
        self._processed_ms: float | None = None

    # ---- plumbing -----------------------------------------------------------
    @property
    def path(self) -> Path | None:
        return self.directory / f"{self.case_id}.jsonl" if self.directory is not None else None

    def _emit(self, event: str, **fields: Any) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError(f"trace for {self.case_id} is already closed")
        rec = {"event": event, "seq": len(self.events), "ts": utc_now(), "case_id": self.case_id, **fields}
        self.events.append(rec)
        return rec

    # ---- event helpers --------------------------------------------------------
    def run_start(self, as_of: str, mode: str = "deterministic", **extra: Any) -> None:
        self._t0 = self._clock()
        self._emit("run_start", as_of=as_of, mode=mode, code_version=code_version(), started_at=utc_now(),
                   **scrub(extra))

    def request(self, request: Any) -> None:
        self._emit("request", request=scrub(request, max_str=None))

    def tool_call(self, name: str, args: Mapping[str, Any] | None, result_summary: str, source_ids: list[str],
                  latency_ms: float, ok: bool = True, error: Mapping[str, Any] | None = None) -> None:
        ids = list(dict.fromkeys(source_ids))
        rec: dict[str, Any] = {
            "name": name,
            "args": scrub(dict(args or {})),
            "ok": bool(ok),
            "result_summary": _cap(str(scrub(result_summary)), MAX_SUMMARY_CHARS),
            "source_ids": ids[:MAX_LISTED_SOURCE_IDS],
            "source_ids_total": len(ids),
            "latency_ms": round(latency_ms, 3),
        }
        if error:
            rec["error"] = scrub(dict(error))
        self._emit("tool_call", **rec)

    def model_call(self, provider: str, model: str, input_tokens: int, output_tokens: int, latency_ms: float,
                   cache_hit: bool = False, purpose: str = "") -> None:
        self._emit("model_call", provider=provider, model=model, input_tokens=int(input_tokens),
                   output_tokens=int(output_tokens), latency_ms=round(latency_ms, 3), cache_hit=bool(cache_hit),
                   purpose=purpose)

    def stage(self, name: str, summary: Any = None, duration_ms: float | None = None) -> None:
        rec: dict[str, Any] = {"name": name, "summary": _cap_summary(scrub(summary))}
        if duration_ms is not None:
            rec["duration_ms"] = round(duration_ms, 3)
        self._emit("stage", **rec)

    def validation(self, name: str, problems: list[str] | tuple[str, ...] = (), ok: bool | None = None) -> None:
        problems = [str(p) for p in problems]
        self._emit("validation", name=name, ok=(not problems) if ok is None else ok,
                   problems=[_cap(str(scrub(p)), 240) for p in problems[:MAX_PROBLEMS]], problem_count=len(problems))

    def final_row(self, row: Any) -> None:
        self._emit("final_row", row=_row_json(row))

    def mark_processed(self) -> None:
        """Freeze the case's processing time (``run_end.duration_ms``); batch runs write the file later."""
        self._processed_ms = (self._clock() - self._t0) * 1000

    def run_end(self, status: str = "ok", error: str | None = None) -> None:
        extra = {"error": _cap(str(scrub(error)), 300)} if error else {}
        ms = self._processed_ms if self._processed_ms is not None else (self._clock() - self._t0) * 1000
        self._emit("run_end", status=status, duration_ms=round(ms, 3), **extra)

    # ---- output -----------------------------------------------------------------
    def to_jsonl(self) -> str:
        return "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                       for e in self.events)

    def close(self) -> Path | None:
        """Write the file (atomic replace) and stop accepting events.  Idempotent."""
        if self._closed:
            return self.path
        if not self.events or self.events[-1]["event"] != "run_end":
            self.run_end("incomplete")
        self._closed = True
        if self.directory is None:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        data = self.to_jsonl().encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=self.case_id + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return self.path


def _cap(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def _cap_summary(v: Any) -> Any:
    if isinstance(v, str):
        return _cap(v, MAX_SUMMARY_CHARS)
    if len(json.dumps(v, ensure_ascii=False)) <= 2 * MAX_SUMMARY_CHARS:
        return v
    return _cap(json.dumps(v, ensure_ascii=False), 2 * MAX_SUMMARY_CHARS)


def read_trace(path: Path | str) -> list[dict[str, Any]]:
    """Parse a trace JSONL file (tests, usage aggregation)."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_trace_events(events: list[dict[str, Any]], case_id: str | None = None) -> list[str]:
    """Structural problems of one case's events (empty == well-formed)."""
    problems: list[str] = []
    if not events:
        return ["empty trace"]
    kinds = [e.get("event") for e in events]
    for i, k in enumerate(kinds):
        if k not in EVENT_TYPES:
            problems.append(f"event {i}: unknown type {k!r}")
    if kinds[0] != "run_start":
        problems.append("first event is not run_start")
    if kinds[-1] != "run_end":
        problems.append("last event is not run_end")
    for need in ("request", "final_row"):
        if need not in kinds:
            problems.append(f"missing {need}")
    if "request" in kinds and "final_row" in kinds and kinds.index("request") > kinds.index("final_row"):
        problems.append("request after final_row")
    if [e.get("seq") for e in events] != list(range(len(events))):
        problems.append("seq is not 0..n-1")
    if case_id is not None and any(e.get("case_id") != case_id for e in events):
        problems.append("events with a different case_id")
    return problems
