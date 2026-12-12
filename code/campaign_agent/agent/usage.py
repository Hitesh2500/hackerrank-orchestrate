"""Token / call accounting aggregated from ``model_call`` trace events (feeds issue #28's report).

Pure: no I/O except :func:`load_ledger`, which reads ``<case_id>.jsonl`` files.  Nothing here writes
``usage_report.md`` and nothing prices tokens (prices belong to the provider config, issue #28).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping


@dataclass(slots=True)
class ModelUsage:
    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    latency_ms: float = 0.0
    cases: set[str] = field(default_factory=set)
    purposes: dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "model": self.model, "calls": self.calls,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens, "cache_hits": self.cache_hits,
            "latency_ms": round(self.latency_ms, 3), "cases": len(self.cases),
            "purposes": dict(sorted(self.purposes.items())),
        }


@dataclass(slots=True)
class UsageLedger:
    by_model: dict[tuple[str, str], ModelUsage] = field(default_factory=dict)
    traces: int = 0  # trace files / event streams that were added

    # ---- accumulation ---------------------------------------------------------
    def add_event(self, event: Mapping[str, Any]) -> bool:
        """Add one trace event; non-``model_call`` events are ignored (returns False)."""
        if event.get("event") != "model_call":
            return False
        key = (str(event.get("provider") or "unknown"), str(event.get("model") or "unknown"))
        u = self.by_model.setdefault(key, ModelUsage(*key))
        u.calls += 1
        u.input_tokens += _int(event.get("input_tokens"))
        u.output_tokens += _int(event.get("output_tokens"))
        u.cache_hits += 1 if event.get("cache_hit") else 0
        u.latency_ms += float(event.get("latency_ms") or 0.0)
        if event.get("case_id"):
            u.cases.add(str(event["case_id"]))
        purpose = str(event.get("purpose") or "")
        u.purposes[purpose] = u.purposes.get(purpose, 0) + 1
        return True

    def add_events(self, events: Iterable[Mapping[str, Any]]) -> "UsageLedger":
        self.traces += 1
        for e in events:
            self.add_event(e)
        return self

    # ---- views ------------------------------------------------------------------
    @property
    def calls(self) -> int:
        return sum(u.calls for u in self.by_model.values())

    @property
    def input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(u.output_tokens for u in self.by_model.values())

    def rows(self) -> list[ModelUsage]:
        return [self.by_model[k] for k in sorted(self.by_model)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "traces": self.traces, "calls": self.calls, "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens, "models": [u.to_dict() for u in self.rows()],
        }


def _int(v: Any) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def load_ledger(traces_dir: Path | str) -> UsageLedger:
    """Aggregate every ``case_*.jsonl`` under ``traces_dir`` (unparseable lines are skipped)."""
    ledger = UsageLedger()
    for path in sorted(Path(traces_dir).glob("case_*.jsonl")):
        events = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        ledger.add_events(events)
    return ledger
