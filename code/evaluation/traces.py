"""Agent trace loading (issue #27 schema).

``--traces DIR`` is a directory holding one trace per case: ``<case_id>.jsonl`` written by
:mod:`campaign_agent.agent.trace` (one event per line; ``event`` is one of ``run_start``, ``request``,
``tool_call``, ``model_call``, ``stage``, ``validation``, ``final_row``, ``run_end``).  A
``<case_id>.json`` file (an object or an array of events) and a ``<case_id>_*`` suffix are still
tolerated.

:meth:`Trace.tool_names` returns the names of the tools the agent actually called (``tool_call``
events); for traces without that schema it falls back to any ``tool`` / ``name`` / ``function`` key.
:meth:`Trace.mentions` is a case-insensitive substring search over the raw text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_NAME_KEYS = ("tool", "tool_name", "name", "function", "action")
TOOL_EVENT = "tool_call"


@dataclass(slots=True)
class Trace:
    case_id: str
    path: Path
    events: list[Any]
    text: str

    # ---- schema-aware accessors ---------------------------------------------
    @property
    def has_schema(self) -> bool:
        return any(isinstance(e, dict) and e.get("event") for e in self.events)

    def events_of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if isinstance(e, dict) and e.get("event") == kind]

    def tool_calls(self) -> list[dict[str, Any]]:
        return self.events_of(TOOL_EVENT)

    def tool_names(self) -> set[str]:
        """Lower-cased names of the tools called (``tool_call`` events; generic fallback otherwise)."""
        if self.has_schema:
            return {str(e["name"]).lower() for e in self.tool_calls() if isinstance(e.get("name"), str)}
        names: set[str] = set()

        def walk(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if k in _NAME_KEYS and isinstance(v, str):
                        names.add(v.lower())
                    elif k in _NAME_KEYS and isinstance(v, dict) and isinstance(v.get("name"), str):
                        names.add(v["name"].lower())
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(self.events)
        return names

    def source_ids(self) -> set[str]:
        """Every record id the tool calls reported as their basis."""
        out: set[str] = set()
        for e in self.tool_calls():
            out.update(s for s in e.get("source_ids", ()) if isinstance(s, str))
        return out

    def final_row(self) -> dict[str, Any] | None:
        rows = self.events_of("final_row")
        return rows[-1].get("row") if rows else None

    def mentions(self, needle: str) -> bool:
        return needle.lower() in self.text.lower()


def load_trace(path: Path) -> Trace | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    events: list[Any]
    try:
        if path.suffix == ".jsonl":
            events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        else:
            data = json.loads(raw)
            events = data if isinstance(data, list) else [data]
    except ValueError:
        events = []  # unparseable: keep the raw text so substring checks still work
    return Trace(path.stem, path, events, raw)


def find_traces(directory: Path | str | None) -> dict[str, Path]:
    """Map case_id -> trace file for every ``case_*`` .json/.jsonl file in ``directory``."""
    if directory is None:
        return {}
    out: dict[str, Path] = {}
    for p in sorted(Path(directory).glob("case_*")):
        if p.suffix in (".json", ".jsonl"):
            parts = p.stem.split("_")
            if len(parts) >= 2:
                out.setdefault("_".join(parts[:2]), p)
    return out
