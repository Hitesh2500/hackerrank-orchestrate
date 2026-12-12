"""Agent trace loading (schema TBD, issue #27).

``--traces DIR`` is a directory holding one trace per case: ``<case_id>.json`` (an
object or an array) or ``<case_id>.jsonl`` (one event per line); a ``<case_id>_*``
suffix is tolerated.  The loader is schema-agnostic: it keeps the parsed events and
a flat text blob; :func:`tool_names` collects whatever looks like a tool/function name.
When the trace schema is fixed, replace :func:`tool_names` / :func:`mentions` only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_NAME_KEYS = ("tool", "tool_name", "name", "function", "action")


@dataclass(slots=True)
class Trace:
    case_id: str
    path: Path
    events: list[Any]
    text: str

    def tool_names(self) -> set[str]:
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
