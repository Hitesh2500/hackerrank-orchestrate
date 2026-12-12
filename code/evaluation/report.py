"""Run all checks over an output file and render ``evaluation.md`` (issue #33)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from campaign_agent.data import DataStore, load_requests

from .checks import (
    CATEGORIES,
    FAIL,
    PASS,
    SKIP,
    WARN,
    CaseContext,
    CaseVerdict,
    CheckProvider,
    evaluate_case,
)
from .rows import load_output
from .traces import find_traces, load_trace

GROUPS = (("contract", "Contract"), ("evidence", "Evidence"), ("reasoning", "Reasoning"), ("decision", "Decision"))
VERDICTS = ("pass", "partial", "fail")


@dataclass(slots=True)
class EvaluationRun:
    verdicts: list[CaseVerdict]
    output_path: str
    requests_path: str
    traces_dir: str | None
    started: str
    archetypes: dict[str, list[str]] = field(default_factory=dict)  # case_id -> archetype ids
    file_problems: list[str] = field(default_factory=list)
    extra_output_ids: list[str] = field(default_factory=list)

    @property
    def counts(self) -> Counter:
        return Counter(v.verdict for v in self.verdicts)


def run_evaluation(
    output_path: Path | str,
    requests_path: Path | str,
    traces_dir: Path | str | None = None,
    *,
    store: DataStore | None = None,
    extra_providers: Iterable[CheckProvider] = (),
    now: datetime | None = None,
) -> EvaluationRun:
    """Evaluate every request in ``requests_path``; returns exactly one verdict per request case_id."""
    requests = load_requests(requests_path)
    ids = [q.case_id for q in requests]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{requests_path}: duplicate case_id in requests")
    rows, file_problems = load_output(output_path)
    traces = find_traces(traces_dir)
    own = store is None
    store = store or DataStore()
    verdicts: list[CaseVerdict] = []
    archetypes: dict[str, list[str]] = {}
    try:
        for q in requests:
            found = rows.get(q.case_id, [])
            trace_path = traces.get(q.case_id)
            ctx = CaseContext(
                request=q, row=found[0] if found else None, store=store,
                trace=load_trace(trace_path) if trace_path else None,
                trace_dir_given=traces_dir is not None, duplicate_rows=max(len(found) - 1, 0),
            )
            verdicts.append(evaluate_case(ctx, extra_providers=extra_providers))
            archetypes[q.case_id] = list(ctx.constraints.archetypes)
    finally:
        if own:
            store.close()
    if [v.case_id for v in verdicts] != ids:  # exactly one verdict per request, in request order
        raise AssertionError("verdicts do not cover the requests exactly once")
    extra = sorted(set(rows) - set(ids))
    if extra:
        file_problems.append(f"{len(extra)} output row(s) with case_id not in the requests file: {', '.join(extra[:5])}")
    dups = sorted(c for c, r in rows.items() if len(r) > 1)
    if dups:
        file_problems.append(f"duplicate case_id rows: {', '.join(dups[:5])}")
    started = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")
    return EvaluationRun(verdicts, str(output_path), str(requests_path),
                         None if traces_dir is None else str(traces_dir), started, archetypes, file_problems, extra)


# ------------------------------------------------------------------ rendering
def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_cell(str(c)) for c in r) + " |" for r in rows]
    return out


def archetype_table(run: EvaluationRun) -> list[list[str]]:
    """Rows ``[archetype, cases, pass, partial, fail]``; a case counts under each of its archetypes."""
    tally: dict[str, Counter] = {}
    for v in run.verdicts:
        for a in run.archetypes.get(v.case_id) or ["(none)"]:
            tally.setdefault(a, Counter())[v.verdict] += 1
    return [[a, sum(c.values()), c["pass"], c["partial"], c["fail"]]
            for a, c in sorted(tally.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))]


def check_table(run: EvaluationRun) -> list[list[str]]:
    """Rows ``[check, category, pass, warn, fail, skip]`` over all cases."""
    tally: dict[tuple[str, str], Counter] = {}
    for v in run.verdicts:
        for r in v.results:
            tally.setdefault((r.name, r.category), Counter())[r.status] += 1
    order = {c: i for i, c in enumerate(CATEGORIES)}
    rows = [[n, cat, c[PASS], c[WARN], c[FAIL], c[SKIP]] for (n, cat), c in tally.items()]
    return sorted(rows, key=lambda r: (order.get(r[1], 9), -(r[4] + r[3]), r[0]))


def _case_section(v: CaseVerdict) -> list[str]:
    out = [f"### {v.case_id} — {v.verdict.upper()}", "", v.reason, ""]
    n = Counter(r.status for r in v.results)
    out.append(f"Checks: {n[PASS]} passed, {n[WARN]} warning, {n[FAIL]} failed, {n[SKIP]} skipped.")
    for cat, title in GROUPS:
        flagged = [r for r in v.results if r.category == cat and r.status in (FAIL, WARN)]
        ok = sum(1 for r in v.results if r.category == cat and r.status == PASS)
        if not flagged:
            continue
        out += ["", f"**{title}** ({ok} passed)"]
        for r in flagged:
            ids = f" [{', '.join(r.source_ids[:6])}]" if r.source_ids else ""
            out.append(f"- {r.status.upper()} `{r.name}`: {r.detail}{ids}")
    out.append("")
    return out


def render_markdown(run: EvaluationRun) -> str:
    c = run.counts
    lines = [
        "# Evaluation report",
        "",
        f"- Run: {run.started}",
        f"- Output: `{run.output_path}`",
        f"- Requests: `{run.requests_path}`",
        f"- Traces: `{run.traces_dir}`" if run.traces_dir else "- Traces: none supplied (trace checks skipped)",
        f"- Verdicts: **{len(run.verdicts)} cases** — {c['pass']} pass, {c['partial']} partial, {c['fail']} fail",
        "",
        "Verdicts: `fail` = a contract or decision check failed, or a post-cutoff record was cited; "
        "`partial` = any other failed or warning check; `pass` = all checks passed. "
        "Evidence = right records at the cutoff, Reasoning = metrics/comparisons/test design recomputed from raw data, "
        "Decision = eligibility, caps, budget and secondary limit.",
        "",
    ]
    if run.file_problems:
        lines += ["## File-level problems", ""] + [f"- {p}" for p in run.file_problems] + [""]
    lines += ["## Summary by archetype", ""]
    lines += _table(["archetype", "cases", "pass", "partial", "fail"], archetype_table(run))
    lines += ["", "## Summary by check", ""]
    lines += _table(["check", "category", "pass", "warn", "fail", "skip"], check_table(run))
    lines += ["", "## Case verdicts", ""]
    for v in run.verdicts:
        lines += _case_section(v)
    return "\n".join(lines).rstrip("\n") + "\n"


def write_markdown(run: EvaluationRun, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown(run), encoding="utf-8", newline="\n")


def write_json(run: EvaluationRun, path: Path | str) -> None:
    doc = {
        "run": run.started, "output": run.output_path, "requests": run.requests_path, "traces": run.traces_dir,
        "counts": {k: run.counts[k] for k in VERDICTS}, "file_problems": run.file_problems,
        "cases": [{**v.to_dict(), "archetypes": run.archetypes.get(v.case_id, [])} for v in run.verdicts],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
