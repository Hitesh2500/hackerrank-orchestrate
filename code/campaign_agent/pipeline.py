"""End-to-end deterministic pipeline: request -> :class:`PlanRow` (issue #11).

``build_plan(store, request) -> PlanResult`` runs, per request::

    extract_constraints -> plan_case (allocations + per-pair metrics) -> analyze_case_comparisons
      -> proposed_tests_fn (optional, see below) -> evidence refs -> validate_refs -> rationale

and ``run(requests_path, out_path, case_ids=None, use_llm=False)`` does that for a request file,
writes ``output.csv`` with :func:`campaign_agent.io.output.write_output` and validates the file.
The output is never hand-edited: fix the solution and rerun.

Design for a later LLM stage
============================
Every number (allocations, unallocated amount, decision metrics, analyzed comparisons' ids/arms,
feasibility figures of proposed tests) is computed deterministically *before* any prose.  Prose
slots are small, replaceable hooks (:class:`PipelineHooks`) that receive the finished
:class:`PlanResult` and may only return text / extra JSON objects:

``hooks.creative_fn(result) -> list[dict]``   creative_recommendations_json entries (+ optional
                                              ``source_ids`` to cite; stripped before writing)
``hooks.rationale_fn(result) -> str``         replaces the templated rationale
``hooks.proposed_tests_fn(store, request, constraints, plan, pairs) -> list[dict]``
                                              proposed-test entries (see contract below)

Proposed-test contract (``campaign_agent.engine.test_design.propose_tests``)
---------------------------------------------------------------------------
Returns ``comparisons_json`` entries with ``status == 'proposed'`` (``comparison_id`` null,
``arms``/``varied``/``held_fixed`` string lists, ``decision_rule``) and, when the request prices
the test, ``estimated_cost_usd`` / ``available_for_test_usd`` / ``fits_budget`` / ``fits_deadline``.
An entry may carry an extra ``source_ids`` list (records the proposal relies on: deliveries, ads,
video segments, ...): the pipeline adds a cited evidence ref for each id and **strips the key**
before writing.  A missing module (``ImportError``) or a failing call yields ``[]`` plus a note, so
a broken test designer can never break the run.
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from campaign_agent.agent.tools import ToolRegistry, media_type
from campaign_agent.agent.trace import Tracer
from campaign_agent.constraints import extract_constraints
from campaign_agent.constraints.models import RequestConstraints
from campaign_agent.data import DataStore, load_requests
from campaign_agent.data.models import ABTestRow, Request
from campaign_agent.engine import allocator as al
from campaign_agent.engine.ab_analysis import ComparisonResult, analyze_case_comparisons
from campaign_agent.engine.allocator import AllocationPlan
from campaign_agent.engine.evidence import (
    EvidenceCollector,
    Ref,
    ref_for_scope,
    refs_for_ad,
    refs_for_case,
    refs_for_delivery,
    refs_for_request,
    refs_for_video_segment,
    validate_refs,
    place_name,
    _ad_limit_detail,
)
from campaign_agent.engine.limits import CapacityModel, build_capacity
from campaign_agent.engine.metrics import PairMetrics
from campaign_agent.engine.rationale import build_rationale
from campaign_agent.io.output import PlanRow, validate_output, write_output
from campaign_agent.paths import DEFAULT_OUTPUT_PATH, DEFAULT_REQUESTS_PATH

ProposedTestsFn = Callable[..., list[dict[str, Any]]]


# --------------------------------------------------------------------------
# hooks
# --------------------------------------------------------------------------
def default_proposed_tests_fn(store, request, constraints, plan, pairs) -> list[dict[str, Any]]:
    """``engine.test_design.propose_tests`` when importable, else no proposals."""
    try:
        from campaign_agent.engine.test_design import propose_tests
    except ImportError:
        return []
    return propose_tests(store, request, constraints, plan, pairs)


@dataclass(slots=True)
class PipelineHooks:
    """Replaceable stages.  ``None`` = deterministic default / not used."""

    proposed_tests_fn: ProposedTestsFn | None = default_proposed_tests_fn
    creative_fn: Callable[["PlanResult"], list[dict[str, Any]]] | None = None
    rationale_fn: Callable[["PlanResult"], str] | None = None


def default_hooks(store: DataStore) -> PipelineHooks:
    """Deterministic defaults: test designer plus creative candidates bound to ``store``."""
    from campaign_agent.engine.creative import make_creative_fn

    return PipelineHooks(creative_fn=make_creative_fn(store))


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass(slots=True)
class PlanResult:
    row: PlanRow
    request: Request
    constraints: RequestConstraints
    plan: AllocationPlan
    pairs: list[PairMetrics]
    comparisons: list[ComparisonResult]
    proposed: list[dict[str, Any]]  # as written (``source_ids`` stripped)
    evidence: EvidenceCollector
    capacity: CapacityModel
    notes: list[str] = field(default_factory=list)
    ref_problems: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def case_id(self) -> str:
        return self.request.case_id


@dataclass(slots=True)
class RunSummary:
    cases: int
    allocated_usd: float
    unallocated_usd: float
    seconds: float
    out_path: Path
    problems: list[str] = field(default_factory=list)  # output validation problems
    ref_problem_cases: list[str] = field(default_factory=list)
    note_cases: int = 0
    traces_dir: Path | None = None
    traces_written: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems

    def render(self) -> str:
        lines = [
            f"cases={self.cases} allocated=${self.allocated_usd:,.2f} unallocated=${self.unallocated_usd:,.2f} "
            f"time={self.seconds:.1f}s out={self.out_path}",
        ]
        if self.ref_problem_cases:
            lines.append(f"warning: evidence validation problems in {len(self.ref_problem_cases)} case(s): "
                         + ", ".join(self.ref_problem_cases[:10]))
        if self.traces_dir is not None:
            lines.append(f"traces: {self.traces_written} written to {self.traces_dir}")
        lines.append(f"output validation: {'OK' if self.ok else f'{len(self.problems)} problem(s)'}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# citation helpers
# --------------------------------------------------------------------------
def ref_for_source_id(store: DataStore, request: Request, sid: str) -> list[Ref]:
    """A short factual :class:`Ref` for any citable id (used for ids exposed by test proposals and
    for evidence the base builders do not cover).  Unknown ids yield no ref."""
    sid = sid.strip()
    case_scopes = {s.scope_id: s for s in store.scopes(request.case_id)}
    if sid == request.case_id:
        return refs_for_request(request)
    rec = store.get_record(sid)
    if rec is None:
        return []
    if sid.startswith("scope_"):
        return [ref_for_scope(rec)]
    if sid.startswith("delivery_"):
        return refs_for_delivery(rec, case_scopes.get(rec.scope_id) or store.scope(rec.scope_id),
                                 peer=rec.scope_id not in case_scopes)
    if sid.startswith("ad_"):
        return refs_for_ad(rec, peer=rec.ad_source == "peer")
    if sid.startswith("video-segment_"):
        return refs_for_video_segment(rec)
    if sid.startswith("ad-limit_"):
        return [Ref(sid, _ad_limit_detail(rec, case_scopes.get(rec.scope_id)), "ad-limit")]
    if sid.startswith("ab-test_"):
        return [ab_test_ref(store, request, sid, rec)]
    if sid.startswith(("outcome-report_", "secondary-report_")):
        d = store.delivery(rec.delivery_id)
        sc = case_scopes.get(d.scope_id) if d else None
        what = getattr(rec, "metric", None) or getattr(rec, "event", "outcome")
        return [Ref(sid, f"{what.replace('_', ' ').capitalize()} report for {rec.delivery_id}"
                         + (f" ({d.ad_id} in {place_name(sc)})." if d else "."), sid.rsplit("_", 1)[0])]
    return []


def ab_test_ref(store: DataStore, request: Request, comparison_id: str, rows: Sequence[ABTestRow],
                varied: Iterable[str] = ()) -> Ref:
    d = store.delivery(rows[0].delivery_id)
    sc = store.scope(d.scope_id) if d else None
    changed = "; ".join(varied) or rows[0].changed_element.rstrip(".")
    return Ref(comparison_id, f"{place_name(sc)} comparison of {len(set(r.arm_id for r in rows))} arms: {changed}.",
               "ab-test")


def _best_by_objective(request: Request, keys: Iterable[tuple[str, str]], by_key: dict[tuple[str, str], PairMetrics]
                       ) -> list[tuple[str, str]]:
    """Placements with a known primary value, best on the objective first (ties by ids)."""
    known = [k for k in keys if k in by_key and by_key[k].primary.value is not None]
    sign = 1 if request.objective == "cost_per_outcome" else -1
    return sorted(known, key=lambda k: (sign * by_key[k].primary.value, k[1], k[0]))


def _delivery_ref_pairs(request: Request, constraints: RequestConstraints, plan: AllocationPlan,
                        pairs: Sequence[PairMetrics]) -> list[PairMetrics]:
    """Pairs whose delivery facts back the plan.

    Every funded placement; when the question revisits pending evidence
    (``pending_evidence_revisit``) also the best-ranked placement held back for unsettled results.
    (Calibrated on the 37 samples: delivery precision 0.97 / recall 0.78.  Adding the failing
    "metric leader" or every held-back placement raised recall to at most 0.85 but cut precision
    to 0.54-0.83, so those citations are left to the LLM / creative stage.)
    """
    by_key = {p.key: p for p in pairs}
    keys: list[tuple[str, str]] = [(a.ad_id, a.scope_id) for a in plan.allocations if (a.ad_id, a.scope_id) in by_key]
    if "pending_evidence_revisit" in constraints.archetypes:
        pending = [(e.ad_id, e.scope_id) for e in plan.excluded
                   if e.ad_id and e.reason_code == al.SECONDARY_NOT_SETTLED]
        keys += _best_by_objective(request, pending, by_key)[:1]
    return [by_key[k] for k in dict.fromkeys(keys)]


# --------------------------------------------------------------------------
# build_plan
# --------------------------------------------------------------------------
def _strip(entry: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    clean = {k: v for k, v in entry.items() if k != "source_ids"}
    return clean, [s for s in entry.get("source_ids", ()) if isinstance(s, str)]


def build_plan(
    store: DataStore,
    request: Request,
    hooks: PipelineHooks | None = None,
    *,
    strict: bool = False,
    tracer: Tracer | None = None,
    trace_mode: str = "deterministic",
) -> PlanResult:
    """Run every deterministic stage for one request.

    ``strict=True`` raises ``ValueError`` when the evidence refs fail :func:`validate_refs`
    (tests); otherwise the problems are kept on the result (``ref_problems``) and in ``notes``.

    With a ``tracer`` (issue #27) the run is recorded: ``run_start``/``request``, the evidence
    retrieval through the agent :class:`ToolRegistry` (get_request, get_brief, list_scopes,
    query_performance, get_ad_limits, list_comparisons/get_ab_test, then inspect_creative /
    get_video_segments for the funded ads), one ``stage`` event per pipeline stage and the
    ``validation`` of the evidence refs.  The engine itself keeps computing from the data layer, so
    its numbers do not depend on the tracer; the tool results are cross-checked against it
    (``validation: tool_crosscheck``).  The tracer is *not* closed here: :func:`finish_trace`
    appends ``final_row`` / ``run_end`` once the row is written.
    """
    hooks = hooks or default_hooks(store)
    registry: ToolRegistry | None = None
    perf: dict[str, Any] | None = None
    if tracer is not None:
        if not tracer.events:
            tracer.run_start(request.as_of, trace_mode)
            tracer.request(asdict(request))
        registry = ToolRegistry.for_case(store, request, tracer)
        perf = _retrieve_case_evidence(registry)
    t: dict[str, float] = {}
    clock = time.perf_counter
    t0 = clock()
    notes: list[str] = []

    def lap(name: str, summary: Any = None) -> None:
        nonlocal t0
        now = clock()
        t[name] = now - t0
        if tracer is not None:
            tracer.stage(name, summary, (now - t0) * 1000)
        t0 = now

    constraints = extract_constraints(request.question, asdict(request))
    lap("constraints", {"archetypes": sorted(constraints.archetypes), "asks_for_counts": bool(constraints.asks_for_counts)})
    plan, pairs = al.plan_case(store, request, constraints)
    notes += plan.notes
    lap("plan", {"allocations": len(plan.allocations), "allocated_usd": plan.allocated_usd,
                 "unallocated_usd": plan.unallocated_budget_usd, "excluded": len(plan.excluded), "notes": len(plan.notes)})

    include_counts = bool(constraints.asks_for_counts or constraints.per_arm_media_usd is not None)
    metrics_json = [p.to_json(include_counts) for p in pairs]
    lap("metrics", {"pairs": len(pairs), "pending": sum(1 for p in pairs if "pending" in (p.primary.status, p.secondary.status)),
                    "unavailable": sum(1 for p in pairs if "unavailable" in (p.primary.status, p.secondary.status))})

    comparisons = analyze_case_comparisons(store, request)
    comparisons_json: list[dict[str, Any]] = [c.to_json() for c in comparisons]
    lap("comparisons", {"analyzed": [c.comparison_id for c in comparisons]})

    proposed: list[dict[str, Any]] = []
    proposed_ids: list[str] = []
    if hooks.proposed_tests_fn is not None:
        try:
            for entry in hooks.proposed_tests_fn(store, request, constraints, plan, pairs) or []:
                clean, ids = _strip(entry)
                proposed.append(clean)
                proposed_ids += ids
        except Exception as exc:  # a broken designer must not break the run
            notes.append(f"proposed tests unavailable: {type(exc).__name__}: {exc}")
            proposed, proposed_ids = [], []
    comparisons_json += proposed
    lap("proposed_tests", {"proposed": len(proposed), "available": hooks.proposed_tests_fn is not None})

    # ---- evidence ----------------------------------------------------------
    capacity = build_capacity(store, request, constraints)
    ev = EvidenceCollector()
    ev.extend(refs_for_case(store, request, pairs, capacity))
    scopes = {s.scope_id: s for s in store.scopes(request.case_id)}
    for p in _delivery_ref_pairs(request, constraints, plan, pairs):
        for did in p.delivery_ids:
            d = store.delivery(did)
            if d is not None:
                ev.extend(refs_for_delivery(d, scopes.get(d.scope_id)))
    if "creative_asset_eligibility" in constraints.archetypes:  # creative eligibility rests on the ads' assets
        for ad_id in dict.fromkeys(a.ad_id for a in plan.allocations):
            ad = store.ad(ad_id)
            if ad is not None:
                ev.extend(refs_for_ad(ad))
    for c in comparisons:
        ev.extend([ab_test_ref(store, request, c.comparison_id, store.ab_test(c.comparison_id), c.varied)])
    for sid in proposed_ids:
        ev.extend(ref_for_source_id(store, request, sid))
    creative: list[dict[str, Any]] = []
    if hooks.creative_fn is not None:
        pending = PlanResult(PlanRow(request.case_id), request, constraints, plan, pairs, comparisons,
                             proposed, ev, capacity, notes)
        for entry in hooks.creative_fn(pending) or []:
            clean, ids = _strip(entry)
            creative.append(clean)
            for sid in ids + ([clean["source_id"]] if isinstance(clean.get("source_id"), str) else []):
                ev.extend(ref_for_source_id(store, request, sid))
    lap("evidence", {"refs": len(ev.refs), "creative_entries": len(creative)})

    ref_problems = validate_refs(ev.refs, store, request, peer_ids=ev.peer_ids)
    if tracer is not None:
        tracer.validation("evidence_refs", ref_problems)
    if ref_problems:
        notes.append(f"evidence validation: {len(ref_problems)} problem(s)")
        if strict:
            raise ValueError(f"{request.case_id}: evidence refs invalid: " + "; ".join(ref_problems[:5]))
    lap("validate_refs", {"problems": len(ref_problems)})

    row = PlanRow(
        case_id=request.case_id,
        allocations=plan.to_json(),
        unallocated_budget_usd=plan.unallocated_budget_usd,
        decision_metrics=metrics_json,
        creative_recommendations=creative,
        comparisons=comparisons_json,
        evidence_refs=ev.to_json(),
        rationale="",
    )
    result = PlanResult(row, request, constraints, plan, pairs, comparisons, proposed, ev, capacity,
                        notes, ref_problems, t)
    rationale = build_rationale(store, request, plan, pairs, proposed)
    if hooks.rationale_fn is not None:
        rationale = hooks.rationale_fn(result) or rationale
    row.rationale = rationale
    lap("rationale", {"chars": len(rationale)})
    if registry is not None:
        _trace_creative_inspection(registry, result)
        tracer.validation("tool_crosscheck", _crosscheck(perf, pairs))
        tracer.mark_processed()
    return result


# --------------------------------------------------------------------------
# tracing helpers (issue #27)
# --------------------------------------------------------------------------
def _retrieve_case_evidence(reg: ToolRegistry) -> dict[str, Any]:
    """The retrieval calls an agent would make first; returns the ``query_performance`` result."""
    reg.call("get_request")
    reg.call("get_brief")
    reg.call("list_scopes")
    perf = reg.call("query_performance")
    reg.call("get_ad_limits")
    listed = reg.call("list_comparisons")
    for c in (listed.get("data") or {}).get("comparisons", []):
        reg.call("get_ab_test", {"comparison_id": c["comparison_id"]})
    return perf


def _trace_creative_inspection(reg: ToolRegistry, result: "PlanResult", max_ads: int = 6, max_videos: int = 3) -> None:
    """Inspect the creative of the funded ads (and the video segments of the funded video ads)."""
    store = reg.ctx.store
    funded = list(dict.fromkeys(a.ad_id for a in result.plan.allocations))[:max_ads]
    videos = 0
    for ad_id in funded:
        reg.call("inspect_creative", {"ad_id": ad_id})
        ad = store.ad(ad_id)
        if ad is not None and media_type(ad.media_path) == "video" and videos < max_videos:
            did = next((p.delivery_ids[0] for p in result.pairs if p.ad_id == ad_id and p.delivery_ids), None)
            if did:
                reg.call("get_video_segments", {"delivery_id": did})
                videos += 1


def _crosscheck(perf: dict[str, Any] | None, pairs: Sequence[PairMetrics]) -> list[str]:
    """Problems where the ``query_performance`` tool and the engine disagree on a pair's metrics."""
    if not perf or not perf.get("ok"):
        return ["query_performance failed"]
    tool = {(p["scope_id"], p["ad_id"]): p["metrics"] for p in perf["data"]["pairs"]}
    problems: list[str] = []
    for p in pairs:
        m = tool.get((p.scope_id, p.ad_id))
        if m is None:
            problems.append(f"{p.ad_id}@{p.scope_id}: missing from tool result")
            continue
        got = (m["primary"]["value"], m["primary"]["status"], m["secondary"]["value"], m["secondary"]["status"], m["spend_usd"])
        want = (p.primary.value, p.primary.status, p.secondary.value, p.secondary.status, round(p.spend_usd + 0.0, 2))
        if got != want:
            problems.append(f"{p.ad_id}@{p.scope_id}: tool {got} != engine {want}")
    return problems


def finish_trace(tracer: Tracer, result: "PlanResult", contract_problems: Sequence[str] = (), *,
                 status: str = "ok", error: str | None = None) -> None:
    """Append ``validation: output_contract``, ``final_row`` and ``run_end`` and write the file."""
    if status == "ok":
        tracer.validation("output_contract", contract_problems)
        tracer.final_row(result.row)
    tracer.run_end(status, error)
    tracer.close()


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def llm_provider_configured() -> bool:
    """No LLM provider is wired yet (issue #3 deferred)."""
    return False


def run(
    requests_path: Path | str = DEFAULT_REQUESTS_PATH,
    out_path: Path | str = DEFAULT_OUTPUT_PATH,
    case_ids: Sequence[str] | None = None,
    use_llm: bool = False,
    hooks: PipelineHooks | None = None,
    *,
    strict_refs: bool = False,
    traces_dir: Path | str | None = None,
) -> RunSummary:
    """Plan every request (or just ``case_ids``), write ``out_path`` and validate it.

    The validator checks exactly the planned case ids (coverage is relaxed for a subset, never
    skipped).  Validation problems are returned on the summary (the CLI exits non-zero).

    ``traces_dir`` (default ``None`` = no traces; the CLI passes ``code/traces``) writes one
    ``<case_id>.jsonl`` agent trace per planned case (see :mod:`campaign_agent.agent.trace`).
    """
    t0 = time.perf_counter()
    requests_path, out_path = Path(requests_path), Path(out_path)
    if use_llm and not llm_provider_configured():
        _warn("no LLM provider is configured; continuing deterministically")
    requests = load_requests(requests_path)
    if case_ids is not None:
        wanted = list(dict.fromkeys(case_ids))
        known = {r.case_id for r in requests}
        missing = [c for c in wanted if c not in known]
        if missing:
            raise KeyError(f"unknown case id(s) in {requests_path.name}: {', '.join(missing)}")
        requests = [r for r in requests if r.case_id in set(wanted)]
    results: list[PlanResult] = []
    tracers: dict[str, Tracer] = {}
    mode = "llm" if use_llm and llm_provider_configured() else "deterministic"
    with DataStore() as store:
        hooks = hooks or default_hooks(store)
        for req in requests:
            tracer = Tracer(req.case_id, traces_dir) if traces_dir is not None else None
            if tracer is not None:
                tracers[req.case_id] = tracer
            try:
                results.append(build_plan(store, req, hooks, strict=strict_refs, tracer=tracer, trace_mode=mode))
            except BaseException as exc:
                if tracer is not None:
                    tracer.run_end("error", f"{type(exc).__name__}: {exc}")
                    tracer.close()
                raise
    write_output([r.row for r in results], out_path, requests_path)
    problems = validate_output(out_path, requests_path, case_ids=[r.case_id for r in results])
    for r in results:
        if r.case_id in tracers:
            finish_trace(tracers[r.case_id], r, [p for p in problems if r.case_id in p])
    return RunSummary(
        cases=len(results),
        allocated_usd=sum(r.plan.allocated_usd for r in results),
        unallocated_usd=sum(r.plan.unallocated_budget_usd for r in results),
        seconds=time.perf_counter() - t0,
        out_path=out_path,
        problems=problems,
        ref_problem_cases=[r.case_id for r in results if r.ref_problems],
        note_cases=sum(1 for r in results if r.notes),
        traces_dir=Path(traces_dir) if traces_dir is not None else None,
        traces_written=len(tracers),
    )
