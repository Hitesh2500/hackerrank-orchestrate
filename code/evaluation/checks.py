"""Deterministic per-case checks (issue #30).

Each check provider takes a :class:`CaseContext` and returns :class:`CheckResult`
records in one of four categories: ``contract``, ``evidence``, ``reasoning``,
``decision``.  Facts are re-derived from raw data by :mod:`evaluation.facts`
(never from the allocator / pipeline), so the checks can catch an agent bug.

Extension points
----------------
* ``register_provider(fn)`` / ``extra_providers=`` of :func:`evaluate_case`: any
  callable ``CaseContext -> Iterable[CheckResult]`` (e.g. the LLM judge, #32).
* ``CaseContext.trace``: the parsed agent trace (see :mod:`evaluation.traces`, #27).
"""

from __future__ import annotations

import csv
import re
import tempfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable

from campaign_agent.data import DataStore, Request
from campaign_agent.data.models import AdLimit, Delivery, OutcomeReport, SecondaryReport, VideoSegment
from campaign_agent.engine.evidence import validate_refs
from campaign_agent.engine.limits import parse_limit_row
from campaign_agent.io.output import HEADER, validate_output

from .facts import CONFIRMED, PairFact, CaseFacts, arm_facts
from .rows import OutputRow, is_num
from .traces import Trace

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
CATEGORIES = ("contract", "evidence", "reasoning", "decision")
TOL = 0.011  # 2-dp rounding tolerance for reported values
CENTS = 0.01
ID_RE = re.compile(
    r"\b(?:case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test|video-segment)_\d+\b"
)
PLACEHOLDER_RE = re.compile(r"\bTODO\b|\bTBD\b|\bFIXME\b|lorem ipsum|<[A-Za-z_][^<>\n]{0,60}>|\bplaceholder\b|\bXXX+\b", re.I)
# Checks whose failure means the plan used information that did not exist at the cutoff.
POST_CUTOFF_CHECKS = frozenset({"citations_before_cutoff", "free_text_before_cutoff"})


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    category: str
    status: str
    detail: str = ""
    source_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "category": self.category, "status": self.status,
                "detail": self.detail, "source_ids": list(self.source_ids)}


def _res(name: str, category: str, problems: list[str], ok_detail: str, ids: Iterable[str] = (),
         bad_status: str = FAIL) -> CheckResult:
    """pass with ``ok_detail`` when there are no problems, else ``bad_status`` listing them."""
    ids = tuple(dict.fromkeys(ids))
    if not problems:
        return CheckResult(name, category, PASS, ok_detail)
    shown = "; ".join(problems[:4]) + (f"; +{len(problems) - 4} more" if len(problems) > 4 else "")
    return CheckResult(name, category, bad_status, shown, ids)


# ------------------------------------------------------------------ context
@dataclass
class CaseContext:
    request: Request
    row: OutputRow | None
    store: DataStore
    trace: Trace | None = None
    trace_dir_given: bool = False
    duplicate_rows: int = 0
    extras: dict[str, Any] = field(default_factory=dict)  # scratch space for extra providers

    @cached_property
    def facts(self) -> CaseFacts:
        return CaseFacts(self.store, self.request)

    @property
    def constraints(self):
        return self.facts.constraints


CheckProvider = Callable[[CaseContext], Iterable[CheckResult]]


# ---------------------------------------------------------------- contract
def row_contract_problems(request: Request, row: OutputRow) -> list[str]:
    """Run ``io.output.validate_output`` (strict) on this single row."""
    with tempfile.TemporaryDirectory() as td:
        out, req = Path(td, "o.csv"), Path(td, "r.csv")
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(HEADER)
            w.writerow([row.raw.get(h, "") for h in HEADER])
        with req.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["case_id", "budget_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct"])
            w.writerow([request.case_id, request.budget_usd, request.secondary_metric,
                        request.secondary_operator, request.secondary_limit_pct])
        return validate_output(out, req, strict=True)


def contract_checks(ctx: CaseContext) -> list[CheckResult]:
    if ctx.row is None:
        return [CheckResult("row_present", "contract", FAIL, "no output row for this case_id")]
    out = [CheckResult("row_present", "contract", PASS, "one output row")]
    if ctx.duplicate_rows:
        out.append(CheckResult("row_unique", "contract", FAIL, f"{ctx.duplicate_rows + 1} rows for this case_id"))
    problems = row_contract_problems(ctx.request, ctx.row)
    out.append(_res("contract_row", "contract", problems, "row satisfies the output contract"))
    return out


# ---------------------------------------------------------------- evidence
def _dated(rec: Any) -> tuple[str, str] | None:
    """(field, date) of the cutoff-relevant date of a record, else None."""
    if isinstance(rec, (OutcomeReport, SecondaryReport, VideoSegment, AdLimit)):
        return "reported_on", rec.reported_on
    if isinstance(rec, Delivery):
        return "delivery_date", rec.delivery_date
    if isinstance(rec, list) and rec and hasattr(rec[0], "reported_on"):
        return "reported_on", max(r.reported_on for r in rec)
    return None


def late_ids(store: DataStore, ids: Iterable[str], as_of: str) -> list[str]:
    out = []
    for sid in dict.fromkeys(ids):
        d = _dated(store.get_record(sid))
        if d and d[1] > as_of:
            out.append(f"{sid} ({d[0]} {d[1]} > as_of {as_of})")
    return out


def _refs_problems(ctx: CaseContext) -> tuple[list[str], list[str], list[str]]:
    """(structural problems, duplicate warnings, ids examined) from ``validate_refs`` on the evidence column."""
    r = ctx.request
    refs = ctx.row.dicts("evidence_refs_json")
    other = [x for x in refs if x.get("source_id") != r.campaign_id]
    problems = validate_refs(other, ctx.store, r)
    for x in refs:
        sid = x.get("source_id")
        if isinstance(sid, str) and sid.startswith("campaign_") and sid != r.campaign_id:
            problems.append(f"{sid}: campaign is not {r.campaign_id}")
    structural, dups = [], []
    for p in problems:
        if "after as_of" in p:
            continue
        (dups if "duplicate source_id" in p else structural).append(p)
    return structural, dups, [x["source_id"] for x in refs if isinstance(x.get("source_id"), str)]


def _sid(problem: str) -> str:
    return problem.split(":", 1)[0].strip()


def evidence_checks(ctx: CaseContext) -> list[CheckResult]:
    row, r = ctx.row, ctx.request
    if row is None or row.broken:
        return []
    f = ctx.facts
    out: list[CheckResult] = []
    structural, dups, ids = _refs_problems(ctx)
    out.append(_res("evidence_refs_valid", "evidence", structural, f"{len(ids)} cited sources exist and belong to the case",
                    [_sid(p) for p in structural]))
    if dups:
        out.append(_res("evidence_refs_unique", "evidence", dups, "", [_sid(p) for p in dups], WARN))
    cited = set(ids)

    # explicit citations (evidence refs + analysed comparison ids) must predate the cutoff
    explicit = list(ids) + [c["comparison_id"] for c in row.dicts("comparisons_json")
                            if isinstance(c.get("comparison_id"), str)]
    late = late_ids(ctx.store, explicit, r.as_of)
    out.append(_res("citations_before_cutoff", "evidence", late, f"all citations reported on or before {r.as_of}",
                    [x.split(" ")[0] for x in late]))

    # free-text ids (rationale, findings, details, ...) must also be visible and in the case
    text_ids = [m for s in row.strings() for m in ID_RE.findall(s)]
    late_t = late_ids(ctx.store, text_ids, r.as_of)
    out.append(_res("free_text_before_cutoff", "evidence", late_t, "no post-cutoff record named in the text",
                    [x.split(" ")[0] for x in late_t]))
    stray = [i for i in dict.fromkeys(text_ids) if i not in cited and not i.startswith("ad_")]
    foreign = []
    if stray:
        foreign = [p for p in validate_refs([{"source_id": i, "detail": "text"} for i in stray], ctx.store, r)
                   if "after as_of" not in p and "duplicate" not in p]
    if foreign:
        out.append(_res("free_text_ids_in_case", "evidence", foreign, "", [_sid(p) for p in foreign], WARN))

    out.append(CheckResult("request_cited", "evidence", PASS if r.case_id in cited else FAIL,
                           "request id cited" if r.case_id in cited else f"{r.case_id} is not cited in evidence_refs_json",
                           () if r.case_id in cited else (r.case_id,)))

    funded = _funded_pairs(row, f)
    miss = []
    for p in funded:
        need = [x for x in p.report_ids if x not in cited]
        if need:
            miss.append(f"{p.ad_id}@{p.scope_id} missing {', '.join(need)}")
    out.append(_res("funded_reports_cited", "evidence", miss,
                    f"outcome + secondary reports cited for all {len(funded)} funded placements" if funded
                    else "no funded placements",
                    [x for p in funded for x in p.report_ids if x not in cited]))

    missing_m, ids_m = [], []
    funded_keys = {p.key for p in funded}
    for e in row.dicts("decision_metrics_json"):
        key = _entry_key(e)
        p = f.pairs.get(key) if key else None
        if p is None:
            continue
        need = [x for x in p.report_ids if x not in cited]
        # funded pairs must cite every report; other entries at least one of theirs
        if need and (key in funded_keys or len(need) == len(p.report_ids)):
            missing_m.append(f"{p.ad_id}@{p.scope_id} missing {', '.join(need)}")
            ids_m += need
    out.append(_res("metric_reports_cited", "evidence", missing_m, "every decision_metrics entry cites its reports",
                    ids_m, WARN))
    out.extend(_trace_checks(ctx))
    return out


def _trace_checks(ctx: CaseContext) -> list[CheckResult]:
    t, r = ctx.trace, ctx.request
    if t is None:
        why = "no trace for this case" if ctx.trace_dir_given else "no --traces directory given"
        return [CheckResult("trace_retrieval", "evidence", SKIP, why)]
    names = t.tool_names()
    scope_ids = [s.scope_id for s in ctx.facts.bundle.scopes]
    got = {
        "brief": any("brief" in n for n in names) or t.mentions("campaign_briefs") or t.mentions("brief"),
        "request": any(k in n for n in names for k in ("request", "case")) or t.mentions(r.case_id),
        "scopes": any("scope" in n for n in names) or any(t.mentions(s) for s in scope_ids),
    }
    missing = [k for k, ok in got.items() if not ok]
    return [_res("trace_retrieval", "evidence", [f"trace shows no {k} retrieval" for k in missing],
                 "trace retrieved the brief, request and scopes")]


# --------------------------------------------------------------- reasoning
def _entry_key(e: dict) -> tuple[str, str] | None:
    sc = e.get("scope")
    sid = sc.get("scope_id") if isinstance(sc, dict) else None
    ad = e.get("ad_variant_id")
    return (sid, ad) if isinstance(sid, str) and isinstance(ad, str) else None


def _funded_pairs(row: OutputRow, f: CaseFacts) -> list[PairFact]:
    out, seen = [], set()
    for a in row.allocations:
        k = (a.scope_id, a.ad_id)
        if a.amount > 0 and k in f.pairs and k not in seen:
            seen.add(k)
            out.append(f.pairs[k])
    return out


def _num_eq(a: Any, b: Any, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return is_num(a) and is_num(b) and abs(float(a) - float(b)) <= tol


def metric_mismatches(ctx: CaseContext) -> dict[str, list[str]]:
    """Compare every decision_metrics entry with the independently recomputed pair metrics."""
    f, r, row = ctx.facts, ctx.request, ctx.row
    bad: dict[str, list[str]] = {"values": [], "status": [], "limit": [], "unknown": []}
    for e in row.dicts("decision_metrics_json"):
        key = _entry_key(e)
        if key is None:
            continue
        p = f.pairs.get(key)
        tag = f"{key[1]}@{key[0]}"
        if p is None:
            bad["unknown"].append(f"{tag} has no delivery history at the cutoff")
            continue
        pri, sec = e.get("primary"), e.get("secondary")
        pri, sec = (pri if isinstance(pri, dict) else {}), (sec if isinstance(sec, dict) else {})
        if "projected" in (pri.get("status"), sec.get("status")):
            continue  # forecasts cannot be recomputed from history
        if pri.get("name") != r.objective:
            bad["values"].append(f"{tag} primary name {pri.get('name')!r} != objective {r.objective!r}")
        if not p.unit_value_known:
            pass  # net value basis unknown: the value cannot be recomputed
        elif not _num_eq(pri.get("value"), p.primary_value):
            bad["values"].append(f"{tag} primary {pri.get('value')} != recomputed {p.primary_value}")
        if not _num_eq(sec.get("value"), p.rate):
            bad["values"].append(f"{tag} secondary {sec.get('value')} != recomputed {p.rate}")
        if "spend_usd" in e and not _num_eq(e["spend_usd"], float(p.spend)):
            bad["values"].append(f"{tag} spend_usd {e['spend_usd']} != {float(p.spend):.2f}")
        if "qualifying_outcomes" in e and not (e["qualifying_outcomes"] == p.outcomes):
            bad["values"].append(f"{tag} qualifying_outcomes {e['qualifying_outcomes']} != {p.outcomes}")
        if pri.get("status") != p.primary_status:
            bad["status"].append(f"{tag} primary status {pri.get('status')} != {p.primary_status}")
        if sec.get("status") != p.secondary_status:
            bad["status"].append(f"{tag} secondary status {sec.get('status')} != {p.secondary_status}")
        if sec.get("meets_limit") is not p.meets:
            bad["limit"].append(f"{tag} meets_limit {sec.get('meets_limit')} != recomputed {p.meets}")
        if sec.get("operator") != r.secondary_operator or not _num_eq(sec.get("limit"), r.secondary_limit_pct, 1e-9):
            bad["limit"].append(f"{tag} limit {sec.get('operator')} {sec.get('limit')} != request "
                                f"{r.secondary_operator} {r.secondary_limit_pct:g}")
    return bad


def _numbers(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")]


def _appears(value: float, text: str) -> bool:
    for t in _numbers(text):
        if abs(t - value) <= TOL or (float(t).is_integer() and abs(t - value) < 0.5):
            return True
    return False


def _comparison_checks(ctx: CaseContext) -> list[CheckResult]:
    f, r, store = ctx.facts, ctx.request, ctx.store
    case_dels = {d.delivery_id for d in f.bundle.deliveries}
    peer_dels = {d.delivery_id for d in store.peer_deliveries(r.campaign_id)}
    hard: list[str] = []
    soft: list[str] = []
    ids: list[str] = []
    n = 0
    for c in ctx.row.dicts("comparisons_json"):
        if c.get("status") != "analyzed":
            continue
        n += 1
        cid = c.get("comparison_id")
        rows = store.ab_test(cid) if isinstance(cid, str) else []
        if not rows:
            hard.append(f"comparison {cid!r} does not exist")
            continue
        ids.append(cid)
        if any(x.reported_on > r.as_of for x in rows):
            hard.append(f"{cid} reported after as_of {r.as_of}")
        if not all(x.delivery_id in case_dels or x.delivery_id in peer_dels for x in rows):
            hard.append(f"{cid} uses deliveries outside {r.case_id}")
        arms_data = {x.arm_id for x in rows}
        arms_out = {a for a in c.get("arms", []) if isinstance(a, str)}
        if arms_out != arms_data:
            hard.append(f"{cid} arms {sorted(arms_out)} != recorded {sorted(arms_data)}")
        finding = c.get("finding") if isinstance(c.get("finding"), str) else ""
        for arm in arm_facts(f, rows).values():
            if arm.primary_value is not None and not _appears(arm.primary_value, finding):
                soft.append(f"{cid} {arm.arm_id}: recomputed primary {arm.primary_value:g} not found in finding")
    if not n:
        return []
    return [_res("comparison_records", "reasoning", hard, f"{n} analyzed comparison(s) match recorded ids, arms, cutoff", ids),
            _res("comparison_finding_numbers", "reasoning", soft, "findings state the recomputed arm primaries", ids, WARN)]


def _quoted_test_costs(f: CaseFacts) -> set[float]:
    """Possible total test costs implied by effective signed test-slot quotes (media x arms + setup, or option totals)."""
    out: set[float] = set()
    for row in f.effective_limits.values():
        p = parse_limit_row(row)
        if "media_per_arm_usd" in p:
            out.add(round(2 * p["media_per_arm_usd"] + p.get("setup_fee_usd", 0.0), 2))
        for o in (p.get("options") or {}).values():
            if "total_usd" in o:
                out.add(round(o["total_usd"], 2))
    return out


def _test_feasibility_checks(ctx: CaseContext) -> list[CheckResult]:
    f, c, row = ctx.facts, ctx.constraints, ctx.row
    props = [x for x in row.dicts("comparisons_json") if x.get("status") == "proposed"]
    expected: set[float] = set()
    if c.per_arm_media_usd is not None:
        expected.add(round((c.test_arms or 2) * c.per_arm_media_usd + (c.setup_fee_usd or 0.0), 2))
    quoted = _quoted_test_costs(f)
    priced = bool(expected or quoted)
    expected |= quoted
    fields = ("estimated_cost_usd", "available_for_test_usd", "fits_budget")
    unalloc = row.unallocated
    hard, soft = [], []
    with_fields = [p for p in props if any(k in p for k in fields)]
    if priced and c.asks_for_test and not with_fields:
        hard.append("the request gives test prices but no proposed comparison carries cost/feasibility fields")
    for p in with_fields:
        tag = f"proposed test {'/'.join(p.get('arms', []))[:40]!r}"
        miss = [k for k in fields if k not in p]
        if miss:
            hard.append(f"{tag} missing {', '.join(miss)}")
            continue
        est, avail, fits = p["estimated_cost_usd"], p["available_for_test_usd"], p["fits_budget"]
        if is_num(est) and is_num(avail) and isinstance(fits, bool):
            if fits != (est <= avail + 1e-9):
                hard.append(f"{tag} fits_budget={fits} but estimated {est} vs available {avail}")
        if is_num(avail) and unalloc is not None and abs(avail - unalloc) > CENTS:
            hard.append(f"{tag} available_for_test_usd {avail} != unallocated {unalloc:g}")
        if expected and is_num(est) and not any(abs(est - x) <= CENTS for x in expected):
            soft.append(f"{tag} estimated {est} not in priced options {sorted(expected)}")
        if c.result_deadline and "fits_deadline" not in p:
            hard.append(f"{tag} omits fits_deadline although a result date ({c.result_deadline}) is given")
        if "fits_deadline" in p and not c.result_deadline:
            soft.append(f"{tag} has fits_deadline but the request gives no result date")
    if not with_fields and not hard:
        return []
    out = [_res("test_feasibility", "reasoning", hard, "cost/fit arithmetic is consistent")]
    if soft:
        out.append(_res("test_feasibility_inputs", "reasoning", soft, "", (), WARN))
    return out


MONEY_WORDS = re.compile(r"budget|limit|cap\b|caps\b|capped|unallocated|leave|left|remain|reserve|hold|unspent|"
                         r"rate|pending|\$\d|%|room|stock|ceiling", re.I)


def reasoning_checks(ctx: CaseContext) -> list[CheckResult]:
    row, r = ctx.row, ctx.request
    if row is None or row.broken:
        return []
    f = ctx.facts
    out: list[CheckResult] = []
    bad = metric_mismatches(ctx)
    out.append(_res("metric_values", "reasoning", bad["values"], "primary/secondary values, spend and counts recomputed OK"))
    out.append(_res("metric_status", "reasoning", bad["status"], "statuses match the reports visible at the cutoff"))
    out.append(_res("metric_limit_check", "reasoning", bad["limit"], "meets_limit / operator / limit match the request"))
    if bad["unknown"]:
        out.append(_res("metric_pairs_known", "reasoning", bad["unknown"], "", (), WARN))

    entries = {k for k in (_entry_key(e) for e in row.dicts("decision_metrics_json")) if k}
    funded = {(a.scope_id, a.ad_id) for a in row.allocations if a.amount > 0}
    elig = {k for k, p in f.pairs.items() if p.scope_eligible}
    missing = sorted(elig - entries)
    miss_funded = [f"{a}@{s}" for s, a in missing if (s, a) in funded]
    if miss_funded:
        out.append(_res("metric_coverage", "reasoning", [f"funded placement(s) without metrics: {', '.join(miss_funded)}"], ""))
    else:
        out.append(_res("metric_coverage", "reasoning",
                        [f"{len(missing)} eligible pair(s) with deliveries have no metrics entry: "
                         + ", ".join(f"{a}@{s}" for s, a in missing[:6])] if missing else [],
                        f"metrics cover all {len(elig)} eligible pairs", (), WARN))

    out.extend(_comparison_checks(ctx))
    out.extend(_test_feasibility_checks(ctx))

    probs = []
    if not row.rationale.strip():
        probs.append("rationale is empty")
    for s in row.strings():
        m = PLACEHOLDER_RE.search(s)
        if m:
            probs.append(f"placeholder text {m.group(0)!r}")
            break
    out.append(_res("no_placeholder_text", "reasoning", probs, "rationale non-empty, no placeholder text"))
    unalloc = row.unallocated
    if unalloc is not None and unalloc > CENTS:
        out.append(CheckResult("rationale_explains_unallocated", "reasoning",
                               PASS if MONEY_WORDS.search(row.rationale) else WARN,
                               "rationale refers to the budget / limit / leftover" if MONEY_WORDS.search(row.rationale)
                               else f"${unalloc:g} unallocated but the rationale never mentions budget, cap or limit"))
    return out


# ---------------------------------------------------------------- decision
def decision_checks(ctx: CaseContext) -> list[CheckResult]:
    row, r = ctx.row, ctx.request
    if row is None or row.broken:
        return []
    f = ctx.facts
    allocs = row.allocations
    total = sum(a.amount for a in allocs)
    out: list[CheckResult] = []

    bad_scope = []
    for a in allocs:
        s = f.scopes.get(a.scope_id)
        if s is None:
            bad_scope.append(f"{a.scope_id} is not a scope of {r.case_id}")
        elif s.eligible is not True:
            bad_scope.append(f"{a.scope_id} is not eligible (eligible={s.eligible})")
    out.append(_res("allocation_eligible_scope", "decision", bad_scope, f"{len(allocs)} allocation(s) in eligible scopes of the case",
                    [a.scope_id for a in allocs if f.scopes.get(a.scope_id) is None or f.scopes[a.scope_id].eligible is not True]))

    bad_ad = []
    for a in allocs:
        if a.ad_id not in f.campaign_ads:
            ad = ctx.store.ad(a.ad_id)
            kind = "a peer ad" if ad and ad.ad_source == "peer" else (
                f"an ad of {ad.campaign_id}" if ad else "unknown")
            bad_ad.append(f"{a.ad_id} is {kind}, not an ad of {r.campaign_id}")
    out.append(_res("allocation_campaign_ad", "decision", bad_ad, "all funded ads belong to the case's campaign",
                    [a.ad_id for a in allocs if a.ad_id not in f.campaign_ads]))

    cap = f.fresh_capacity()
    over, over_ids = [], []
    for a in allocs:
        av = cap.available(a.scope_id, a.ad_id)
        if av is not None and a.amount > av + 1e-6:
            srcs = cap.binding_sources(a.scope_id, a.ad_id)
            over.append(f"{a.ad_id}@{a.scope_id} ${a.amount:g} exceeds remaining room ${av:g} "
                        f"({', '.join(f'{s.kind}:{s.source_id}' for s in srcs)})")
            over_ids += [s.source_id for s in srcs]
        else:
            cap.consume(a.scope_id, a.ad_id, a.amount)
    out.append(_res("allocation_within_caps", "decision", over,
                    "placement, scope and stated shared caps respected (replayed)", over_ids))

    out.append(_res("budget_not_exceeded", "decision",
                    [f"allocations ${total:g} exceed budget ${r.budget_usd:g}"] if total > r.budget_usd + CENTS / 2 else [],
                    f"allocations ${total:g} within budget ${r.budget_usd:g}"))
    u = row.unallocated
    rec = []
    if u is None:
        rec.append("unallocated_budget_usd is not a number")
    else:
        if u < -CENTS / 2:
            rec.append(f"unallocated {u:g} is negative")
        if abs(total + u - r.budget_usd) > CENTS:
            rec.append(f"allocations {total:g} + unallocated {u:g} != budget {r.budget_usd:g}")
    out.append(_res("unallocated_reconciles", "decision", rec, "allocations + unallocated == budget"))
    if r.budget_usd == 0:
        out.append(_res("zero_budget_no_allocations", "decision", [f"{len(allocs)} allocation(s) on a zero budget"] if allocs else [],
                        "zero budget, nothing allocated"))

    funded = [(a, f.pairs.get((a.scope_id, a.ad_id))) for a in allocs if a.amount > 0]
    nohist = [f"{a.ad_id}@{a.scope_id} has no deliveries visible at the cutoff" for a, p in funded if p is None]
    sec_bad, sec_ids, pri_bad, pri_ids, min_bad = [], [], [], [], []
    seen = set()
    for a, p in funded:
        if p is None or p.key in seen:
            continue
        seen.add(p.key)
        tag = f"{p.ad_id}@{p.scope_id}"
        if p.secondary_status != CONFIRMED:
            sec_bad.append(f"{tag} secondary is {p.secondary_status}")
        elif p.meets is not True:
            sec_bad.append(f"{tag} secondary {p.rate}% fails {r.secondary_operator} {r.secondary_limit_pct:g}")
        if p.secondary_status != CONFIRMED or p.meets is not True:
            sec_ids += p.secondary_report_ids
        if not p.primary_settled:
            pri_bad.append(f"{tag} primary is {p.primary_status}" + (" with zero outcomes" if p.primary_status == CONFIRMED or p.outcomes == 0 else ""))
            pri_ids += p.outcome_report_ids
        n = f.constraints.min_confirmed_outcomes
        if n is not None and (p.outcomes or 0) < n:
            min_bad.append(f"{tag} has {p.outcomes or 0} confirmed outcomes < {n}")
            pri_ids += p.outcome_report_ids
    out.append(_res("funded_secondary_limit", "decision", sec_bad,
                    "every funded placement has a settled secondary within the limit", sec_ids))
    out.append(_res("funded_primary_settled", "decision", pri_bad + nohist,
                    "every funded placement has a settled, non-zero primary", pri_ids))
    if f.constraints.min_confirmed_outcomes is not None:
        out.append(_res("min_confirmed_outcomes", "decision", min_bad,
                        f"funded placements have >= {f.constraints.min_confirmed_outcomes} confirmed outcomes", pri_ids))
    out.append(_ranking_check(ctx, allocs, total))
    return out


def _ranking_check(ctx: CaseContext, allocs, total: float) -> CheckResult:
    """Replay the budget over the passing candidates in objective order and flag better-ranked
    candidates that got less than their room while worse ones (or nobody) took the money."""
    f, r, row = ctx.facts, ctx.request, ctx.row
    cons = f.constraints
    if cons.blocks_indivisible or cons.block_options:
        return CheckResult("objective_ranking", "decision", SKIP, "indivisible blocks / option menus: ranking not applicable")
    cands = sorted((p for p in f.pairs.values() if f.passes(p)), key=lambda p: (f.rank_key(p), p.key))
    funded_amt: dict[tuple[str, str], float] = {}
    for a in allocs:
        funded_amt[(a.scope_id, a.ad_id)] = funded_amt.get((a.scope_id, a.ad_id), 0.0) + a.amount
    cap = f.fresh_capacity()
    left = float(r.budget_usd)
    problems, ids = [], []
    keys = [f.rank_key(p) for p in cands]
    for i, p in enumerate(cands):
        av = cap.available(p.scope_id, p.ad_id)
        room = left if av is None else min(left, av)
        got = funded_amt.get(p.key, 0.0)
        worse_funded = [q for j, q in enumerate(cands) if keys[j] > keys[i] and funded_amt.get(q.key, 0.0) > 0]
        if room - got >= 1 - 1e-9:
            tag = f"{p.ad_id}@{p.scope_id}"
            if worse_funded:
                w = worse_funded[0]
                problems.append(f"{tag} ranks better than funded {w.ad_id}@{w.scope_id} and had ${room - got:g} more room")
                ids += [p.scope_id, *p.report_ids]
            elif (row.unallocated or 0) >= 1 - 1e-9:
                problems.append(f"{tag} passes with ${room - got:g} more room but budget was left unallocated")
                ids += [p.scope_id, *p.report_ids]
        take = min(got, room)
        if take > 0 and av is not None:
            cap.consume(p.scope_id, p.ad_id, take)
        left -= take
    return _res("objective_ranking", "decision", problems,
                f"funding follows the {r.objective} ranking of {len(cands)} passing candidate(s)", ids, WARN)


# ------------------------------------------------------------- registry
DEFAULT_PROVIDERS: tuple[CheckProvider, ...] = (contract_checks, evidence_checks, reasoning_checks, decision_checks)
_EXTRA_PROVIDERS: list[CheckProvider] = []


def register_provider(fn: CheckProvider) -> CheckProvider:
    """Register an extra check provider (decorator); used by e.g. the LLM judge (#32)."""
    _EXTRA_PROVIDERS.append(fn)
    return fn


@dataclass(slots=True)
class CaseVerdict:
    case_id: str
    verdict: str  # pass | partial | fail
    reason: str
    results: list[CheckResult]

    def to_dict(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "verdict": self.verdict, "reason": self.reason,
                "results": [r.to_dict() for r in self.results]}


def verdict_for(results: list[CheckResult]) -> tuple[str, str]:
    """Verdict rule.  ``fail``: a decision/contract check failed, or a post-cutoff record was cited.
    ``partial``: any other fail or any warn.  ``pass``: otherwise (skips and passes are neutral)."""
    fatal = [x for x in results if x.status == FAIL and (x.category in ("decision", "contract") or x.name in POST_CUTOFF_CHECKS)]
    if fatal:
        return "fail", f"{fatal[0].name}: {fatal[0].detail}"[:240]
    soft = [x for x in results if x.status in (FAIL, WARN)]
    if soft:
        return "partial", f"{soft[0].name}: {soft[0].detail}"[:240]
    return "pass", "all deterministic checks passed"


def evaluate_case(ctx: CaseContext, providers: Iterable[CheckProvider] | None = None,
                  extra_providers: Iterable[CheckProvider] = ()) -> CaseVerdict:
    results: list[CheckResult] = []
    for prov in [*(providers if providers is not None else DEFAULT_PROVIDERS), *_EXTRA_PROVIDERS, *extra_providers]:
        try:
            results.extend(prov(ctx))
        except Exception as e:  # a checker bug must not hide the case; it fails closed
            results.append(CheckResult(f"{getattr(prov, '__name__', 'provider')}_error", "contract", FAIL,
                                       f"check crashed: {type(e).__name__}: {e}"))
    v, why = verdict_for(results)
    return CaseVerdict(ctx.request.case_id, v, why, results)
