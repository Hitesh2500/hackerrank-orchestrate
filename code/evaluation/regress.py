"""Sample regression harness (issue #12).

Runs the pipeline on the 37 sample requests and diffs every structured field against the worked
plans in ``dataset/sample_output.csv`` (the ground truth).  Prose (rationale, findings, creative
wording, decision rules) is never compared -- only structure and numbers:

* allocations (multiset of ``(ad, scope, usd)``) and ``unallocated_budget_usd``  -- *gating*
* decision metrics per ``(ad, scope)``: primary/secondary value, status, ``meets_limit``
  (and the metric names / operator / limit)                                      -- *gating*
* comparisons: analyzed comparison ids + arms / varied / held_fixed; proposed-test feasibility
  fields (``estimated_cost_usd`` / ``available_for_test_usd`` / ``fits_budget`` / ``fits_deadline``)
  when the sample has them; counts of creative recommendations and proposed comparisons
* evidence: ``source_id`` precision / recall per case and overall (details are prose)

Run ``cd code && uv run python -m evaluation.regress [--json] [--cases a,b] [-v]``.
Exit status 1 when allocations or decision metrics regress, else 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # allow ``python evaluation/regress.py``
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from campaign_agent.data import DataStore, load_requests  # noqa: E402
from campaign_agent.paths import DATASET_DIR, SAMPLE_REQUESTS_PATH  # noqa: E402
from campaign_agent.pipeline import PipelineHooks, PlanResult, build_plan  # noqa: E402

SAMPLE_OUTPUT_PATH = DATASET_DIR / "sample_output.csv"
TOL = 0.005 + 1e-9


# --------------------------------------------------------------------------
# result model
# --------------------------------------------------------------------------
@dataclass(slots=True)
class CaseReport:
    case_id: str
    alloc_ok: bool = True
    alloc_diff: list[str] = field(default_factory=list)
    metrics_total: int = 0
    metrics_ok: int = 0
    metrics_diff: list[str] = field(default_factory=list)
    comparison_diff: list[str] = field(default_factory=list)  # analyzed id/arms/varied/held_fixed
    feasibility_diff: list[str] = field(default_factory=list)  # proposed-test feasibility fields
    count_diff: list[str] = field(default_factory=list)  # creative / proposed counts
    evidence_expected: int = 0
    evidence_got: int = 0
    evidence_hit: int = 0
    evidence_missing: list[str] = field(default_factory=list)
    evidence_extra: list[str] = field(default_factory=list)
    ref_problems: list[str] = field(default_factory=list)

    @property
    def gating_ok(self) -> bool:
        return self.alloc_ok and self.metrics_ok == self.metrics_total

    @property
    def precision(self) -> float:
        return self.evidence_hit / self.evidence_got if self.evidence_got else 1.0

    @property
    def recall(self) -> float:
        return self.evidence_hit / self.evidence_expected if self.evidence_expected else 1.0


@dataclass(slots=True)
class RegressionReport:
    cases: list[CaseReport]

    @property
    def n(self) -> int:
        return len(self.cases)

    @property
    def alloc_ok(self) -> int:
        return sum(c.alloc_ok for c in self.cases)

    @property
    def metrics_total(self) -> int:
        return sum(c.metrics_total for c in self.cases)

    @property
    def metrics_ok(self) -> int:
        return sum(c.metrics_ok for c in self.cases)

    @property
    def evidence_recall(self) -> float:
        exp = sum(c.evidence_expected for c in self.cases)
        return sum(c.evidence_hit for c in self.cases) / exp if exp else 1.0

    @property
    def evidence_precision(self) -> float:
        got = sum(c.evidence_got for c in self.cases)
        return sum(c.evidence_hit for c in self.cases) / got if got else 1.0

    @property
    def gating_ok(self) -> bool:
        return all(c.gating_ok for c in self.cases)

    def summary(self) -> dict[str, Any]:
        cmp_bad = sum(1 for c in self.cases if c.comparison_diff)
        feas_bad = sum(1 for c in self.cases if c.feasibility_diff)
        cnt_bad = sum(1 for c in self.cases if c.count_diff)
        return {
            "cases": self.n,
            "allocations_ok": self.alloc_ok,
            "metrics_ok": self.metrics_ok,
            "metrics_total": self.metrics_total,
            "comparison_cases_with_diff": cmp_bad,
            "feasibility_cases_with_diff": feas_bad,
            "count_cases_with_diff": cnt_bad,
            "evidence_precision": round(self.evidence_precision, 4),
            "evidence_recall": round(self.evidence_recall, 4),
            "evidence_expected": sum(c.evidence_expected for c in self.cases),
            "evidence_got": sum(c.evidence_got for c in self.cases),
            "evidence_hit": sum(c.evidence_hit for c in self.cases),
            "ref_problem_cases": sum(1 for c in self.cases if c.ref_problems),
            "pass": self.gating_ok,
        }

    def to_json(self) -> dict[str, Any]:
        return {"summary": self.summary(), "cases": [asdict(c) | {
            "precision": round(c.precision, 4), "recall": round(c.recall, 4), "gating_ok": c.gating_ok}
            for c in self.cases]}


# --------------------------------------------------------------------------
# diffing
# --------------------------------------------------------------------------
def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL


def _alloc_triples(allocs: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)


def diff_allocations(exp_row: dict[str, str], got: PlanResult) -> list[str]:
    out: list[str] = []
    e = _alloc_triples(json.loads(exp_row["allocations_json"]))
    g = _alloc_triples(got.row.allocations)
    if e != g:
        out.append(f"allocations: expected {e} got {g}")
    eu, gu = float(exp_row["unallocated_budget_usd"]), float(got.row.unallocated_budget_usd)
    if abs(eu - gu) > 0.005:
        out.append(f"unallocated: expected {eu:g} got {gu:g}")
    return out


def _metric_diff(kind: str, e: dict[str, Any], g: dict[str, Any]) -> list[str]:
    out = []
    for k in ("name", "unit", "status"):
        if e.get(k) != g.get(k):
            out.append(f"{kind}.{k}: expected {e.get(k)!r} got {g.get(k)!r}")
    if not _close(e.get("value"), g.get("value")):
        out.append(f"{kind}.value: expected {e.get('value')} got {g.get('value')}")
    if kind == "secondary":
        for k in ("operator", "meets_limit"):
            if e.get(k) != g.get(k):
                out.append(f"secondary.{k}: expected {e.get(k)!r} got {g.get(k)!r}")
        if not _close(e.get("limit"), g.get("limit")):
            out.append(f"secondary.limit: expected {e.get('limit')} got {g.get('limit')}")
    return out


def diff_metrics(exp_row: dict[str, str], got: PlanResult) -> tuple[int, int, list[str]]:
    exp = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(exp_row["decision_metrics_json"])}
    have = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in got.row.decision_metrics}
    ok = 0
    diffs: list[str] = []
    for key, e in exp.items():
        g = have.get(key)
        if g is None:
            diffs.append(f"{key}: missing pair")
            continue
        d = _metric_diff("primary", e["primary"], g["primary"]) + _metric_diff("secondary", e["secondary"], g["secondary"])
        if d:
            diffs.append(f"{key}: " + "; ".join(d))
        else:
            ok += 1
    for key in have.keys() - exp.keys():
        diffs.append(f"{key}: extra pair not in the sample")
    return len(exp), ok, diffs


def diff_comparisons(exp_row: dict[str, str], got: PlanResult) -> tuple[list[str], list[str], list[str]]:
    """(analyzed id/arms/varied/held_fixed diffs, feasibility diffs, count diffs)."""
    exp = json.loads(exp_row["comparisons_json"])
    have = got.row.comparisons
    e_an = {c["comparison_id"]: c for c in exp if c.get("status") == "analyzed"}
    g_an = {c["comparison_id"]: c for c in have if c.get("status") == "analyzed"}
    cmp_diff: list[str] = []
    if set(e_an) != set(g_an):
        cmp_diff.append(f"analyzed ids: expected {sorted(e_an)} got {sorted(g_an)}")
    for cid in e_an.keys() & g_an.keys():
        for k in ("arms", "varied", "held_fixed"):
            if e_an[cid].get(k) != g_an[cid].get(k):
                cmp_diff.append(f"{cid}.{k}: expected {e_an[cid].get(k)} got {g_an[cid].get(k)}")

    e_pr = [c for c in exp if c.get("status") == "proposed"]
    g_pr = [c for c in have if c.get("status") == "proposed"]
    feas: list[str] = []
    fields = ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")
    for i, e in enumerate(e_pr):
        want = {k: e[k] for k in fields if k in e}
        if not want:
            continue
        g = g_pr[i] if i < len(g_pr) else {}
        for k, v in want.items():
            gv = g.get(k)
            same = (gv == v) if isinstance(v, bool) or gv is None or not isinstance(gv, (int, float)) else _close(v, gv)
            if not same:
                feas.append(f"proposed[{i}].{k}: expected {v} got {gv}")
    cnt: list[str] = []
    e_cr, g_cr = len(json.loads(exp_row["creative_recommendations_json"])), len(got.row.creative_recommendations)
    if (e_cr > 0) != (g_cr > 0):
        cnt.append(f"creative recommendations: expected {e_cr} got {g_cr}")
    if len(e_pr) != len(g_pr):
        cnt.append(f"proposed comparisons: expected {len(e_pr)} got {len(g_pr)}")
    return cmp_diff, feas, cnt


def diff_evidence(exp_row: dict[str, str], got: PlanResult, rep: CaseReport) -> None:
    e = [r["source_id"] for r in json.loads(exp_row["evidence_refs_json"])]
    g = [r["source_id"] for r in got.row.evidence_refs]
    es, gs = set(e), set(g)
    rep.evidence_expected, rep.evidence_got, rep.evidence_hit = len(es), len(gs), len(es & gs)
    rep.evidence_missing = sorted(es - gs)
    rep.evidence_extra = sorted(gs - es)


def compare_case(exp_row: dict[str, str], got: PlanResult) -> CaseReport:
    rep = CaseReport(got.case_id)
    rep.alloc_diff = diff_allocations(exp_row, got)
    rep.alloc_ok = not rep.alloc_diff
    rep.metrics_total, rep.metrics_ok, rep.metrics_diff = diff_metrics(exp_row, got)
    rep.comparison_diff, rep.feasibility_diff, rep.count_diff = diff_comparisons(exp_row, got)
    diff_evidence(exp_row, got, rep)
    rep.ref_problems = list(got.ref_problems)
    return rep


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def load_sample_rows(path: Path = SAMPLE_OUTPUT_PATH) -> dict[str, dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def run_regression(
    case_ids: list[str] | None = None,
    hooks: PipelineHooks | None = None,
    store: DataStore | None = None,
) -> RegressionReport:
    rows = load_sample_rows()
    requests = [r for r in load_requests(SAMPLE_REQUESTS_PATH) if case_ids is None or r.case_id in case_ids]
    own = store is None
    store = store or DataStore()
    try:
        reports = [compare_case(rows[r.case_id], build_plan(store, r, hooks)) for r in requests]
    finally:
        if own:
            store.close()
    return RegressionReport(reports)


def render(report: RegressionReport, verbose: bool = False) -> str:
    lines: list[str] = []
    for c in report.cases:
        status = "PASS" if c.gating_ok else "FAIL"
        cmp = "cmp=ok" if not c.comparison_diff else f"cmp=DIFF({len(c.comparison_diff)})"
        feas = "" if not c.feasibility_diff else f" feas=DIFF({len(c.feasibility_diff)})"
        cnt = "" if not c.count_diff else f" counts=DIFF({len(c.count_diff)})"
        lines.append(
            f"{status} {c.case_id:<9} alloc={'ok' if c.alloc_ok else 'DIFF'} metrics={c.metrics_ok}/{c.metrics_total} "
            f"{cmp}{feas}{cnt} evidence P={c.precision:.2f} R={c.recall:.2f} ({c.evidence_hit}/{c.evidence_expected})"
        )
        if verbose or not c.gating_ok:
            for d in (*c.alloc_diff, *c.metrics_diff):
                lines.append(f"    - {d}")
        if verbose:
            for d in (*c.comparison_diff, *c.feasibility_diff, *c.count_diff):
                lines.append(f"    ~ {d}")
            if c.evidence_missing:
                lines.append(f"    ~ evidence missing: {', '.join(c.evidence_missing)}")
            if c.evidence_extra:
                lines.append(f"    ~ evidence extra: {', '.join(c.evidence_extra)}")
    s = report.summary()
    lines += [
        "",
        f"allocations + unallocated: {s['allocations_ok']}/{s['cases']}",
        f"decision metrics:          {s['metrics_ok']}/{s['metrics_total']}",
        f"comparison diffs:          {s['comparison_cases_with_diff']} case(s); feasibility diffs: "
        f"{s['feasibility_cases_with_diff']}; creative/proposed count diffs: {s['count_cases_with_diff']}",
        f"evidence source_ids:       precision {s['evidence_precision']:.3f} "
        f"recall {s['evidence_recall']:.3f} ({s['evidence_hit']}/{s['evidence_expected']} expected, {s['evidence_got']} cited)",
        f"evidence validation:       {s['ref_problem_cases']} case(s) with validate_refs problems",
        "RESULT: " + ("PASS" if s["pass"] else "FAIL (allocations or decision metrics regressed)"),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evaluation.regress", description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", action="store_true", help="emit machine-readable results")
    ap.add_argument("--cases", type=lambda s: [c.strip() for c in s.split(",") if c.strip()], default=None)
    ap.add_argument("-v", "--verbose", action="store_true", help="list every non-gating difference")
    args = ap.parse_args(argv)
    report = run_regression(args.cases)
    if args.json:
        print(json.dumps(report.to_json(), indent=2, ensure_ascii=False))
    else:
        print(render(report, args.verbose))
    return 0 if report.gating_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
