"""Turn the model's final JSON into one output row. Numbers are recomputed by the engine."""
from __future__ import annotations

import json
import re

from . import data, rules
from .tools import plan_params_schema

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

PARAM_KEYS = set(plan_params_schema()["properties"])
TEST_FIELDS = ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline", "shortfall_usd",
               "headroom_usd", "affordable_per_arm_usd", "per_arm_media_usd", "one_time_fee_usd",
               "required_per_arm", "available_per_arm", "sample_feasible", "delivery_days", "review_days",
               "start_date", "result_date", "result_deadline")


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def clean_params(p: dict | None) -> tuple[dict, list[str]]:
    p = dict(p or {})
    dropped = sorted(set(p) - PARAM_KEYS)
    return {k: v for k, v in p.items() if k in PARAM_KEYS and v not in (None, [], {})}, dropped


def _one_line(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _visible_ref(source_id: str, case_id: str, as_of: str) -> bool:
    hit = data.record_lookup(source_id)
    if not hit:
        return False
    kind, row = hit
    if kind == "case":
        return source_id == case_id
    rep = row.get("reported_on")
    return rep is None or rep <= as_of


def _region(scope_id):
    s = data.scope(scope_id) or {}
    return s.get("region") or s.get("country") or scope_id


def auto_refs(case_id: str, req: dict, plan: dict) -> list[dict]:
    """Deterministic citations for every record the numbers rest on."""
    refs = [{"source_id": case_id, "detail": f"Budget ${rules._num(float(req['budget_usd']))}, objective "
             f"{req['objective']}, secondary {req['secondary_metric']} {req['secondary_operator']} "
             f"{req['secondary_limit_pct']}%, evidence cutoff {req['as_of']}."}]
    for sid, cap in plan["scope_caps"].items():
        refs.append({"source_id": sid, "detail": f"Eligible placement in {_region(sid)}. "
                     + ("No scope spend cap." if cap is None else f"Spend cap ${cap}.")})
    for r in plan["ranking"]:
        src = r.get("ad_limit_source") or ""
        if src.startswith("ad-limit_"):
            refs.append({"source_id": src,
                         "detail": f"{r['ad_id']} limit in {_region(r['scope_id'])}: ${rules._num(r['ad_limit'])}."})
    for rid in plan["used_report_ids"]:
        hit = data.record_lookup(rid)
        if not hit:
            continue
        kind, row = hit
        d = data.delivery(row["delivery_id"]) or {}
        where = f"{d.get('ad_id')} in {_region(d.get('scope_id'))} ({row['delivery_id']})"
        if kind == "outcome":
            if row["count"] is None:
                detail = f"{where}: {row['event']} pending, settles {row['settles_on']}."
            else:
                detail = f"{where}: {row['count']} {row['event']} reported {row['reported_on']} on ${rules._num(d.get('spend_usd'))} spend."
        else:
            if row["numerator"] is None:
                detail = f"{where}: {row['metric']} pending, settles {row['settles_on']}."
            else:
                detail = (f"{where}: {row['metric']} {row['numerator']} of {row['denominator']} "
                          f"over {row['window_days']} days.")
        refs.append({"source_id": rid, "detail": detail})
    return refs


def build_row(case_id: str, final: dict | None) -> tuple[dict, dict]:
    """Returns (csv_row, report). final=None gives the engine-only plan with no model text."""
    req = data.get_request(case_id)
    report = {"case_id": case_id, "issues": []}
    final = final or {}
    params, dropped = clean_params(final.get("plan_params"))
    if dropped:
        report["issues"].append(f"dropped unknown plan params {dropped}")
    try:
        plan = rules.compute_plan(case_id, params)
    except Exception as e:  # bad params: fall back to the default plan
        report["issues"].append(f"plan params rejected ({type(e).__name__}: {e}); default plan used")
        params = {}
        plan = rules.compute_plan(case_id, {})
    report["issues"] += plan["warnings"]
    report["params"] = params

    known_ads = {a["ad_id"] for a in data.rows("select ad_id from ads.ads")}

    creative = []
    for c in final.get("creative_recommendations") or []:
        ad_id = c.get("ad_variant_id")
        if ad_id is not None and ad_id not in known_ads:
            report["issues"].append(f"creative rec with unknown ad {ad_id} set to null")
            ad_id = None
        item = {"ad_variant_id": ad_id, "element": _one_line(c.get("element")),
                "proposed_change": _one_line(c.get("proposed_change"))}
        if c.get("reference"):
            item["reference"] = _one_line(c["reference"])
        if c.get("reason"):
            item["reason"] = _one_line(c["reason"])
        if c.get("source_id"):
            sid = c["source_id"].strip()
            if _visible_ref(sid, case_id, req["as_of"]):
                item["source_id"] = sid
            else:
                report["issues"].append(f"creative rec source {sid} invalid or after cutoff; dropped")
        creative.append(item)

    comps = []
    test = plan.get("test_assessment")
    priced_done = False
    proposed = [c for c in final.get("comparisons") or [] if c.get("status") == "proposed"]
    flagged = any(c.get("uses_test_pricing") for c in proposed)
    for c in final.get("comparisons") or []:
        status = c.get("status")
        item = {"status": status}
        cid = c.get("comparison_id")
        if status == "analyzed":
            if not cid or not _visible_ref(cid, case_id, req["as_of"]) or not cid.startswith("ab-test_"):
                report["issues"].append(f"analyzed comparison with invalid id {cid}")
            item["comparison_id"] = cid
        else:
            item["comparison_id"] = None
        item["arms"] = [_one_line(a) for a in c.get("arms") or []]
        item["varied"] = [_one_line(a) for a in c.get("varied") or []]
        item["held_fixed"] = [_one_line(a) for a in c.get("held_fixed") or []]
        if status == "analyzed":
            item["finding"] = _one_line(c.get("finding"))
        else:
            item["decision_rule"] = _one_line(c.get("decision_rule"))
            if test and not priced_done and (c.get("uses_test_pricing") or not flagged):
                for k in TEST_FIELDS:
                    if k in test:
                        item[k] = test[k]
                priced_done = True
        comps.append(item)
    if test and not priced_done:
        report["issues"].append("test pricing computed but no proposed comparison to attach it to")

    refs, seen = [], set()
    for r in final.get("evidence_refs") or []:
        sid = (r.get("source_id") or "").strip()
        if not sid or sid in seen:
            continue
        if not _visible_ref(sid, case_id, req["as_of"]):
            report["issues"].append(f"evidence ref {sid} invalid or after cutoff; dropped")
            continue
        seen.add(sid)
        refs.append({"source_id": sid, "detail": _one_line(r.get("detail"))})
    for r in auto_refs(case_id, req, plan):
        if r["source_id"] not in seen:
            seen.add(r["source_id"])
            refs.append(r)

    rationale = _one_line(final.get("rationale"))
    if not rationale:
        report["issues"].append("missing rationale")

    row = {
        "case_id": case_id,
        "allocations_json": dumps(plan["allocations"]),
        "unallocated_budget_usd": dumps(plan["unallocated_budget_usd"]),
        "decision_metrics_json": dumps(plan["decision_metrics"]),
        "creative_recommendations_json": dumps(creative),
        "comparisons_json": dumps(comps),
        "evidence_refs_json": dumps(refs),
        "rationale": rationale,
    }
    report["allocations"] = plan["allocations"]
    report["unallocated"] = plan["unallocated_budget_usd"]
    return row, report


def check_row(row: dict, req: dict) -> list[str]:
    """Contract checks on a finished row."""
    errs = []
    for k in HEADER:
        if k not in row:
            errs.append(f"missing {k}")
    for k in HEADER:
        if k.endswith("_json"):
            try:
                v = json.loads(row[k])
                if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
                    errs.append(f"{k} is not an array of objects")
            except Exception:
                errs.append(f"{k} not valid JSON")
        if "\n" in row.get(k, "") or "\r" in row.get(k, ""):
            errs.append(f"{k} contains a line break")
    try:
        allocs = json.loads(row["allocations_json"])
        total = sum(float(a["allocation_usd"]) for a in allocs)
        un = float(json.loads(row["unallocated_budget_usd"]))
        if abs(total + un - float(req["budget_usd"])) > 0.005:
            errs.append(f"budget does not reconcile: {total} + {un} != {req['budget_usd']}")
        elig = {s["scope_id"]: s for s in data.case_scopes(req["case_id"]) if s["eligible"] == 1}
        for a in allocs:
            sid = a["scope"]["scope_id"]
            if sid not in elig:
                errs.append(f"allocation to non-eligible scope {sid}")
            if a["allocation_usd"] <= 0:
                errs.append("non-positive allocation")
        per_scope = {}
        for a in allocs:
            per_scope[a["scope"]["scope_id"]] = per_scope.get(a["scope"]["scope_id"], 0) + float(a["allocation_usd"])
        for sid, amt in per_scope.items():
            cap = elig.get(sid, {}).get("max_spend_usd")
            if cap is not None and amt > cap + 0.005:
                errs.append(f"scope {sid} over cap: {amt} > {cap}")
    except Exception as e:
        errs.append(f"allocation check failed: {e}")
    return errs
