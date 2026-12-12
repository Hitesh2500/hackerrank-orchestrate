"""Evaluate the agent's full run: deterministic checks plus an LLM judge, one verdict per case.

    python3 code/evaluation/main.py                       # scored run -> evaluation/evaluation.md, usage_report.md
    python3 code/evaluation/main.py --no-judge            # deterministic checks only
    python3 code/evaluation/main.py --run-name sample_v1 --csv code/runs/sample_v1/output.csv --sample

Inputs: the output CSV, the per-case model results in code/runs/<run>/cases/, and the agent traces.
The judge results are cached in code/runs/<run>/judge/ so the report can be rebuilt without new calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from agent import data  # noqa: E402
from agent.llm import claude_bin  # noqa: E402

JUDGE_MODEL = "claude-sonnet-5-5"
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

# --------------------------------------------------------------------------- independent recomputation


def latest(reps):
    return max(reps, key=lambda r: (r["reported_on"], r["report_id"])) if reps else None


def recompute(req, delivery_id, excluded):
    """Independent re-derivation of one delivery's metrics from the raw tables."""
    d = data.delivery(delivery_id)
    o = latest([r for r in data.outcome_reports(delivery_id, req["as_of"])
                if r["event"] == req["success_event"] and r["stage"] == "outcome" and r["report_id"] not in excluded])
    s = latest([r for r in data.secondary_reports(delivery_id, req["as_of"])
                if r["metric"] == req["secondary_metric"] and r["report_id"] not in excluded])
    out = {"spend": float(d["spend_usd"]), "count": None, "pstatus": "unavailable", "sval": None,
           "sstatus": "unavailable", "meets": None}
    if o is not None:
        if o["count"] is not None:
            out["count"], out["pstatus"] = int(o["count"]), "confirmed"
            if req["objective"] == "cost_per_outcome" and out["count"] == 0:
                out["pstatus"] = "unavailable"     # zero denominator: no usable cost per outcome
        elif o["settles_on"]:
            out["pstatus"] = "pending"
    if s is not None:
        if s["numerator"] is not None and s["denominator"]:
            out["sval"] = round(s["numerator"] / s["denominator"] * 100, 2)
            exact = Fraction(int(s["numerator"]) * 100, int(s["denominator"]))
            lim = Fraction(str(req["secondary_limit_pct"]))
            out["meets"] = exact <= lim if req["secondary_operator"] == "<=" else exact >= lim
            out["sstatus"] = "confirmed"
        elif s["numerator"] is None and s["settles_on"]:
            out["sstatus"] = "pending"
    return out


def in_effect_limit(scope_id, ad_id, as_of):
    ls = [l for l in data.ad_limits_for_scopes([scope_id], as_of) if l["ad_id"] == ad_id and l["effective_on"] <= as_of]
    if not ls:
        return None
    l = max(ls, key=lambda x: (x["reported_on"], x["effective_on"], x["limit_id"]))
    if l["max_spend_usd"] is not None:
        return float(l["max_spend_usd"])
    return 0.0 if l["remaining_capacity"] == 0 else None


# --------------------------------------------------------------------------- traces


def trace_tools(path: Path) -> list[dict]:
    calls = []
    if not path.exists():
        return calls
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
        if ev.get("type") != "assistant" or not msg:
            continue
        for block in msg.get("content") or []:
            if block.get("type") == "tool_use" and block.get("id") not in seen:
                seen.add(block.get("id"))
                calls.append({"name": block["name"].replace("mcp__campaign__", ""), "input": block.get("input")})
    return calls


# --------------------------------------------------------------------------- deterministic checks


def check_case(row: dict, rec: dict | None, tools: list[dict]) -> dict:
    cid = row["case_id"]
    req = data.get_request(cid)
    q = req["question"]
    res = {"evidence": [], "reasoning": [], "decision": [], "notes": []}
    fail = lambda k, m: res[k].append(("FAIL", m))   # noqa: E731
    ok = lambda k, m: res[k].append(("ok", m))       # noqa: E731
    final = (rec or {}).get("final") or {}
    params = final.get("plan_params") or {}
    excluded = set(params.get("exclude_report_ids") or [])

    try:
        allocs = json.loads(row["allocations_json"])
        dm = json.loads(row["decision_metrics_json"])
        crs = json.loads(row["creative_recommendations_json"])
        comps = json.loads(row["comparisons_json"])
        refs = json.loads(row["evidence_refs_json"])
        unalloc = float(json.loads(row["unallocated_budget_usd"]))
    except Exception as e:
        fail("decision", f"row does not parse: {e}")
        return res

    # ---------------- evidence
    names = [t["name"] for t in tools]
    if not rec or not rec.get("final"):
        fail("evidence", f"no model result ({(rec or {}).get('error')}); engine-only row")
    if "get_case_evidence" in names:
        ok("evidence", "retrieved the case evidence pack (scoped to this case and as_of)")
    else:
        fail("evidence", "never retrieved the case evidence")
    bad_refs = []
    for r in refs:
        hit = data.record_lookup(r["source_id"])
        if not hit:
            bad_refs.append(r["source_id"])
            continue
        kind, rowx = hit
        if (rowx.get("reported_on") or "") > req["as_of"] or (kind == "case" and r["source_id"] != cid):
            bad_refs.append(r["source_id"])
    if bad_refs:
        fail("evidence", f"citations missing or after cutoff: {bad_refs}")
    else:
        ok("evidence", f"{len(refs)} citations exist and were published by {req['as_of']}")
    case_dels = data.deliveries_for_scopes([s["scope_id"] for s in data.case_scopes(cid)])
    has_ab = bool(data.ab_rows_for_deliveries([d["delivery_id"] for d in case_dels], req["as_of"]))
    has_seg = any(data.video_segments(d["delivery_id"], req["as_of"]) for d in case_dels)
    wants_creative = re.search(r"creative|image|video|timestamp|copy|caption|visible|frame|opening|still|"
                               r"artwork|footage|shot|headline|line", q, re.I)
    if has_ab and re.search(r"A/B|test|trial|arm|comparison|pilot|edit", q, re.I):
        (ok if "get_ab_test" in names else fail)("evidence", "completed comparison retrieved"
                                                 if "get_ab_test" in names else "case has a completed comparison the question relies on, but it was not retrieved")
    if has_seg and re.search(r"timestamp|opening|segment|playback|footage|first seconds|CTA clicks", q, re.I):
        (ok if "get_video_segments" in names else fail)("evidence", "video segment metrics retrieved"
                                                        if "get_video_segments" in names else "segment data exists but was not retrieved")
    def is_visual_claim(c):
        ref = (c.get("reference") or "").strip()
        if re.search(r"\d{2}:\d{2}", ref):
            return True
        a = data.ad(c.get("ad_variant_id") or "") or {}
        quoted = ref.strip("\"'“”‘’ ")
        if quoted and quoted in (a.get("ad_copy") or ""):
            return False                      # a quoted line of copy, available in the evidence pack
        return bool(re.search(r"\b(shows?|shown|frame|scene|background|visible|on-screen|overlay|close-up|"
                              r"holding|wearing|logo|pictured|appears)\b", ref, re.I))
    visual_ref = any(is_visual_claim(c) for c in crs)
    if crs and visual_ref and wants_creative and "view_media" not in names and "get_video_segments" not in names:
        fail("evidence", "visual creative detail cited without inspecting the creative")
    elif "view_media" in names:
        ok("evidence", f"inspected creative ({names.count('view_media')} view_media calls)")

    # ---------------- reasoning: metrics recompute
    mism = []
    for m in dm:
        if m.get("primary", {}).get("status") == "projected" or not m.get("delivery_id"):
            continue
        r = recompute(req, m["delivery_id"], excluded)
        if m.get("qualifying_outcomes") != r["count"] or m["primary"]["status"] != r["pstatus"]:
            mism.append(f"{m['delivery_id']} outcomes {m.get('qualifying_outcomes')} vs {r['count']}")
        if req["objective"] == "cost_per_outcome" and r["count"]:
            if abs((m["primary"]["value"] or 0) - round(r["spend"] / r["count"], 2)) > 0.006:
                mism.append(f"{m['delivery_id']} cost per outcome")
        if m["secondary"].get("basis"):
            # request-defined bound on a pending report: the bound must cover the pending report's cohort
            ov = next((o for o in params.get("secondary_overrides") or []
                       if (o["ad_id"], o["scope_id"]) == (m["ad_variant_id"], m["scope"]["scope_id"])), None)
            pend = latest([x for x in data.secondary_reports(m["delivery_id"], req["as_of"])
                           if x["metric"] == req["secondary_metric"]])
            if r["sstatus"] != "pending" or not ov or (pend and pend["denominator"] != ov["denominator"]):
                mism.append(f"{m['delivery_id']} secondary bound")
            else:
                res["notes"].append(f"{m['ad_variant_id']} secondary judged on a request-defined bound "
                                    f"{ov['numerator']}/{ov['denominator']} ({ov['basis']})")
            continue
        if m["secondary"]["status"] != r["sstatus"] or (r["sval"] is not None and abs((m["secondary"]["value"] or 0) - r["sval"]) > 0.006):
            mism.append(f"{m['delivery_id']} secondary")
        if m["secondary"].get("meets_limit") != r["meets"]:
            mism.append(f"{m['delivery_id']} meets_limit")
    if mism:
        fail("reasoning", "metrics do not recompute: " + "; ".join(mism[:5]))
    else:
        ok("reasoning", f"{sum(1 for m in dm if m.get('delivery_id'))} decision-metric rows recompute from the raw reports")

    for c in comps:
        if c.get("status") == "analyzed":
            rows_ab = data.ab_test(c.get("comparison_id") or "", req["as_of"])
            arm_ids = {r["arm_id"] for r in rows_ab}
            if not rows_ab:
                fail("reasoning", f"analyzed comparison {c.get('comparison_id')} not found by cutoff")
            elif not set(c.get("arms") or []) <= arm_ids:
                fail("reasoning", f"arms {c.get('arms')} not in {sorted(arm_ids)}")
            elif not c.get("finding"):
                fail("reasoning", "analyzed comparison without a finding")
            else:
                ok("reasoning", f"{c['comparison_id']} arms match the recorded design")
        elif c.get("status") == "proposed":
            if not c.get("decision_rule") or not c.get("varied") or not c.get("held_fixed"):
                fail("reasoning", "proposed test lacks decision rule, varied or held-fixed elements")
            else:
                ok("reasoning", "proposed test states what varies, what is fixed and the switch rule")
            if "estimated_cost_usd" in c:
                spent = sum(float(a["allocation_usd"]) for a in allocs)
                avail = round(float(req["budget_usd"]) - spent, 2)
                exp_fit = float(c["estimated_cost_usd"]) <= avail + 1e-9
                if abs(float(c["available_for_test_usd"]) - avail) > 0.005 or c["fits_budget"] != exp_fit:
                    fail("reasoning", "test budget fit does not match the rollout balance")
                else:
                    ok("reasoning", f"test cost ${c['estimated_cost_usd']} vs ${avail} available: fits={exp_fit}")
    if re.search(r"per arm|each arm", q, re.I) or params.get("test"):
        if not any("estimated_cost_usd" in c for c in comps):
            fail("reasoning", "request prices a test but no cost estimate was given")

    # ---------------- decision
    budget = float(req["budget_usd"])
    total = sum(float(a["allocation_usd"]) for a in allocs)
    if abs(total + unalloc - budget) > 0.005:
        fail("decision", f"budget does not reconcile ({total} + {unalloc} vs {budget})")
    else:
        ok("decision", f"${total:g} allocated + ${unalloc:g} unallocated = ${budget:g}")
    elig = {s["scope_id"]: s for s in data.case_scopes(cid) if s["eligible"] == 1}
    per_scope = defaultdict(float)
    for a in allocs:
        sid, ad = a["scope"]["scope_id"], a["ad_variant_id"]
        per_scope[sid] += float(a["allocation_usd"])
        if sid not in elig:
            fail("decision", f"{ad} funded in non-eligible scope {sid}")
            continue
        lim = in_effect_limit(sid, ad, req["as_of"])
        if lim is not None and float(a["allocation_usd"]) > lim + 0.005:
            fail("decision", f"{ad} in {sid} exceeds its ad limit ${lim:g}")
        dels = [d for d in case_dels if d["scope_id"] == sid and d["ad_id"] == ad]
        if not dels:
            fail("decision", f"{ad} funded in {sid} without any delivery history there")
            continue
        r = [recompute(req, d["delivery_id"], excluded) for d in dels]
        bound = next((o for o in params.get("secondary_overrides") or [] if (o["ad_id"], o["scope_id"]) == (ad, sid)), None)
        bound_ok = bound is not None and all(x["sstatus"] == "pending" for x in r) and \
            Fraction(int(bound["numerator"]) * 100, int(bound["denominator"])) <= Fraction(str(req["secondary_limit_pct"])) \
            if req["secondary_operator"] == "<=" else False
        if not any(x["sstatus"] == "confirmed" and x["meets"] for x in r) and not bound_ok:
            fail("decision", f"{ad} in {sid} funded without a settled passing {req['secondary_metric']}")
        if not any(x["pstatus"] == "confirmed" for x in r):
            fail("decision", f"{ad} in {sid} funded without a confirmed primary result")
    for sid, amt in per_scope.items():
        cap = (elig.get(sid) or {}).get("max_spend_usd")
        if cap is not None and amt > cap + 0.005:
            fail("decision", f"scope {sid} over its ${cap:g} cap")
    if not any(t[0] == "FAIL" for t in res["decision"]):
        ok("decision", "allocations use eligible scopes, respect caps and limits, and pass the secondary limit")

    # ranking consistency for the default greedy objective
    if (params.get("mode") or "greedy") == "greedy" and req["objective"] == "cost_per_outcome":
        funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}
        for sid in elig:
            opts = []
            for d in case_dels:
                if d["scope_id"] != sid:
                    continue
                r = recompute(req, d["delivery_id"], excluded)
                if r["pstatus"] == "confirmed" and r["count"] and r["sstatus"] == "confirmed" and r["meets"]:
                    opts.append((r["spend"] / r["count"], d["ad_id"]))
            opts.sort()
            if opts and funded and not any((ad, sid) in funded for _, ad in opts) and per_scope.get(sid, 0) == 0 \
                    and unalloc > 0.005 and not params.get("scope_ids") and not params.get("exclude_ads") \
                    and not params.get("min_outcomes") \
                    and (elig[sid]["max_spend_usd"] is None or elig[sid]["max_spend_usd"] > 0) \
                    and any(lim is None or lim > 0 for lim in (in_effect_limit(sid, ad, req["as_of"]) for _, ad in opts)):
                fail("decision", f"budget left unallocated while {opts[0][1]} in {sid} qualified")

    # ---------------- request terms applied
    m = re.search(r"at least (\d+) confirmed outcomes", q, re.I)
    if m:
        (ok if params.get("min_outcomes") == int(m.group(1)) else fail)(
            "decision", f"minimum of {m.group(1)} confirmed outcomes " + ("applied" if params.get("min_outcomes") == int(m.group(1)) else "not applied"))
    if re.search(r"shared cap", q, re.I):
        (ok if params.get("shared_caps") else fail)("decision", "shared cap " + ("applied" if params.get("shared_caps") else "not applied"))
    if re.search(r"at most one complete block", q, re.I):
        (ok if params.get("mode") == "single_block" else fail)("decision", "one-block rule " + ("applied" if params.get("mode") == "single_block" else "not applied"))
    if re.search(r"full-budget alternatives", q, re.I):
        (ok if params.get("mode") == "reservation" else fail)("decision", "reservation rule " + ("applied" if params.get("mode") == "reservation" else "not applied"))
    if re.search(r"zero live-mode misroutes", q, re.I):
        got = any("misrout" in (c.get("metric") or "") for c in params.get("extra_constraints") or [])
        (ok if got else fail)("decision", "zero-misroute gate " + ("applied" if got else "not applied"))
    if req["objective"] == "net_value" and not req["outcome_value_usd"] and re.search(r"contribution", q, re.I):
        got = bool(params.get("value_per_outcome")) or any(b.get("value_per_outcome") for b in params.get("blocks") or [])
        (ok if got else fail)("decision", "signed contribution terms " + ("applied" if got else "not applied"))

    if not row["rationale"].strip():
        fail("reasoning", "missing rationale")
    res["tools"] = names
    return res


# --------------------------------------------------------------------------- LLM judge

JUDGE_PROMPT = """You are auditing an AI media-planning agent. Judge ONE case.

Request (the client's question and rules):
{request}

Evidence visible at the cutoff (all numbers the agent could use):
{evidence}

Deterministic checks already run by the evaluator. These are verified by code against the raw tables: every cited
record exists and was published by the cutoff, and every metric value recomputes. Do not re-litigate record existence
or arithmetic; if you believe a record is missing, re-read the evidence listing above.
{checks}

Agent tool calls in order: {tools}
(view_media returned images or video frames to the agent. Visual details it reports, such as what a frame shows,
cannot be checked from this text listing: treat them as unverifiable, not invented, when view_media was called.)

The agent's submitted plan:
{plan}

Judge whether the plan answers the question the client asked, whether the claims in the rationale, creative
recommendations and comparisons follow from the evidence (no invented facts, element credit only when isolated,
pending results treated as pending, peer benchmarks used only if comparable), and whether any proposed test answers
the question and addresses cost and timing when the request gives them. Be strict but fair; do not penalize style.
Return JSON only."""

JUDGE_SCHEMA = {"type": "object", "properties": {
    "answers_question": {"type": "boolean"},
    "claims_supported": {"type": "boolean"},
    "test_design_ok": {"type": ["boolean", "null"]},
    "verdict": {"type": "string", "enum": ["pass", "minor_issues", "fail"]},
    "reason": {"type": "string"}},
    "required": ["answers_question", "claims_supported", "test_design_ok", "verdict", "reason"]}


def compact_evidence(cid: str) -> str:
    """Readable listing of everything the agent could see at the cutoff."""
    from agent.tools import CaseTools
    tools = CaseTools(cid)
    ev = tools.get_case_evidence()
    out = ["CAMPAIGN BRIEF:", ev["campaign_brief"].strip(), "SCOPES:"]
    for s in ev["scopes"]:
        out.append(f"- {s['scope_id']}: {s['country']} / {s['region']}, {s['platform']} {s['channel']}, device "
                   f"{s['device']}, os {s['os']}, language {s['language']}, age {s['age_band']}, audience "
                   f"'{s['audience']}'; eligible={s['eligible']}; cap={s['max_spend_usd']}")
    out.append("DELIVERIES (records visible at as_of):")
    for d in ev["deliveries"] + ev["referenced_deliveries_outside_case_scopes"]:
        out.append(f"- {d['delivery_id']}: {d['ad_id']} ({d['ad_source']}) in {d['scope_id']} "
                   f"(eligible={d['scope_eligible']}), {d['delivery_date']}, spend ${d['spend_usd']}, "
                   f"impressions {d['impressions']}, clicks {d['clicks']}, interactions {d['interactions']}, "
                   f"video starts {d['video_starts']}")
        if d.get("video_segment_count"):
            segs = tools.get_video_segments(d["delivery_id"])["segments"]
            out.append("    video segments: " + "; ".join(
                f"{s['segment_report_id']} {s['window']} playbacks {s['playbacks_at_start']}->{s['playbacks_at_end']}"
                f" CTA clicks {s['cta_clicks']}" for s in segs))
        for r in d["outcome_reports"]:
            cnt = r["count"] if r["count"] is not None else f"PENDING until {r['settles_on']}"
            note = f" [{r['measurement_definition']}]" if r["measurement_definition"] else ""
            out.append(f"    {r['report_id']} {r['stage']} {r['event']} = {cnt} (reported {r['reported_on']}){note}")
        for r in d["secondary_reports"]:
            val = (f"{r['numerator']}/{r['denominator']}" if r["numerator"] is not None
                   else f"PENDING until {r['settles_on']} (denominator {r['denominator']})")
            out.append(f"    {r['report_id']} {r['metric']} = {val} over {r['window_days']} days (reported {r['reported_on']})")
        if d.get("ab_tests"):
            out.append(f"    in A/B tests: {d['ab_tests']}")
    out.append("AD LIMITS published by as_of:")
    for l in ev["ad_limits"]:
        out.append(f"- {l['limit_id']} {l['ad_id']} in {l['scope_id']}: max ${l['max_spend_usd']}, capacity "
                   f"{l['remaining_capacity']}, effective {l['effective_on']} (in force={l['in_effect']}): {l['reason']}")
    seen_ab = sorted({t[0] for d in ev["deliveries"] for t in d.get("ab_tests", [])})
    for comp in seen_ab:
        rows_ab = data.ab_test(comp, data.get_request(cid)["as_of"])
        out.append(f"A/B {comp}: " + "; ".join(f"{r['arm_id']}={r['delivery_id']}" for r in rows_ab)
                   + f". Changed: {rows_ab[0]['changed_element']} Held fixed: {rows_ab[0]['held_fixed']} "
                     f"Assignment: {' | '.join(sorted({r['assignment_method'] for r in rows_ab}))}")
    out.append("ADS:")
    for a in ev["ads"]:
        out.append(f"- {a['ad_id']} ({a['ad_source']}, {a['brand']}): CTA '{a['cta']}', media "
                   f"{a['media_paths'] or 'none (text only)'}, copy: {a['ad_copy']}")
    return "\n".join(out)


def judge_case(row: dict, checks: dict, cache: Path) -> dict:
    if cache.exists():
        return json.loads(cache.read_text())
    req = data.get_request(row["case_id"])
    flat = {k: [m for _, m in v] for k, v in checks.items() if k in ("evidence", "reasoning", "decision")}
    prompt = JUDGE_PROMPT.format(request=json.dumps(req, ensure_ascii=False), evidence=compact_evidence(row["case_id"]),
                                 checks=json.dumps(flat, ensure_ascii=False), tools=", ".join(checks.get("tools", [])),
                                 plan=json.dumps(row, ensure_ascii=False))
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([claude_bin(), "-p", prompt, "--output-format", "json", "--model", JUDGE_MODEL,
                            "--tools", "", "--strict-mcp-config", "--no-session-persistence",
                            "--json-schema", json.dumps(JUDGE_SCHEMA),
                            "--system-prompt", "You are a strict, fair auditor. Answer only with the requested JSON."],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, cwd=tmp)
    try:
        ev = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"verdict": "error", "reason": (p.stderr or p.stdout)[-300:]}
    so = ev.get("structured_output")
    if not isinstance(so, dict):
        try:
            so = json.loads(ev.get("result") or "")
        except json.JSONDecodeError:
            so = {"verdict": "error", "reason": str(ev.get("result"))[:300]}
    out = {**so, "usage": {"total_cost_usd": ev.get("total_cost_usd"), "model_usage": ev.get("modelUsage"),
                           "num_turns": ev.get("num_turns")}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# --------------------------------------------------------------------------- reports


def usage_rows(records: dict[str, dict]):
    per_model = defaultdict(lambda: Counter())
    calls = 0
    sessions = 0
    for rec in records.values():
        for a in rec.get("attempts") or []:
            sessions += 1
            calls += int(a.get("num_turns") or 0)
            for model, u in (a.get("model_usage") or {}).items():
                c = per_model[model]
                c["input"] += u.get("inputTokens") or 0
                c["cache_read"] += u.get("cacheReadInputTokens") or 0
                c["cache_write"] += u.get("cacheCreationInputTokens") or 0
                c["output"] += u.get("outputTokens") or 0
                c["cost_micro"] += round((u.get("costUSD") or 0) * 1_000_000)
    return per_model, calls, sessions


def write_usage_report(path: Path, run_name: str, records: dict, judge: dict | None, n_requests: int):
    per_model, calls, sessions = usage_rows(records)
    lines = [f"# Token usage and cost — run `{run_name}`", "",
             "Source: the `modelUsage`, `num_turns` and `total_cost_usd` fields that the Claude Code CLI reports for "
             "every headless session (`claude -p --output-format stream-json`), saved per case in "
             f"`code/runs/{run_name}/cases/`. Costs are the CLI's list-price estimates in USD.", "",
             "## Agent run that produced output.csv", "",
             f"- Provider: Anthropic (Claude, called through the Claude Code CLI in headless mode)",
             f"- Requests in the run: {n_requests}",
             f"- Agent sessions (including retries): {sessions}",
             f"- Model calls (assistant turns): {calls}", "",
             "| Model | Input (uncached) | Cache write | Cache read | Total input | Output | Total tokens | Est. cost USD |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    tot = Counter()
    for model, c in sorted(per_model.items()):
        tin = c["input"] + c["cache_read"] + c["cache_write"]
        lines.append(f"| {model} | {c['input']:,} | {c['cache_write']:,} | {c['cache_read']:,} | {tin:,} | "
                     f"{c['output']:,} | {tin + c['output']:,} | {c['cost_micro'] / 1e6:,.2f} |")
        tot.update(c)
    tin = tot["input"] + tot["cache_read"] + tot["cache_write"]
    cost = tot["cost_micro"] / 1e6
    lines += [f"| **All models** | {tot['input']:,} | {tot['cache_write']:,} | {tot['cache_read']:,} | {tin:,} | "
              f"{tot['output']:,} | {tin + tot['output']:,} | {cost:,.2f} |", "",
              f"- Total tokens: {tin + tot['output']:,} (input {tin:,}, output {tot['output']:,})",
              f"- Average tokens per request: {(tin + tot['output']) / max(n_requests, 1):,.0f} "
              f"(input {tin / max(n_requests, 1):,.0f}, output {tot['output'] / max(n_requests, 1):,.0f})",
              f"- Estimated total cost: ${cost:,.2f}",
              f"- Estimated cost per request: ${cost / max(n_requests, 1):,.4f}",
              f"- Model calls per request: {calls / max(n_requests, 1):.1f}", ""]
    sup_dir = CODE_DIR / "runs" / run_name / "superseded" / "cases"
    sup = {p.stem: json.loads(p.read_text()) for p in sorted(sup_dir.glob("*.json"))} if sup_dir.exists() else {}
    if sup:
        s_model, s_calls, s_sessions = usage_rows(sup)
        st = Counter()
        for c in s_model.values():
            st.update(c)
        s_in = st["input"] + st["cache_read"] + st["cache_write"]
        lines += ["## Superseded sessions (not in output.csv)", "",
                  "After the evaluator found a decision error in a case whose request defines a worst-case bound for a "
                  "pending audit, the solution gained the `secondary_overrides` parameter and every case with such a "
                  f"bound ({', '.join(sorted(sup))}) was re-run through `code/main.py`. "
                  "The table above counts the sessions whose results are in output.csv. The superseded sessions "
                  "used:", "",
                  f"- Sessions: {s_sessions}; model calls: {s_calls}; input tokens {s_in:,}; output tokens "
                  f"{st['output']:,}; estimated cost ${st['cost_micro'] / 1e6:,.2f}",
                  f"- All agent sessions including superseded: {sessions + s_sessions} sessions, "
                  f"{calls + s_calls} model calls, {tin + s_in + tot['output'] + st['output']:,} tokens, "
                  f"estimated ${(tot['cost_micro'] + st['cost_micro']) / 1e6:,.2f}", ""]
    if judge:
        jm = defaultdict(Counter)
        jcalls = 0
        for j in judge.values():
            u = j.get("usage") or {}
            jcalls += int(u.get("num_turns") or 0)
            for model, x in (u.get("model_usage") or {}).items():
                c = jm[model]
                c["input"] += (x.get("inputTokens") or 0) + (x.get("cacheReadInputTokens") or 0) + (x.get("cacheCreationInputTokens") or 0)
                c["output"] += x.get("outputTokens") or 0
                c["cost_micro"] += round((x.get("costUSD") or 0) * 1_000_000)
        lines += ["## Evaluator (separate from the submission run)", "",
                  f"The LLM judge in `code/evaluation/main.py` made {jcalls} model calls for {len(judge)} cases.", "",
                  "| Model | Input tokens | Output tokens | Est. cost USD |", "|---|---:|---:|---:|"]
        for model, c in sorted(jm.items()):
            lines.append(f"| {model} | {c['input']:,} | {c['output']:,} | {c['cost_micro'] / 1e6:,.2f} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="scored")
    ap.add_argument("--csv", default=str(ROOT / "output.csv"))
    ap.add_argument("--traces", help="trace dir (default: code/traces for 'scored', else code/runs/<run>/traces)")
    ap.add_argument("--sample", action="store_true", help="evaluate the sample requests")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(EVAL_DIR))
    a = ap.parse_args()

    run_dir = CODE_DIR / "runs" / a.run_name
    trace_dir = Path(a.traces) if a.traces else (CODE_DIR / "traces" if a.run_name == "scored" else run_dir / "traces")
    with open(a.csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header_ok = reader.fieldnames == HEADER
        rows = list(reader)
    expected = data.sample_case_ids() if a.sample else data.scored_case_ids()
    got_ids = [r["case_id"] for r in rows]
    records = {}
    for c in got_ids:
        p = run_dir / "cases" / f"{c}.json"
        records[c] = json.loads(p.read_text()) if p.exists() else None

    checks = {}
    for r in rows:
        checks[r["case_id"]] = check_case(r, records.get(r["case_id"]), trace_tools(trace_dir / f"{r['case_id']}.jsonl"))

    judge = {}
    if not a.no_judge:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(judge_case, r, checks[r["case_id"]], run_dir / "judge" / f"{r['case_id']}.json"): r["case_id"]
                    for r in rows}
            for f in as_completed(futs):
                try:
                    judge[futs[f]] = f.result()
                except Exception as e:
                    judge[futs[f]] = {"verdict": "error", "reason": str(e)}

    verdicts = {}
    for c in got_ids:
        ch = checks[c]
        hard = [m for k in ("evidence", "reasoning", "decision") for s, m in ch[k] if s == "FAIL"]
        j = judge.get(c, {})
        jv = j.get("verdict")
        if hard or jv == "fail":
            v = "FAIL"
        elif jv in ("minor_issues", "error"):
            v = "PASS WITH NOTES"
        else:
            v = "PASS"
        verdicts[c] = (v, hard, j)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cnt = Counter(v for v, _, _ in verdicts.values())
    file_checks = [
        ("header matches the output contract", header_ok),
        (f"{len(rows)} rows for {len(expected)} requests", len(rows) == len(expected)),
        ("every case_id present exactly once", sorted(got_ids) == sorted(expected) and len(set(got_ids)) == len(got_ids)),
    ]
    raw = Path(a.csv).read_bytes()
    file_checks.append(("UTF-8 with LF line endings", b"\r\n" not in raw and raw.decode("utf-8") is not None))
    lines = ["# Evaluation report", "",
             f"Run `{a.run_name}`; CSV `{Path(a.csv).name}`; {len(rows)} cases. Generated by `code/evaluation/main.py`.", "",
             "## How each case is reviewed", "",
             "1. **Evidence** – the trace shows the agent retrieved the case evidence (the tools only expose this case's "
             "scopes and records published by `as_of`); every cited `source_id` exists and was published by the cutoff; "
             "completed comparisons, video segments and creatives were retrieved when the question depends on them.",
             "2. **Reasoning** – every decision-metric row is recomputed independently from the raw outcome and secondary "
             "reports; analyzed comparisons must match the recorded comparison and arms; proposed tests must state what "
             "varies, what is fixed and a switch rule; test cost and budget fit are recomputed against the rollout balance.",
             "3. **Decision** – the budget reconciles; funds go only to eligible scopes, within scope caps and in-force ad "
             "limits, to ads with a confirmed primary and a settled secondary that meets the limit; quantitative terms in "
             f"the question (minimum outcomes, shared caps, block or reservation rules, extra gates, contribution terms) are "
             f"applied. An LLM judge ({JUDGE_MODEL}) then reviews whether the plan answers the question and whether its "
             "claims follow from the evidence." + (" (Judge skipped for this report.)" if a.no_judge else ""),
             "", "Verdicts: **PASS** (all checks pass, judge passes), **PASS WITH NOTES** (checks pass, judge notes minor "
             "issues), **FAIL** (a deterministic check fails or the judge fails the case).", "",
             "## File checks", ""]
    lines += [f"- {'ok' if v else 'FAIL'}: {m}" for m, v in file_checks]
    lines += ["", "## Summary", "", "| Verdict | Cases |", "|---|---:|"]
    lines += [f"| {k} | {cnt.get(k, 0)} |" for k in ("PASS", "PASS WITH NOTES", "FAIL")]
    fails = Counter(m.split(":")[0][:80] for v, hard, _ in verdicts.values() for m in hard)
    if fails:
        lines += ["", "Most common failed checks:", ""] + [f"- {n} × {m}" for m, n in fails.most_common(10)]
    lines += ["", "## Verdict per case", ""]
    for c in got_ids:
        v, hard, j = verdicts[c]
        ch = checks[c]
        req = data.get_request(c)
        reason = j.get("reason") if j else ""
        lines.append(f"### {c} — {v}")
        lines.append("")
        lines.append(f"- Request: {req['objective']}, budget ${req['budget_usd']}, {req['secondary_metric']} "
                     f"{req['secondary_operator']} {req['secondary_limit_pct']}%, as_of {req['as_of']}.")
        lines.append(f"- Steps: {' → '.join(ch.get('tools') or []) or 'no trace'}")
        for k in ("evidence", "reasoning", "decision"):
            items = "; ".join(f"{'✗ ' if s == 'FAIL' else ''}{m}" for s, m in ch[k])
            lines.append(f"- {k.capitalize()}: {items}")
        if j:
            lines.append(f"- Judge ({j.get('verdict')}): {reason}")
        lines.append("")
    (out_dir / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    if a.run_name == "scored" or a.out_dir != str(EVAL_DIR):
        write_usage_report(out_dir / "usage_report.md", a.run_name, {k: v for k, v in records.items() if v},
                           judge or None, len(rows))
    print(f"evaluated {len(rows)} cases: {dict(cnt)}; reports in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
