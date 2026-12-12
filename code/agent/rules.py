"""Deterministic plan engine.

Rules R1-R7 reproduce all 37 worked samples (see README). The ``params`` dict carries the
case-specific choices the model makes after reading the question (thresholds, terms quoted in
text, exclusions, test pricing). Every number in the final plan comes from this module.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from fractions import Fraction

from . import data

OBJECTIVES = ("cost_per_outcome", "max_confirmed_outcomes", "net_value")
EPS = 1e-9


# --------------------------------------------------------------------------- helpers

def _num(x):
    """Render whole numbers as int, others rounded to 2dp."""
    if x is None:
        return None
    x = round(float(x), 2)
    return int(x) if abs(x - round(x)) < EPS else x


def _pct(num, den):
    return round(num / den * 100, 2)


def _meets(num, den, op, limit):
    """Exact inclusive comparison of num/den*100 against limit."""
    exact = Fraction(int(num) * 100, int(den))
    lim = Fraction(str(limit))
    if op == "<=":
        return exact <= lim
    if op == ">=":
        return exact >= lim
    if op in ("==", "="):
        return exact == lim
    if op == "<":
        return exact < lim
    if op == ">":
        return exact > lim
    raise ValueError(op)


def _latest(reports, key="reported_on"):
    return max(reports, key=lambda r: (r[key], r.get("report_id", ""))) if reports else None


def _report_status(rep, value_field):
    if rep is None:
        return "unavailable"
    if rep[value_field] is None:
        return "pending" if rep.get("settles_on") else "unavailable"
    return "confirmed"


# --------------------------------------------------------------------------- evidence per delivery

def outcome_report(req, delivery_id, exclude_ids=(), event=None):
    """R1: latest visible outcome report for the success event (excluded IDs skipped)."""
    event = event or req["success_event"]
    reps = [r for r in data.outcome_reports(delivery_id, req["as_of"])
            if r["event"] == event and r["stage"] == "outcome" and r["report_id"] not in exclude_ids]
    return _latest(reps)


def secondary_report(req, delivery_id, metric=None, exclude_ids=()):
    metric = metric or req["secondary_metric"]
    reps = [r for r in data.secondary_reports(delivery_id, req["as_of"])
            if r["metric"] == metric and r["report_id"] not in exclude_ids]
    return _latest(reps)


def effective_ad_limit(scope_id, ad_id, as_of):
    """R6: latest limit published and in effect at as_of."""
    ls = [l for l in data.ad_limits_for_scopes([scope_id], as_of)
          if l["ad_id"] == ad_id and l["effective_on"] <= as_of]
    if not ls:
        return None
    return max(ls, key=lambda l: (l["reported_on"], l["effective_on"], l["limit_id"]))


def _limit_cap(lim):
    if lim is None:
        return None
    if lim["max_spend_usd"] is not None:
        return float(lim["max_spend_usd"])
    if lim["remaining_capacity"] == 0:
        return 0.0
    return None


# --------------------------------------------------------------------------- metric rows

def _value_per_outcome(req, params, ad_id):
    vals = params.get("value_per_outcome") or {}
    if ad_id in vals and vals[ad_id] is not None:
        return float(vals[ad_id])
    return data.fnum(req.get("outcome_value_usd"))


def _incentive(req, params):
    if params.get("incentive_per_outcome") is not None:
        return float(params["incentive_per_outcome"])
    return data.fnum(req.get("incentive_cost_usd")) or 0.0


def metric_row(req, params, deliveries, label=None):
    """Primary and secondary metrics for one delivery, or several pooled deliveries."""
    excl = set(params.get("exclude_report_ids") or [])
    obj = req["objective"]
    d0 = deliveries[0]
    spend = sum(float(d["spend_usd"]) for d in deliveries)
    orep = [outcome_report(req, d["delivery_id"], excl) for d in deliveries]
    srep = [secondary_report(req, d["delivery_id"], exclude_ids=excl) for d in deliveries]

    pstatuses = {_report_status(r, "count") for r in orep}
    cnt = None
    if pstatuses == {"confirmed"}:
        cnt = sum(int(r["count"]) for r in orep)
        pstatus = "confirmed"
    else:
        pstatus = "pending" if "pending" in pstatuses else "unavailable"

    pval = None
    if pstatus == "confirmed":
        if obj == "cost_per_outcome":
            if cnt > 0:
                pval = round(spend / cnt, 2)
            else:
                pstatus = "unavailable"          # zero outcomes: cost per outcome undefined
        elif obj == "max_confirmed_outcomes":
            pval = cnt
        elif obj == "net_value":
            v = _value_per_outcome(req, params, d0["ad_id"])
            if v is None:
                pstatus = "unavailable"
            else:
                pval = round(cnt * (v - _incentive(req, params)) - spend, 2)

    op, lim = req["secondary_operator"], float(req["secondary_limit_pct"])
    sst = {_report_status(r, "numerator") for r in srep}
    snum = sden = sval = meets = None
    if sst == {"confirmed"} and all(r["denominator"] for r in srep):
        snum = sum(int(r["numerator"]) for r in srep)
        sden = sum(int(r["denominator"]) for r in srep)
        sval = _pct(snum, sden)
        meets = _meets(snum, sden, op, lim)
        sstatus = "confirmed"
    else:
        sstatus = "pending" if "pending" in sst else "unavailable"

    # A bound the request itself defines for a pending secondary (e.g. worst case with unresolved items).
    sbasis = None
    for ov in params.get("secondary_overrides") or []:
        if (ov.get("ad_id"), ov.get("scope_id")) == (d0["ad_id"], d0["scope_id"]) and len(deliveries) == 1 \
                and sstatus != "confirmed" and ov.get("denominator"):
            snum, sden = int(ov["numerator"]), int(ov["denominator"])
            sval = _pct(snum, sden)
            meets = _meets(snum, sden, op, lim)
            sstatus = "projected"
            sbasis = ov.get("basis") or "bound defined in the request"

    extra = []
    for c in params.get("extra_constraints") or []:
        reps = [secondary_report(req, d["delivery_id"], metric=c["metric"], exclude_ids=excl) for d in deliveries]
        st = {_report_status(r, "numerator") for r in reps}
        e = {"metric": c["metric"], "operator": c.get("operator", "<="), "limit": c["limit"],
             "report_ids": [r["report_id"] for r in reps if r]}
        if st == {"confirmed"} and all(r["denominator"] for r in reps):
            n = sum(int(r["numerator"]) for r in reps)
            dd = sum(int(r["denominator"]) for r in reps)
            e.update(numerator=n, denominator=dd, value=_pct(n, dd), status="confirmed",
                     meets_limit=_meets(n, dd, e["operator"], c["limit"]))
        else:
            e.update(value=None, status="pending" if "pending" in st else "unavailable", meets_limit=None)
        extra.append(e)

    return {
        "ad_id": d0["ad_id"], "scope_id": d0["scope_id"],
        "delivery_ids": [d["delivery_id"] for d in deliveries], "label": label,
        "spend": spend, "count": cnt, "pstatus": pstatus, "pval": pval,
        "sstatus": sstatus, "sval": sval, "snum": snum, "sden": sden, "meets": meets, "sbasis": sbasis,
        "op": op, "limit": lim, "extra": extra,
        "outcome_report_ids": [r["report_id"] for r in orep if r],
        "secondary_report_ids": [r["report_id"] for r in srep if r],
        "pending_until": max([r["settles_on"] for r in orep + srep if r and r.get("settles_on")
                              and (r.get("count") is None and r.get("numerator") is None)] or [None],
                             key=lambda x: x or ""),
    }


def _fundable(req, params, m):
    """R3 plus case-specific gates. Returns (ok, reason)."""
    excluded = {(e.get("ad_id"), e.get("scope_id")) for e in params.get("exclude_ads") or []}
    if (m["ad_id"], None) in excluded or (m["ad_id"], m["scope_id"]) in excluded:
        return False, "excluded by request terms"
    if m["pstatus"] != "confirmed" or m["pval"] is None:
        return False, f"primary {m['pstatus']}"
    if m["sstatus"] != "confirmed" and not (m["sstatus"] == "projected" and m.get("sbasis")):
        return False, f"secondary {m['sstatus']}"
    if not m["meets"]:
        return False, "secondary limit missed"
    for e in m["extra"]:
        if e["status"] != "confirmed":
            return False, f"{e['metric']} {e['status']}"
        if not e["meets_limit"]:
            return False, f"{e['metric']} limit missed"
    mo = params.get("min_outcomes")
    if mo is not None and (m["count"] or 0) < int(mo):
        return False, f"fewer than {mo} confirmed outcomes"
    return True, ""


def _rank_key(req, m):
    obj = req["objective"]
    if obj == "cost_per_outcome":
        return (m["spend"] / m["count"], m["ad_id"], m["scope_id"])
    if obj == "max_confirmed_outcomes":
        return (-m["count"], m["spend"], m["ad_id"], m["scope_id"])
    if obj == "net_value":
        return (-(m["pval"] / m["spend"]), m["ad_id"], m["scope_id"])
    raise ValueError(obj)


# --------------------------------------------------------------------------- test feasibility

def assess_test(test: dict, available_usd: float) -> dict:
    """Cost, budget fit and (optionally) timing of a proposed A/B test."""
    arms = int(test.get("arms") or 2)
    per_arm = float(test.get("per_arm_media_usd") or 0)
    fee = float(test.get("one_time_fee_usd") or 0)
    cost = arms * per_arm + fee
    out = {
        "arms": arms, "per_arm_media_usd": _num(per_arm), "one_time_fee_usd": _num(fee),
        "estimated_cost_usd": _num(cost), "available_for_test_usd": _num(available_usd),
        "fits_budget": cost <= available_usd + EPS,
    }
    if cost > available_usd + EPS:
        out["shortfall_usd"] = _num(cost - available_usd)
        out["affordable_per_arm_usd"] = _num(max(available_usd - fee, 0) / arms)
    else:
        out["headroom_usd"] = _num(available_usd - cost)
    req_n = test.get("required_per_arm")
    if req_n is not None:
        out["required_per_arm"] = int(req_n)
        avail_n = test.get("available_per_arm")
        if avail_n is not None:
            out["available_per_arm"] = int(avail_n)
            out["sample_feasible"] = int(avail_n) >= int(req_n)
        daily = test.get("assigned_per_arm_per_day")
        if daily:
            out["delivery_days"] = math.ceil(int(req_n) / float(daily))
    if test.get("delivery_days") is not None:
        out["delivery_days"] = int(test["delivery_days"])
    if test.get("start_date") and test.get("result_deadline"):
        start = date.fromisoformat(test["start_date"])
        days = int(out.get("delivery_days") or 0) + int(test.get("review_days") or 0)
        result_date = start + timedelta(days=days)
        out.update(start_date=test["start_date"], review_days=int(test.get("review_days") or 0),
                   result_date=result_date.isoformat(), result_deadline=test["result_deadline"],
                   fits_deadline=result_date <= date.fromisoformat(test["result_deadline"]))
        if out.get("sample_feasible") is False:
            out["fits_deadline"] = False
    return out


# --------------------------------------------------------------------------- the plan

def compute_plan(case_id: str, params: dict | None = None) -> dict:
    params = dict(params or {})
    if params.get("mode") == "reservation":
        vals = dict(params.get("value_per_outcome") or {})
        for b in params.get("blocks") or []:
            if b.get("value_per_outcome") is not None and b["ad_id"] not in vals:
                vals[b["ad_id"]] = b["value_per_outcome"]
        params["value_per_outcome"] = vals
    req = data.get_request(case_id)
    if req["objective"] not in OBJECTIVES:
        raise ValueError(f"unknown objective {req['objective']}")
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    warnings = []

    scopes = data.case_scopes(case_id)
    eligible = [s for s in scopes if s["eligible"] == 1]                       # R2
    allowed_scopes = set(params.get("scope_ids") or [s["scope_id"] for s in eligible])
    bad = allowed_scopes - {s["scope_id"] for s in eligible}
    if bad:
        warnings.append(f"ignored non-eligible or unknown scope_ids {sorted(bad)}")
        allowed_scopes -= bad

    dels = data.deliveries_for_scopes([s["scope_id"] for s in eligible])
    pools = params.get("pool") or []
    pooled_ids = {i for p in pools for i in p.get("delivery_ids", [])}
    rows = [metric_row(req, params, [d]) for d in dels]                       # R7
    rank_rows = [m for m in rows if m["delivery_ids"][0] not in pooled_ids]
    pool_rows = []
    for p in pools:
        ds = [d for d in dels if d["delivery_id"] in set(p.get("delivery_ids", []))]
        if len(ds) < 2 or len({(d["ad_id"], d["scope_id"]) for d in ds}) != 1:
            warnings.append(f"pool {p.get('delivery_ids')} ignored: needs 2+ deliveries of one ad in one eligible scope")
            rank_rows += [m for m in rows if m["delivery_ids"][0] in {d['delivery_id'] for d in ds}]
            continue
        pr = metric_row(req, params, ds, label=p.get("label") or "pooled")
        pool_rows.append(pr)
        rank_rows.append(pr)

    for m in rank_rows:
        m["fundable"], m["why_not"] = _fundable(req, params, m)
    cands = sorted([m for m in rank_rows if m["fundable"] and m["scope_id"] in allowed_scopes],
                   key=lambda m: _rank_key(req, m))

    # caps --------------------------------------------------------------------------
    scope_cap = {}
    for s in eligible:
        scope_cap[s["scope_id"]] = budget if s["max_spend_usd"] is None else float(s["max_spend_usd"])
    for o in params.get("scope_cap_overrides") or []:
        scope_cap[o["scope_id"]] = float(o["cap_usd"])
    ad_cap = {}
    cap_source = {}
    for m in cands:
        lim = effective_ad_limit(m["scope_id"], m["ad_id"], as_of)
        c = _limit_cap(lim)
        if c is not None:
            ad_cap[(m["ad_id"], m["scope_id"])] = c
            cap_source[(m["ad_id"], m["scope_id"])] = lim["limit_id"]
    for o in params.get("ad_cap_overrides") or []:
        ad_cap[(o["ad_id"], o["scope_id"])] = float(o["cap_usd"])
        cap_source[(o["ad_id"], o["scope_id"])] = "request text"
    shared = [{"ad_ids": set(s["ad_ids"]), "scope_ids": set(s.get("scope_ids") or []),
               "left": float(s["cap_usd"])} for s in params.get("shared_caps") or []]

    mode = params.get("mode") or "greedy"
    allocs, projections = [], []
    remaining = budget

    if mode == "greedy":                                                      # R5
        ad_used = {}
        for m in cands:
            key = (m["ad_id"], m["scope_id"])
            amt = min(scope_cap.get(m["scope_id"], 0), remaining)
            if key in ad_cap:
                amt = min(amt, ad_cap[key] - ad_used.get(key, 0))
            for s in shared:
                if m["ad_id"] in s["ad_ids"] and (not s["scope_ids"] or m["scope_id"] in s["scope_ids"]):
                    amt = min(amt, s["left"])
            amt = math.floor(amt * 100 + EPS) / 100
            if amt <= 0:
                continue
            allocs.append({"ad_variant_id": m["ad_id"], "scope": {"scope_id": m["scope_id"]},
                           "allocation_usd": _num(amt)})
            scope_cap[m["scope_id"]] -= amt
            ad_used[key] = ad_used.get(key, 0) + amt
            for s in shared:
                if m["ad_id"] in s["ad_ids"] and (not s["scope_ids"] or m["scope_id"] in s["scope_ids"]):
                    s["left"] -= amt
            remaining -= amt
    elif mode in ("single_block", "reservation"):
        by_key = {(m["ad_id"], m["scope_id"]): m for m in rank_rows}
        best = None
        for b in params.get("blocks") or []:
            key = (b["ad_id"], b["scope_id"])
            m = by_key.get(key)
            price = float(b["price_usd"])
            proj = {"ad_variant_id": b["ad_id"], "scope": {"scope_id": b["scope_id"]}, "price_usd": _num(price),
                    "source_id": b.get("source_id")}
            if m is None:
                proj.update(eligible=False, reason="no eligible delivery for this ad and scope")
                projections.append(proj)
                continue
            ok, why = m["fundable"], m["why_not"]
            if req["objective"] == "net_value" and m["pstatus"] == "unavailable" and m["count"] is not None:
                ok, why = True, ""
            if m["count"] is None or m["spend"] <= 0:
                ok, why = False, why or "no confirmed historical outcomes"
            if ok and (m["sstatus"] != "confirmed" or not m["meets"]):
                ok, why = False, "secondary limit not met"
            if price > budget + EPS:
                ok, why = False, "price exceeds budget"
            if b["scope_id"] not in allowed_scopes:
                ok, why = False, "scope not selected"
            projected = math.floor(price * (m["count"] or 0) / m["spend"] + EPS) if m["spend"] > 0 else 0
            proj.update(historical_spend_usd=_num(m["spend"]), historical_outcomes=m["count"],
                        projected_outcomes=projected, eligible=ok, reason=why or None)
            if mode == "reservation":
                v = b.get("value_per_outcome")
                v = float(v) if v is not None else _value_per_outcome(req, params, b["ad_id"])
                if v is None:
                    proj.update(eligible=False, reason="no contribution value")
                    projections.append(proj)
                    continue
                inc = _incentive(req, params)
                net = projected * (v - inc) - price
                proj.update(value_per_outcome=_num(v), incentive_per_outcome=_num(inc),
                            projected_net_value_usd=_num(net))
                score = net if (ok and net > 0) else None
            else:
                score = projected if ok else None
            projections.append(proj)
            if score is not None and (best is None or score > best[0] + EPS
                                      or (abs(score - best[0]) < EPS and price < best[1])):
                best = (score, price, b)
        if best is not None:
            b = best[2]
            allocs.append({"ad_variant_id": b["ad_id"], "scope": {"scope_id": b["scope_id"]},
                           "allocation_usd": _num(best[1])})
            remaining -= best[1]
    else:
        raise ValueError(f"unknown mode {mode}")

    unallocated = _num(budget - sum(float(a["allocation_usd"]) for a in allocs))

    # decision metrics (R7) ------------------------------------------------------------
    unit = "count" if req["objective"] == "max_confirmed_outcomes" else "USD"
    dm = []
    for m in rows + pool_rows:
        row = {"ad_variant_id": m["ad_id"], "scope": {"scope_id": m["scope_id"]}}
        if len(m["delivery_ids"]) > 1:
            row["delivery_ids"] = m["delivery_ids"]
            row["pooled"] = True
        else:
            row["delivery_id"] = m["delivery_ids"][0]
        row["spend_usd"] = _num(m["spend"])
        row["qualifying_outcomes"] = m["count"]
        row["primary"] = {"name": req["objective"], "unit": unit, "value": m["pval"], "status": m["pstatus"]}
        row["secondary"] = {"name": req["secondary_metric"], "unit": "percent", "value": m["sval"],
                            "numerator": m["snum"], "denominator": m["sden"], "status": m["sstatus"],
                            "operator": m["op"], "limit": _num(m["limit"]), "meets_limit": m["meets"]}
        if m.get("sbasis"):
            row["secondary"]["basis"] = m["sbasis"]
            row["secondary"]["report_status"] = "pending"
        if m["extra"]:
            row["additional_limits"] = [{k: v for k, v in e.items() if k != "report_ids"} for e in m["extra"]]
        if m["pending_until"]:
            row["pending_until"] = m["pending_until"]
        dm.append(row)
    for p in projections:
        if "projected_outcomes" in p:
            dm.append({"ad_variant_id": p["ad_variant_id"], "scope": p["scope"], "block_price_usd": p["price_usd"],
                       "primary": {"name": "projected_net_value" if mode == "reservation" else
                                   "projected_qualifying_outcomes",
                                   "unit": "USD" if mode == "reservation" else "count",
                                   "value": p.get("projected_net_value_usd", p["projected_outcomes"]),
                                   "status": "projected"},
                       "projected_outcomes": p["projected_outcomes"]})

    test = None
    if params.get("test"):
        test = assess_test(params["test"], budget - sum(float(a["allocation_usd"]) for a in allocs))

    used_reports = sorted({rid for m in rows + pool_rows for rid in m["outcome_report_ids"] + m["secondary_report_ids"]
                           + [i for e in m["extra"] for i in e["report_ids"]]})
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}
    return {
        "case_id": case_id,
        "allocations": allocs,
        "unallocated_budget_usd": unallocated,
        "decision_metrics": dm,
        "projections": projections,
        "test_assessment": test,
        "ranking": [{"ad_id": m["ad_id"], "scope_id": m["scope_id"], "delivery_ids": m["delivery_ids"],
                     "fundable": m["fundable"], "why_not": m["why_not"] or None,
                     "ad_limit": ad_cap.get((m["ad_id"], m["scope_id"])),
                     "ad_limit_source": cap_source.get((m["ad_id"], m["scope_id"])),
                     "funded": (m["ad_id"], m["scope_id"]) in funded}
                    for m in sorted(rank_rows, key=lambda m: (not m["fundable"],
                                                              _rank_key(req, m) if m["fundable"] else (0,)))],
        "scope_caps": {s["scope_id"]: (None if s["max_spend_usd"] is None else _num(s["max_spend_usd"]))
                       for s in eligible},
        "used_report_ids": used_reports,
        "params": params,
        "warnings": warnings,
    }
