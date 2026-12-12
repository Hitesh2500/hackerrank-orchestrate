"""Compare the deterministic engine (no model) with the 37 worked samples.

    python3 code/agent/selfcheck.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import data, rules  # noqa: E402


def norm_alloc(a):
    return sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in a)


def main() -> int:
    outs = data.sample_outputs()
    ok_a = ok_u = rows_tot = rows_ok = 0
    bad = []
    cases = data.sample_case_ids()
    for cid in cases:
        plan = rules.compute_plan(cid, {})
        exp = outs[cid]
        ma = norm_alloc(plan["allocations"]) == norm_alloc(json.loads(exp["allocations_json"]))
        mu = abs(float(plan["unallocated_budget_usd"]) - float(exp["unallocated_budget_usd"])) < 1e-9
        ok_a += ma
        ok_u += mu
        if not (ma and mu):
            bad.append((cid, "alloc", norm_alloc(plan["allocations"]), plan["unallocated_budget_usd"],
                        "expected", exp["allocations_json"], exp["unallocated_budget_usd"]))
        exp_dm = {(e["ad_variant_id"], e["scope"]["scope_id"]): e for e in json.loads(exp["decision_metrics_json"])}
        got_dm = {(e["ad_variant_id"], e["scope"]["scope_id"]): e for e in plan["decision_metrics"]}
        if set(exp_dm) != set(got_dm):
            bad.append((cid, "dm rows", sorted(set(got_dm) ^ set(exp_dm))))
        for k in set(exp_dm) & set(got_dm):
            e, g = exp_dm[k], got_dm[k]
            rows_tot += 1
            diffs = []
            for part in ("primary", "secondary"):
                for fld, ev in e[part].items():
                    gv = g[part].get(fld)
                    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
                    if num(ev) and num(gv):
                        if abs(ev - gv) > 0.005:
                            diffs.append((part, fld, gv, ev))
                    elif ev != gv:
                        diffs.append((part, fld, gv, ev))
            for fld in ("spend_usd", "qualifying_outcomes"):
                if fld in e and e[fld] != g.get(fld):
                    diffs.append((fld, g.get(fld), e[fld]))
            if diffs:
                bad.append((cid, "dm field", k, diffs))
            else:
                rows_ok += 1
    print(f"allocations exact: {ok_a}/{len(cases)}")
    print(f"unallocated exact: {ok_u}/{len(cases)}")
    print(f"decision-metric rows exact: {rows_ok}/{rows_tot}")
    for b in bad:
        print("MISMATCH", b)
    return 0 if (ok_a == ok_u == len(cases) and rows_ok == rows_tot and not bad) else 1


if __name__ == "__main__":
    raise SystemExit(main())
