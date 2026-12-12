"""Agent tool layer (issue #24): behaviour on case_01, as_of leakage over every request, cross-case refusal."""

import json
import re

import pytest

from campaign_agent.agent.tools import ToolContext, ToolRegistry, to_anthropic_tools, to_openai_tools
from campaign_agent.agent.trace import Tracer
from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine.metrics import compute_case_metrics


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def requests_():
    return load_all_requests()


@pytest.fixture(scope="module")
def reg01(store, requests_):
    return ToolRegistry.for_case(store, requests_["case_01"])


ID_RE = re.compile(r"\b(?:ad-limit|outcome-report|secondary-report|delivery|video-segment|ab-test)_\d+\b")


def ids_in(obj) -> set[str]:
    return set(ID_RE.findall(json.dumps(obj)))


# ---------------------------------------------------------------- specs
def test_specs_are_valid_json_schema_and_convertible(reg01):
    specs = reg01.specs()
    names = [s["name"] for s in specs]
    assert len(names) == len(set(names))
    assert set(names) >= {"get_request", "get_brief", "list_scopes", "query_performance", "get_ad_limits",
                          "list_comparisons", "get_ab_test", "get_video_segments", "inspect_creative",
                          "get_peer_delivery"}
    for s in specs:
        assert set(s) == {"name", "description", "input_schema"}
        assert s["description"].strip()
        sch = s["input_schema"]
        assert sch["type"] == "object" and sch["additionalProperties"] is False
        assert set(sch["required"]) <= set(sch["properties"])
        assert all("type" in p for p in sch["properties"].values())
        assert "as_of" not in sch["properties"] and "case_id" not in sch["properties"]
        json.dumps(s)
    anth = to_anthropic_tools(specs)
    assert anth == specs  # identical shape, but a copy
    assert anth[0]["input_schema"] is not specs[0]["input_schema"]
    oai = to_openai_tools(specs)
    assert oai[0] == {"type": "function", "function": {"name": specs[0]["name"], "description": specs[0]["description"],
                                                       "parameters": specs[0]["input_schema"]}}
    flat = to_openai_tools(specs, responses_api=True)
    assert flat[0]["name"] == specs[0]["name"] and flat[0]["parameters"] == specs[0]["input_schema"]


# ---------------------------------------------------------------- case_01 behaviour
def test_get_request_and_brief(reg01):
    r = reg01.call("get_request")
    assert r["ok"] and r["as_of"] == "2026-06-05" and r["source_ids"] == ["case_01"]
    assert r["data"]["budget_usd"] == 180.0 and r["data"]["campaign_id"] == "campaign_03"
    b = reg01.call("get_brief")
    assert b["ok"] and "campaign_03" in b["data"]["brief_markdown"] and b["source_ids"] == ["campaign_03"]


def test_list_scopes(reg01):
    r = reg01.call("list_scopes")["data"]
    assert [s["scope_id"] for s in r["scopes"]] == ["scope_110", "scope_116"] or len(r["scopes"]) == 2
    assert all({"eligible", "max_spend_usd", "ad_ids", "platform", "country"} <= set(s) for s in r["scopes"])
    assert any(a["ad_source"] == "peer" for a in r["campaign_ads"])
    assert all(p["delivery_date"] <= "2026-06-05" for p in r["peer_deliveries"])


def test_query_performance_matches_engine(store, requests_, reg01):
    req = requests_["case_01"]
    res = reg01.call("query_performance")
    assert res["ok"]
    engine = {(p.scope_id, p.ad_id): p for p in compute_case_metrics(store, req, include_counts=True)}
    got = {(p["scope_id"], p["ad_id"]): p for p in res["data"]["pairs"]}
    assert set(engine) <= set(got)
    for k, pm in engine.items():
        m = got[k]["metrics"]
        assert m["primary"] == pm.primary.to_json()
        assert m["secondary"] == pm.secondary.to_json(include_counts=True)
        assert m["spend_usd"] == pm.to_json()["spend_usd"]
        assert [d["delivery_id"] for d in got[k]["deliveries"]] == list(pm.delivery_ids)
    d0 = res["data"]["pairs"][0]["deliveries"][0]
    assert {"impressions", "clicks", "ctr", "spend_usd", "funnel", "outcome", "secondary"} <= set(d0)
    assert set(d0["outcome"]) >= {"status", "count", "report_id"} and set(d0["secondary"]) >= {"status", "numerator"}
    assert d0["ctr"] == round(d0["clicks"] / d0["impressions"], 4)
    # filters
    one = reg01.call("query_performance", {"ad_id": "ad_12"})["data"]["pairs"]
    assert one and all(p["ad_id"] == "ad_12" for p in one)


def test_secondary_report_after_cutoff_never_usable_case_01(store, requests_, reg01):
    req = requests_["case_01"]
    b = store.case_bundle("case_01")
    future = {r.report_id for r in b.secondary_reports + b.outcome_reports if r.reported_on > req.as_of}
    assert "secondary-report_05" in future
    results = [reg01.call(n, a) for n, a in [("query_performance", {}), ("get_ab_test", {"comparison_id": "ab-test_01"}),
                                              ("get_ad_limits", {}), ("list_comparisons", {})]]
    for res in results:
        assert not (ids_in(res) & future), res["tool"]
        assert not (set(res["source_ids"]) & future)


def test_ad_limits(reg01):
    r = reg01.call("get_ad_limits")
    lim = r["data"]["limits"]
    assert len(lim) == 1 and lim[0]["effective"]["limit_id"] == "ad-limit_01"
    assert lim[0]["effective"]["cap_usd"] == 55.0 and lim[0]["effective"]["parsed"]["template"]
    assert "ad-limit_01" in r["source_ids"]
    assert reg01.call("get_ad_limits", {"scope_id": lim[0]["scope_id"], "ad_id": lim[0]["ad_id"]})["data"]["limits"] == lim
    assert reg01.call("get_ad_limits", {"ad_id": "ad_13"})["data"]["limits"] == []


def test_comparisons(reg01):
    lst = reg01.call("list_comparisons")["data"]["comparisons"]
    assert [c["comparison_id"] for c in lst] == ["ab-test_01"] and lst[0]["analyzable"]
    ab = reg01.call("get_ab_test", {"comparison_id": "ab-test_01"})
    assert ab["ok"]
    d = ab["data"]
    assert d["isolated"] is True and d["winner_arm"] == "arm_02" and len(d["arms"]) == 2
    assert d["arms"][0]["metrics"]["primary"]["name"] == "cost_per_outcome"
    assert d["arms"][0]["source_text"]["assignment_method"]
    assert "ab-test_01" in ab["source_ids"] and any(s.startswith("delivery_") for s in ab["source_ids"])


def test_inspect_creative(store, reg01):
    r = reg01.call("inspect_creative", {"ad_id": "ad_12"})
    d = r["data"]
    assert r["ok"] and d["ad_copy"] and d["cta"] == "Install Now" and d["description"] is None and "issue #25" in d["note"]
    assert d["media"]["type"] == "text_only" and r["source_ids"] == ["ad_12"]
    # a video ad of the campaign, with timestamps
    video = next(a for a in store.ads("campaign_03") if a.media_path.endswith(".mp4"))
    v = reg01.call("inspect_creative", {"ad_id": video.ad_id, "timestamps": [0, 1500]})["data"]
    assert v["media"]["type"] == "video" and v["media"]["available"] and v["media"]["size_bytes"] > 0
    assert v["requested_timestamps"] == [0, 1500] and v["media"]["path"] == video.media_path
    img = next((a for a in store.ads("campaign_03") if a.media_path.lower().endswith((".jpg", ".png", ".jpeg", ".webp"))), None)
    if img:
        r = reg01.call("inspect_creative", {"ad_id": img.ad_id, "timestamps": [10]})
        assert r["data"]["media"]["type"] == "image" and "ignored" in r["data"]["note"]


def test_video_segments_and_peer_delivery(store, requests_):
    reg = ToolRegistry.for_case(store, requests_["case_127"])
    r = reg.call("get_video_segments", {"delivery_id": "delivery_2019"})
    assert r["ok"] and r["data"]["segments"] and not r["data"]["peer"]
    s0 = r["data"]["segments"][0]
    assert s0["retention"] == round(s0["playbacks_at_end"] / s0["playbacks_at_start"], 4)
    assert "video-segment_534" in r["source_ids"]
    reg1 = ToolRegistry.for_case(store, requests_["case_01"])
    p = reg1.call("get_peer_delivery", {"delivery_id": "delivery_725"})
    assert p["ok"] and p["data"]["peer"] is True and p["data"]["delivery"]["outcome"]["status"] == "confirmed"
    assert p["data"]["ad"]["ad_id"] == "ad_17" and "delivery_725" in p["source_ids"]
    # a case delivery is not a peer delivery
    bad = reg1.call("get_peer_delivery", {"delivery_id": "delivery_01"})
    assert not bad["ok"] and bad["error"]["code"] == "out_of_scope"
    # peers can have video segments too (flag only)
    assert reg1.call("get_video_segments", {"delivery_id": "delivery_725"})["data"]["peer"] is True


# ---------------------------------------------------------------- errors and refusals
def test_structured_errors_never_raise(reg01):
    for name, args, code in [
        ("nope", {}, "unknown_tool"),
        ("query_performance", {"as_of": "2030-01-01"}, "invalid_args"),
        ("query_performance", {"case_id": "case_02"}, "invalid_args"),
        ("query_performance", {"scope_id": 5}, "invalid_args"),
        ("get_ab_test", {}, "invalid_args"),
        ("inspect_creative", {"ad_id": "ad_12", "timestamps": ["x"]}, "invalid_args"),
        ("inspect_creative", {"ad_id": "ad_12", "timestamps": [-1]}, "invalid_args"),
        ("get_request", {"x": 1}, "invalid_args"),
        ("get_ab_test", {"comparison_id": "ab-test_9999"}, "not_found"),
        ("get_video_segments", {"delivery_id": "delivery_99999"}, "not_found"),
        ("query_performance", {"scope_id": "scope_999999"}, "not_found"),
    ]:
        res = reg01.call(name, args)
        assert res["ok"] is False and res["error"]["code"] == code, (name, args, res)
        assert res["source_ids"] == [] and res["as_of"] == "2026-06-05"
        json.dumps(res)
    assert reg01.call("get_request", None)["ok"]
    assert reg01.call("get_request", ["x"])["error"]["code"] == "invalid_args"  # type: ignore[arg-type]
    assert "as_of" in reg01.call("get_brief", {"as_of": "x"})["error"]["message"]


def test_handler_exception_becomes_internal_error(store, requests_, monkeypatch):
    from campaign_agent.agent import tools

    def boom(ctx, args):
        raise RuntimeError("kaboom")

    reg = ToolRegistry(ToolContext(store, requests_["case_01"]),
                       tools=[tools.ToolSpec("get_request", "d", tools._obj(), boom)])
    res = reg.call("get_request")
    assert res["ok"] is False and res["error"]["code"] == "internal_error" and "kaboom" in res["error"]["message"]


def test_cross_case_refusal(store, requests_, reg01):
    other = requests_["case_02"]
    o_scope = store.scopes("case_02")[0].scope_id
    o_delivery = store.deliveries("case_02")[0]
    assert other.campaign_id != "campaign_03"
    o_cmp = "ab-test_127"
    assert o_cmp in {r.comparison_id for r in store.case_bundle("case_127").ab_tests}
    other_ad = store.ads(other.campaign_id)[0]
    for name, args in [
        ("query_performance", {"scope_id": o_scope}),
        ("get_ad_limits", {"scope_id": o_scope}),
        ("query_performance", {"ad_id": other_ad.ad_id}),
        ("get_ad_limits", {"ad_id": other_ad.ad_id}),
        ("inspect_creative", {"ad_id": other_ad.ad_id}),
        ("get_video_segments", {"delivery_id": o_delivery.delivery_id}),
        ("get_peer_delivery", {"delivery_id": o_delivery.delivery_id}),
        ("get_ab_test", {"comparison_id": o_cmp}),
    ]:
        res = reg01.call(name, args)
        assert not res["ok"] and res["error"]["code"] == "out_of_scope", (name, args, res)
        assert res["source_ids"] == []
    # a peer delivery of a different campaign is refused as well
    other_peer = next(d for c in {r.campaign_id for r in requests_.values()} - {"campaign_03"}
                      for d in store.peer_deliveries(c))
    assert reg01.call("get_peer_delivery", {"delivery_id": other_peer.delivery_id})["error"]["code"] == "out_of_scope"


def test_peer_delivery_after_cutoff_is_unavailable(store, requests_):
    for req in requests_.values():
        late = [d for d in store.peer_deliveries(req.campaign_id) if d.delivery_date > req.as_of]
        if late:
            reg = ToolRegistry.for_case(store, req)
            res = reg.call("get_peer_delivery", {"delivery_id": late[0].delivery_id})
            assert res["error"]["code"] == "not_available_at_as_of"
            assert late[0].delivery_id not in {p["delivery_id"] for p in reg.call("list_scopes")["data"]["peer_deliveries"]}
            return
    pytest.fail("no peer delivery after a cutoff in the data")


def test_calls_are_traced(store, requests_):
    tr = Tracer("case_01")
    reg = ToolRegistry.for_case(store, requests_["case_01"], tr)
    reg.call("get_request")
    reg.call("get_ab_test", {"comparison_id": "ab-test_01"})
    reg.call("nope", {})
    ev = tr.events
    assert [e["event"] for e in ev] == ["tool_call"] * 3
    assert [e["name"] for e in ev] == ["get_request", "get_ab_test", "nope"]
    assert [e["ok"] for e in ev] == [True, True, False]
    assert ev[1]["args"] == {"comparison_id": "ab-test_01"} and "ab-test_01" in ev[1]["source_ids"]
    assert all(e["latency_ms"] >= 0 and len(e["result_summary"]) <= 300 for e in ev)
    assert ev[2]["error"]["code"] == "unknown_tool"


# ---------------------------------------------------------------- as_of leakage
def future_ids(store, req) -> set[str]:
    """Ids of every record linked to the case that is dated / reported / effective after ``as_of``."""
    b, a = store.case_bundle(req.case_id), req.as_of
    out = {d.delivery_id for d in b.deliveries if d.delivery_date > a}
    out |= {r.report_id for r in (*b.outcome_reports, *b.secondary_reports) if r.reported_on > a}
    out |= {s.segment_report_id for s in b.video_segments if s.reported_on > a}
    out |= {r.limit_id for r in b.ad_limits if r.reported_on > a or r.effective_on > a}
    out |= {r.comparison_id for r in b.ab_tests if r.reported_on > a}
    out |= {d.delivery_id for d in store.peer_deliveries(req.campaign_id) if d.delivery_date > a}
    return out


def record_problem(store, sid, as_of) -> str | None:
    if sid.startswith("campaign_"):  # the brief's id; undated
        return None
    rec = store.get_record(sid)
    if rec is None:
        return f"{sid}: unknown record"
    rows = rec if isinstance(rec, list) else [rec]
    for r in rows:
        for attr in ("delivery_date", "reported_on", "effective_on"):
            v = getattr(r, attr, None)
            if v is not None and v > as_of:
                return f"{sid}: {attr}={v} > as_of={as_of}"
    return None


def sweep(store, req) -> list[dict]:
    """Call every tool over everything addressable in the case (including post-cutoff records)."""
    reg = ToolRegistry.for_case(store, req)
    ctx = reg.ctx
    out = [reg.call(n) for n in ("get_request", "get_brief", "list_scopes", "query_performance", "get_ad_limits",
                                 "list_comparisons")]
    for sid in ctx.scopes:
        out += [reg.call("query_performance", {"scope_id": sid}), reg.call("get_ad_limits", {"scope_id": sid})]
    for ad_id in ctx.campaign_ads:
        out += [reg.call("query_performance", {"ad_id": ad_id}), reg.call("get_ad_limits", {"ad_id": ad_id}),
                reg.call("inspect_creative", {"ad_id": ad_id})]
    for cid in ctx.case_comparison_ids:
        out.append(reg.call("get_ab_test", {"comparison_id": cid}))
    for d in ctx.bundle.deliveries:
        out.append(reg.call("get_video_segments", {"delivery_id": d.delivery_id}))
    for did in ctx.peer_deliveries:
        out += [reg.call("get_peer_delivery", {"delivery_id": did}), reg.call("get_video_segments", {"delivery_id": did})]
    return out


def check_case_no_leak(store, req) -> int:
    fut = future_ids(store, req)
    n = 0
    for res in sweep(store, req):
        json.dumps(res)
        assert res["as_of"] == req.as_of
        for sid in res["source_ids"]:
            assert sid not in fut, (req.case_id, res["tool"], sid)
            assert record_problem(store, sid, req.as_of) is None, (req.case_id, res["tool"], record_problem(store, sid, req.as_of))
        if res["ok"]:  # usable results must not mention any later record anywhere (errors only echo the caller's id)
            leaked = ids_in(res) & fut
            assert not leaked, (req.case_id, res["tool"], sorted(leaked)[:5])
            for sid in ids_in(res):
                assert record_problem(store, sid, req.as_of) is None, (req.case_id, res["tool"], sid)
        n += 1
    return n


def test_no_leakage_all_requests(store, requests_):
    """Every request (537): no tool result contains a record dated/reported/effective after its as_of."""
    total = with_future = 0
    for req in requests_.values():
        with_future += bool(future_ids(store, req))
        total += check_case_no_leak(store, req)
    assert total > 537 * 8
    assert with_future > 50  # the check is not vacuous: many cases do have post-cutoff records


def test_restatement_after_cutoff_not_used_case_247(store, requests_):
    req = requests_["case_247"]
    assert req.as_of == "2026-08-27"
    late = next(r for r in store.outcome_reports(["delivery_1000"]) if r.report_id == "outcome-report_2059")
    assert late.reported_on == "2026-08-28" and "Signed review" in late.measurement_definition
    reg = ToolRegistry.for_case(store, req)
    res = reg.call("query_performance")
    assert "outcome-report_2059" not in json.dumps(res)
    d = next(d for p in res["data"]["pairs"] for d in p["deliveries"] if d["delivery_id"] == "delivery_1000")
    assert d["outcome"]["report_id"] == "outcome-report_2056" and d["outcome"]["count"] == 140
    assert d["outcome"]["definition"] == "plain"
    for tool in sweep(store, req):
        assert "outcome-report_2059" not in json.dumps(tool["data"] if tool["ok"] else tool["source_ids"])


def test_future_ad_limit_rows_are_anonymous_and_unusable(store, requests_):
    """Reported-but-not-yet-effective limit rows appear only as `scheduled` (no id, usable false)."""
    seen = 0
    for req in requests_.values():
        b = store.case_bundle(req.case_id)
        if not any(r.reported_on <= req.as_of < r.effective_on for r in b.ad_limits):
            continue
        reg = ToolRegistry.for_case(store, req)
        res = reg.call("get_ad_limits")
        sched = [s for e in res["data"]["limits"] for s in e["scheduled"]]
        assert sched and all(s["usable"] is False and "limit_id" not in s for s in sched)
        seen += 1
        if seen >= 3:
            break
    assert seen
