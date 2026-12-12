"""Per-case traces (#27): file schema/order, no secrets, evaluator integration, usage ledger, CLI flags."""

import json
import re

import pytest

from campaign_agent import cli
from campaign_agent.agent.trace import (
    EVENT_TYPES,
    MAX_SUMMARY_CHARS,
    Tracer,
    code_version,
    read_trace,
    scrub,
    validate_trace_events,
)
from campaign_agent.agent.usage import UsageLedger, load_ledger
from campaign_agent.data import DataStore, load_requests
from campaign_agent.paths import SAMPLE_REQUESTS_PATH
from campaign_agent.pipeline import PipelineHooks, build_plan, run
from evaluation.report import run_evaluation
from evaluation.traces import find_traces, load_trace

CASES = ["case_01", "case_02", "case_16"]
REQUIRED = ["run_start", "request", "tool_call", "stage", "validation", "final_row", "run_end"]
SECRET_RE = re.compile(r"sk-[A-Za-z0-9]{8,}|api[_-]?key|secret[_-]?key|bearer\s+\S{8,}|password\s*[:=]|token\s*=|"
                       r"authorization|-----BEGIN", re.I)


@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    """One real CLI-equivalent run over a few sample cases with traces."""
    d = tmp_path_factory.mktemp("run")
    out, tr = d / "output.csv", d / "traces"
    summary = run(SAMPLE_REQUESTS_PATH, out, case_ids=CASES, traces_dir=tr)
    assert summary.ok and summary.traces_written == len(CASES)
    return out, tr


def test_trace_file_per_case_with_required_events_in_order(traced):
    _, tr = traced
    assert sorted(p.name for p in tr.glob("*.jsonl")) == sorted(f"{c}.jsonl" for c in CASES)
    for c in CASES:
        ev = read_trace(tr / f"{c}.jsonl")
        assert validate_trace_events(ev, c) == []
        kinds = [e["event"] for e in ev]
        assert set(kinds) <= set(EVENT_TYPES)
        for k in REQUIRED:
            assert k in kinds, (c, k)
        assert kinds[0] == "run_start" and kinds[-1] == "run_end"
        first = {k: kinds.index(k) for k in REQUIRED}
        assert first["run_start"] < first["request"] < first["tool_call"] < first["stage"] < first["final_row"] < first["run_end"]
        assert kinds.count("final_row") == 1 and kinds.count("run_start") == 1
        start, end = ev[0], ev[-1]
        assert start["mode"] == "deterministic" and start["code_version"] and start["as_of"]
        assert end["status"] == "ok" and end["duration_ms"] >= 0
        assert ev[1]["request"]["case_id"] == c and "question" in ev[1]["request"]
        names = [e["name"] for e in ev if e["event"] == "tool_call"]
        assert names[:3] == ["get_request", "get_brief", "list_scopes"]
        assert {"query_performance", "get_ad_limits", "list_comparisons"} <= set(names)
        stages = [e["name"] for e in ev if e["event"] == "stage"]
        assert stages[:3] == ["constraints", "plan", "metrics"] and "rationale" in stages
        vals = {e["name"]: e for e in ev if e["event"] == "validation"}
        assert {"evidence_refs", "tool_crosscheck", "output_contract"} <= set(vals)
        assert all(v["ok"] for v in vals.values()), vals  # the tool layer agrees with the engine
        # timestamps / seq are sane
        assert [e["seq"] for e in ev] == list(range(len(ev)))
        assert all(e["case_id"] == c for e in ev)


def test_case_01_trace_content(traced):
    out, tr = traced
    ev = read_trace(tr / "case_01.jsonl")
    calls = {e["name"]: e for e in ev if e["event"] == "tool_call"}
    assert "ab-test_01" in calls["get_ab_test"]["source_ids"]
    assert any(e["name"] == "inspect_creative" for e in ev if e["event"] == "tool_call")
    assert "secondary-report_05" not in json.dumps([e for e in ev if e["event"] == "tool_call"])
    final = next(e for e in ev if e["event"] == "final_row")["row"]
    import csv
    row = next(r for r in csv.DictReader(out.open(encoding="utf-8")) if r["case_id"] == "case_01")
    assert final["case_id"] == "case_01" and final["rationale"] == row["rationale"]
    assert json.loads(row["allocations_json"]) == final["allocations"]
    assert json.loads(row["evidence_refs_json"]) == final["evidence_refs"]


def test_tool_call_events_are_small(traced):
    _, tr = traced
    for c in CASES:
        for e in read_trace(tr / f"{c}.jsonl"):
            if e["event"] == "tool_call":
                assert len(e["result_summary"]) <= MAX_SUMMARY_CHARS and len(e["source_ids"]) <= 40
                assert e["source_ids_total"] >= len(e["source_ids"]) and e["latency_ms"] >= 0
                assert "data" not in e  # summaries, never full payloads


def test_no_secrets_in_traces(traced):
    _, tr = traced
    for p in tr.glob("*.jsonl"):
        text = p.read_text(encoding="utf-8")
        assert not SECRET_RE.search(text), p.name
        assert "environ" not in text and "headers" not in text.lower()
        for e in (json.loads(l) for l in text.splitlines()):
            if e["event"] == "model_call":
                assert set(e) >= {"provider", "model", "input_tokens", "output_tokens", "latency_ms", "cache_hit", "purpose"}


def test_scrub_redacts_secrets_but_keeps_token_counters():
    obj = {"api_key": "abc", "Authorization": "Bearer abcdefghijklmnop", "input_tokens": 5, "output_tokens": 7,
           "nested": {"token": "t", "access_token": "u", "password": "p", "ok": "sk-abcdefghijkl and text"},
           "cookie": "c"}
    s = scrub(obj)
    assert s["input_tokens"] == 5 and s["output_tokens"] == 7
    assert s["api_key"] == s["Authorization"] == s["cookie"] == "[redacted]"
    assert s["nested"]["token"] == s["nested"]["access_token"] == s["nested"]["password"] == "[redacted]"
    assert "sk-" not in s["nested"]["ok"] and "text" in s["nested"]["ok"]
    assert len(scrub("x" * 5000)) <= 400 and scrub(float("nan")) is None


def test_tracer_roundtrip_and_model_call(tmp_path):
    t = Tracer("case_99", tmp_path / "t")
    t.run_start("2026-01-01", "llm")
    t.request({"case_id": "case_99", "question": "q" * 1000})
    t.tool_call("get_request", {"a": 1}, "x" * 1000, [f"delivery_{i}" for i in range(100)], 1.23456, ok=True)
    t.model_call("acme", "m1", 100, 20, 55.5, cache_hit=True, purpose="rationale")
    t.stage("plan", {"n": 1}, 2.0)
    t.validation("evidence_refs", ["p1", "p2"])
    assert t.close() == tmp_path / "t" / "case_99.jsonl"
    ev = read_trace(tmp_path / "t" / "case_99.jsonl")
    assert [e["event"] for e in ev] == ["run_start", "request", "tool_call", "model_call", "stage", "validation", "run_end"]
    assert ev[0]["mode"] == "llm" and len(ev[1]["request"]["question"]) == 1000  # request is stored whole
    assert len(ev[2]["result_summary"]) == MAX_SUMMARY_CHARS and ev[2]["source_ids_total"] == 100 and len(ev[2]["source_ids"]) == 40
    assert ev[3]["cache_hit"] is True and ev[3]["input_tokens"] == 100
    assert ev[5]["ok"] is False and ev[5]["problem_count"] == 2
    assert ev[-1]["status"] == "incomplete"  # closed without run_end/final_row
    with pytest.raises(RuntimeError):
        t.stage("late")
    assert code_version() == "unknown" or re.fullmatch(r"[0-9a-f]{4,40}", code_version())


def test_in_memory_tracer_writes_nothing(tmp_path):
    t = Tracer("case_98")
    t.run_start("2026-01-01")
    assert t.path is None and t.close() is None and t.events[-1]["event"] == "run_end"


def test_validate_trace_events_flags_problems():
    assert validate_trace_events([]) == ["empty trace"]
    bad = [{"event": "stage", "seq": 0, "case_id": "c"}]
    probs = validate_trace_events(bad, "c")
    assert any("run_start" in p for p in probs) and any("run_end" in p for p in probs)


# ---------------------------------------------------------------- evaluator integration
def test_evaluator_trace_check_passes_on_generated_traces(traced):
    out, tr = traced
    found = find_traces(tr)
    assert set(found) == set(CASES)
    t = load_trace(found["case_01"])
    assert t.has_schema and {"get_request", "get_brief", "list_scopes"} <= t.tool_names()
    assert "ab-test_01" in t.source_ids() and t.final_row()["case_id"] == "case_01"
    run_ = run_evaluation(out, SAMPLE_REQUESTS_PATH, tr)
    by_case = {v.case_id: v for v in run_.verdicts}
    for c in CASES:
        res = [r for r in by_case[c].results if r.name == "trace_retrieval"]
        assert len(res) == 1 and res[0].status == "pass", (c, res)


def test_evaluator_trace_check_fails_without_retrieval(tmp_path, traced):
    out, _ = traced
    d = tmp_path / "tr"
    d.mkdir()
    t = Tracer("case_01", d)
    t.run_start("2026-06-05")
    t.stage("plan", {"x": 1})
    t.close()
    run_ = run_evaluation(out, SAMPLE_REQUESTS_PATH, d)
    res = [r for v in run_.verdicts if v.case_id == "case_01" for r in v.results if r.name == "trace_retrieval"]
    assert res and res[0].status != "pass"


# ---------------------------------------------------------------- usage ledger
def test_usage_ledger_aggregates_model_calls():
    ev = [
        {"event": "model_call", "case_id": "case_1", "provider": "a", "model": "m1", "input_tokens": 100,
         "output_tokens": 10, "latency_ms": 5.0, "cache_hit": False, "purpose": "agent_turn"},
        {"event": "model_call", "case_id": "case_1", "provider": "a", "model": "m1", "input_tokens": 50,
         "output_tokens": 5, "latency_ms": 1.0, "cache_hit": True, "purpose": "rationale"},
        {"event": "model_call", "case_id": "case_2", "provider": "b", "model": "m2", "input_tokens": 7,
         "output_tokens": 3, "latency_ms": 2.0, "cache_hit": False, "purpose": "agent_turn"},
        {"event": "stage", "name": "plan"},
        {"event": "tool_call", "name": "get_request"},
    ]
    led = UsageLedger().add_events(ev[:3]).add_events(ev[3:])
    assert led.calls == 3 and led.input_tokens == 157 and led.output_tokens == 18 and led.traces == 2
    m1 = led.by_model[("a", "m1")]
    assert (m1.calls, m1.input_tokens, m1.output_tokens, m1.cache_hits, m1.total_tokens) == (2, 150, 15, 1, 165)
    assert m1.purposes == {"agent_turn": 1, "rationale": 1} and m1.cases == {"case_1"}
    d = led.to_dict()
    assert [m["model"] for m in d["models"]] == ["m1", "m2"] and d["calls"] == 3
    assert UsageLedger().calls == 0 and not UsageLedger().add_event({"event": "stage"})


def test_usage_ledger_loads_from_traces_dir(tmp_path, traced):
    for i, (prov, n) in enumerate([("a", 2), ("b", 1)]):
        t = Tracer(f"case_{90 + i}", tmp_path)
        t.run_start("2026-01-01", "llm")
        for _ in range(n):
            t.model_call(prov, "m", 10, 2, 1.0)
        t.run_end()
        t.close()
    (tmp_path / "case_95.jsonl").write_text("not json\n" + json.dumps(
        {"event": "model_call", "provider": "a", "model": "m", "input_tokens": 1, "output_tokens": 1}) + "\n")
    led = load_ledger(tmp_path)
    assert led.traces == 3 and led.calls == 4 and led.by_model[("a", "m")].input_tokens == 21
    _, tr = traced
    assert load_ledger(tr).calls == 0  # the deterministic run makes no model calls


# ---------------------------------------------------------------- pipeline / CLI
def test_tracing_does_not_change_the_plan():
    reqs = {r.case_id: r for r in load_requests(SAMPLE_REQUESTS_PATH)}
    with DataStore() as store:
        for cid in CASES:
            plain = build_plan(store, reqs[cid])
            traced_ = build_plan(store, reqs[cid], tracer=Tracer(cid))
            assert plain.row == traced_.row


def test_build_plan_with_tracer_does_not_close_it():
    reqs = {r.case_id: r for r in load_requests(SAMPLE_REQUESTS_PATH)}
    tr = Tracer("case_01")
    with DataStore() as store:
        build_plan(store, reqs["case_01"], PipelineHooks(proposed_tests_fn=None), tracer=tr)
    kinds = [e["event"] for e in tr.events]
    assert kinds[0] == "run_start" and "final_row" not in kinds and "run_end" not in kinds


def test_failed_case_gets_an_error_trace(tmp_path, monkeypatch):
    from campaign_agent import pipeline

    def boom(*a, **k):
        raise RuntimeError("planner exploded")

    monkeypatch.setattr(pipeline.al, "plan_case", boom)
    with pytest.raises(RuntimeError):
        run(SAMPLE_REQUESTS_PATH, tmp_path / "o.csv", case_ids=["case_01"], traces_dir=tmp_path / "tr")
    ev = read_trace(tmp_path / "tr" / "case_01.jsonl")
    assert ev[-1]["event"] == "run_end" and ev[-1]["status"] == "error" and "planner exploded" in ev[-1]["error"]


def test_cli_traces_flags(tmp_path, capsys):
    base = ["--no-llm", "--requests", str(SAMPLE_REQUESTS_PATH), "--cases", "case_01,case_02"]
    assert cli.main(base + ["--out", str(tmp_path / "a.csv"), "--traces", str(tmp_path / "tr")]) == 0
    assert "traces: 2 written" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "tr").iterdir()) == ["case_01.jsonl", "case_02.jsonl"]
    assert cli.main(base + ["--out", str(tmp_path / "b.csv"), "--traces", str(tmp_path / "tr2"), "--no-traces"]) == 0
    assert not (tmp_path / "tr2").exists()
    args = cli.build_parser().parse_args([])
    assert args.traces.name == "traces" and args.traces.parent.name == "code" and args.no_traces is False
