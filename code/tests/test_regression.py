"""Sample regression (issue #12): the pipeline must keep reproducing the 37 worked plans."""

import json

import pytest

from campaign_agent.io.output import validate_output
from campaign_agent.paths import DEFAULT_REQUESTS_PATH
from campaign_agent.pipeline import run
from evaluation import regress

# Floors for evidence source_id agreement with the samples (current: precision 0.992, recall 0.964).
# Raise them when the evidence builder improves; they must never silently drop.
MIN_EVIDENCE_RECALL = 0.97
# Creative recommendations cite valid ads, deliveries and video segments the samples omit.
MIN_EVIDENCE_PRECISION = 0.98


@pytest.fixture(scope="module")
def report():
    return regress.run_regression()


def test_allocations_and_unallocated_37_of_37(report):
    bad = [f"{c.case_id}: {c.alloc_diff}" for c in report.cases if not c.alloc_ok]
    assert not bad, "\n".join(bad)
    assert report.n == report.alloc_ok == 37


def test_decision_metrics_270_of_270(report):
    bad = [f"{c.case_id}: {d}" for c in report.cases for d in c.metrics_diff]
    assert not bad, "\n".join(bad[:10])
    assert report.metrics_ok == report.metrics_total == 270


def test_comparisons_match_samples(report):
    bad = [f"{c.case_id}: {d}" for c in report.cases for d in (*c.comparison_diff, *c.feasibility_diff)]
    assert not bad, "\n".join(bad)


def test_evidence_agreement_does_not_drop(report, capsys):
    s = report.summary()
    with capsys.disabled():
        print(f"\nevidence precision={s['evidence_precision']:.3f} recall={s['evidence_recall']:.3f} "
              f"({s['evidence_hit']}/{s['evidence_expected']} expected, {s['evidence_got']} cited)")
    assert report.evidence_recall >= MIN_EVIDENCE_RECALL
    assert report.evidence_precision >= MIN_EVIDENCE_PRECISION
    assert s["ref_problem_cases"] == 0


def test_json_report_is_machine_readable(report):
    data = json.loads(json.dumps(report.to_json()))
    assert data["summary"]["pass"] is True
    assert len(data["cases"]) == 37
    assert {"case_id", "alloc_ok", "precision", "recall", "gating_ok"} <= set(data["cases"][0])


def test_cli_exit_status(capsys):
    assert regress.main(["--cases", "case_01,case_02"]) == 0
    out = capsys.readouterr().out
    assert "PASS case_01" in out and "RESULT: PASS" in out
    assert regress.main(["--json", "--cases", "case_03"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["cases"] == 1


def test_regression_fails_on_changed_plan(monkeypatch):
    """A broken allocator must turn the harness red (non-zero exit)."""
    from campaign_agent import pipeline

    real = pipeline.al.plan_case

    def broken(store, request, constraints=None):
        plan, pairs = real(store, request, constraints)
        if plan.allocations:
            plan.allocations.pop()
        return plan, pairs

    monkeypatch.setattr(pipeline.al, "plan_case", broken)
    assert regress.main(["--cases", "case_01"]) == 1


def test_all_500_scored_cases_write_a_valid_file(tmp_path):
    out = tmp_path / "output.csv"
    summary = run(DEFAULT_REQUESTS_PATH, out, strict_refs=True)  # strict: evidence refs must validate
    assert summary.ok, summary.problems[:5]
    assert summary.cases == 500
    assert validate_output(out, DEFAULT_REQUESTS_PATH) == []
    assert summary.seconds < 30
