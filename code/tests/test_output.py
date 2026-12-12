import csv
import math

import pytest

from campaign_agent.io.output import (
    HEADER,
    PlanRow,
    ValidationError,
    validate_output,
    validate_output_or_raise,
    write_output,
)
from campaign_agent.paths import DATASET_DIR, SAMPLE_REQUESTS_PATH

SAMPLE_OUT = DATASET_DIR / "sample_output.csv"


@pytest.fixture
def reqs(tmp_path):
    p = tmp_path / "req.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case_id", "budget_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct"])
        w.writerow(["case_2", "100", "uninstall", "<=", "10"])
        w.writerow(["case_1", "50", "uninstall", "<=", "10"])
    return p


def metric(status="confirmed", value=4, meets=True):
    return {
        "ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"},
        "primary": {"name": "cpo", "value": 9, "unit": "USD", "status": "confirmed"},
        "secondary": {"name": "uninstall", "value": value, "unit": "percent", "status": status,
                      "operator": "<=", "limit": 10, "meets_limit": meets},
    }


def row(cid="case_1", budget=50, **kw):
    d = dict(
        case_id=cid,
        allocations=[{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 35}],
        unallocated_budget_usd=budget - 35,
        decision_metrics=[metric()],
        creative_recommendations=[{"ad_variant_id": None, "element": "x", "proposed_change": "y"}],
        comparisons=[
            {"status": "analyzed", "comparison_id": "ab-test_1", "arms": ["a"], "varied": ["v"],
             "held_fixed": ["h"], "finding": "f"},
            {"status": "proposed", "comparison_id": None, "arms": ["a"], "varied": ["v"],
             "held_fixed": ["h"], "decision_rule": "r", "estimated_cost_usd": 5.5,
             "available_for_test_usd": 15, "fits_budget": True},
        ],
        evidence_refs=[{"source_id": "case_1", "detail": "é ok"}],
        rationale="because",
    )
    d.update(kw)
    return PlanRow(**d)


def write(tmp_path, reqs, rows):
    out = tmp_path / "o.csv"
    write_output(rows, out, reqs)
    return out


def test_round_trip_and_ordering(tmp_path, reqs):
    out = write(tmp_path, reqs, [row("case_1", 50), row("case_2", 100)])
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    lines = raw.decode().splitlines()
    assert lines[0] == ",".join(HEADER)
    assert lines[1].startswith("case_2,") and lines[2].startswith("case_1,")  # request order
    assert ",15," in lines[2] and "é" in lines[2]
    assert validate_output(out, reqs) == []
    validate_output_or_raise(out, reqs)


def test_amount_format(tmp_path, reqs):
    out = write(tmp_path, reqs, [row("case_1", 50, allocations=[
        {"ad_variant_id": "a", "scope": {"scope_id": "s"}, "allocation_usd": 49.995}],
        unallocated_budget_usd=0.0049999), row("case_2", 100)])
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[1]["unallocated_budget_usd"] == "0"


def test_rejects_nan(tmp_path, reqs):
    with pytest.raises(ValueError):
        write(tmp_path, reqs, [row(unallocated_budget_usd=math.nan)])
    with pytest.raises(ValueError):
        write(tmp_path, reqs, [row(decision_metrics=[metric(value=math.inf)])])
    assert not list(tmp_path.glob("o.csv*"))


def test_sample_output_valid():
    assert validate_output(SAMPLE_OUT, SAMPLE_REQUESTS_PATH) == []


def good(tmp_path, reqs):
    return write(tmp_path, reqs, [row("case_1", 50), row("case_2", 100, unallocated_budget_usd=65)])


def probs(out, reqs):
    return validate_output(out, reqs)


def test_bad_header(tmp_path, reqs):
    out = good(tmp_path, reqs)
    out.write_text(out.read_text().replace("rationale", "reason", 1), newline="")
    assert any("header" in p for p in probs(out, reqs))


def test_missing_extra_dup(tmp_path, reqs):
    out = write(tmp_path, reqs, [row("case_1"), row("case_1"), row("case_9")])
    p = "\n".join(probs(out, reqs))
    assert "duplicate case_id case_1" in p and "unexpected case_id case_9" in p and "missing case_id case_2" in p


def test_crlf_and_bom(tmp_path, reqs):
    out = good(tmp_path, reqs)
    b = out.read_bytes()
    out.write_bytes(b"\xef\xbb\xbf" + b.replace(b"\n", b"\r\n"))
    p = "\n".join(probs(out, reqs))
    assert "BOM" in p and "CR" in p


def test_non_list_cell(tmp_path, reqs):
    out = write(tmp_path, reqs, [row("case_1", allocations={"a": 1}), row("case_2", 100, unallocated_budget_usd=65)])
    assert any("array of objects" in p for p in probs(out, reqs))


def test_sum_mismatch(tmp_path, reqs):
    out = write(tmp_path, reqs, [row("case_1", unallocated_budget_usd=10), row("case_2", 100, unallocated_budget_usd=65)])
    assert any("!= budget" in p for p in probs(out, reqs))
    with pytest.raises(ValidationError):
        validate_output_or_raise(out, reqs)


def test_pending_with_value(tmp_path, reqs):
    out = write(tmp_path, reqs, [row("case_1", decision_metrics=[metric("pending", 4, None)]),
                                 row("case_2", 100, unallocated_budget_usd=65)])
    assert any("requires value null" in p for p in probs(out, reqs))
    out = write(tmp_path, reqs, [row("case_1", decision_metrics=[metric("pending", None, True)]),
                                 row("case_2", 100, unallocated_budget_usd=65)])
    assert any("meets_limit null" in p for p in probs(out, reqs))


def test_misc_failures(tmp_path, reqs):
    bad = row("case_1", comparisons=[{"status": "proposed", "comparison_id": "x", "arms": [], "varied": [],
                                      "held_fixed": []}],
              evidence_refs=[{"source_id": "zzz_1", "detail": "sk-abcdefgh12345"}], rationale="")
    out = write(tmp_path, reqs, [bad, row("case_2", 100, unallocated_budget_usd=65)])
    p = "\n".join(probs(out, reqs))
    for s in ("comparison_id null", "decision_rule", "source_id", "credential", "rationale"):
        assert s in p
