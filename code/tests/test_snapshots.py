"""Tests for as_of-aware snapshot selection (issue #6)."""

import pytest

from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.data.models import Delivery, OutcomeReport, SecondaryReport
from campaign_agent.engine.snapshots import (
    CONFIRMED,
    PARTIAL_WINDOW,
    PENDING,
    UNAVAILABLE,
    DefinitionKind,
    classify_definition,
    select_case_snapshots,
    select_outcome,
    select_secondary,
    split_deliveries,
)

EV = "evt"
SIGNED = "Signed review replacing the cumulative snapshot. Exclusions include duplicate order."


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


def orep(rid, count, on, definition=None, settles=None, stage="outcome", event=EV, did="d1"):
    return OutcomeReport(rid, did, event, stage, count, on, settles, definition)


def srep(rid, num, on, den=10, settles=None, metric="m", did="d1"):
    return SecondaryReport(rid, did, metric, num, den, 7, on, settles)


# ---- definition classification ------------------------------------------------
@pytest.mark.parametrize(
    "text,kind,flag",
    [
        (None, DefinitionKind.PLAIN, None),
        (SIGNED, DefinitionKind.SIGNED_RESTATEMENT, None),
        ("Signed return reconciliation. Seven of the 90 originally credited orders were returned.",
         DefinitionKind.SIGNED_RESTATEMENT, None),
        ("Operational dashboard export. Rolling 14-day request submissions at refresh time.",
         DefinitionKind.DASHBOARD, "non_authoritative"),
        ("Dashboard placeholder. The signed qualifying outcome report controls the decision.",
         DefinitionKind.DASHBOARD, "non_authoritative"),
        ("Session denominator for this dashboard. The final day is incomplete.",
         DefinitionKind.DASHBOARD, "partial_window"),
        ("Engaged sessions. The final day is a partial export. Reporting window 2026-01-01 through 2026-01-07.",
         DefinitionKind.PLAIN, "partial_window"),
        ("Planning deck labels this result as ad_12 across two delivery records. This is a planning attribution.",
         DefinitionKind.PLANNING_ATTRIBUTION, "non_authoritative"),
        ("Provisional browser-session completions. Previews may appear more than once.",
         DefinitionKind.PROVISIONAL, "non_authoritative"),
        ("Qualification review still open for this cohort.", DefinitionKind.PENDING_REVIEW, None),
        ("Final unique qualifying outcomes after reconciliation.", DefinitionKind.FINAL, None),
        ("Final attributed outcome for the randomized placement pilot.", DefinitionKind.FINAL, None),
        ("Counts paid orders with a fulfilled pickup record. The cancellation review covers the full paid pickup cohort.",
         DefinitionKind.PLAIN, "cohort_review_note"),
    ],
)
def test_classify_definition(text, kind, flag):
    k, flags = classify_definition(text)
    assert k is kind
    if flag:
        assert flag in flags


# ---- primary outcome selection (synthetic) -----------------------------------
def test_future_rows_excluded_and_latest_visible_wins():
    rows = [orep("a", 10, "2026-01-01"), orep("b", 12, "2026-01-05"), orep("c", 99, "2026-01-09")]
    s = select_outcome(rows, "d1", EV, "2026-01-06")
    assert (s.value, s.status, s.report_id) == (12, CONFIRMED, "b")
    assert s.superseded_report_ids == ("a",)
    assert s.future_report_ids == ("c",)


def test_no_visible_report_is_unavailable():
    s = select_outcome([orep("a", 10, "2026-02-01")], "d1", EV, "2026-01-31")
    assert (s.value, s.status, s.report_id) == (None, UNAVAILABLE, None)
    assert s.future_report_ids == ("a",)


def test_null_pending_vs_measured_zero():
    pend = select_outcome([orep("a", None, "2026-01-01", settles="2026-01-04")], "d1", EV, "2026-01-02")
    assert (pend.value, pend.status, pend.settles_on) == (None, PENDING, "2026-01-04")
    zero = select_outcome([orep("a", 0, "2026-01-01")], "d1", EV, "2026-01-02")
    assert (zero.value, zero.status) == (0, CONFIRMED)


def test_pending_then_final_depends_on_cutoff():
    rows = [orep("p", None, "2026-03-21", "Qualification review still open for this cohort.", "2026-03-23"),
            orep("f", 20, "2026-03-24", "Final unique qualifying outcomes after reconciliation.")]
    assert select_outcome(rows, "d1", EV, "2026-03-23").status == PENDING
    s = select_outcome(rows, "d1", EV, "2026-03-24")
    assert (s.value, s.status, s.report_id) == (20, CONFIRMED, "f")


def test_overdue_pending_is_flagged_not_confirmed():
    s = select_outcome([orep("p", None, "2026-03-21", settles="2026-03-23")], "d1", EV, "2026-03-25")
    assert s.status == PENDING and "overdue_settlement" in s.flags


def test_signed_restatement_beats_cumulative_when_both_visible():
    rows = [orep("a", 140, "2026-08-20"), orep("b", 70, "2026-08-28", SIGNED)]
    s = select_outcome(rows, "d1", EV, "2026-08-30")
    assert (s.value, s.report_id) == (70, "b")
    assert s.superseded_report_ids == ("a",) and "signed_restatement_used" in s.flags
    # restatement preferred even if a plain row is dated later
    rows.append(orep("c", 150, "2026-08-29"))
    assert select_outcome(rows, "d1", EV, "2026-08-30").value == 70


def test_restatement_after_cutoff_is_ignored():
    rows = [orep("a", 140, "2026-08-20"), orep("b", 70, "2026-08-28", SIGNED)]
    s = select_outcome(rows, "d1", EV, "2026-08-27")
    assert (s.value, s.report_id) == (140, "a")
    assert s.future_report_ids == ("b",)


def test_dashboard_newer_than_signed_is_ignored():
    dash = "Operational dashboard export. Rolling 14-day request submissions at refresh time."
    rows = [orep("a", 23, "2026-01-26", "Signed seven-day reconciliation. One eligible kit request per household."),
            orep("d", 27, "2026-01-29", dash)]
    s = select_outcome(rows, "d1", EV, "2026-01-29")
    assert (s.value, s.report_id) == (23, "a")
    assert s.ignored_report_ids == ("d",) and "non_authoritative_report_ignored" in s.flags
    # only a dashboard row visible -> unavailable rather than trusting it
    only = select_outcome([rows[1]], "d1", EV, "2026-01-29")
    assert only.status == UNAVAILABLE and only.ignored_report_ids == ("d",)


def test_only_success_event_outcome_stage_counts():
    rows = [orep("f", 500, "2026-01-02", stage="funnel", event=EV),
            orep("o", 5, "2026-01-01", event="other"),
            orep("ok", 7, "2026-01-01")]
    assert select_outcome(rows, "d1", EV, "2026-01-10").value == 7
    assert select_outcome(rows, "d1", EV, "2026-01-10", stage="funnel").value == 500


def test_partial_window_only_from_definition():
    rows = [orep("a", 30, "2026-01-02", "Engaged sessions. The final day is a partial export.", stage="funnel")]
    assert select_outcome(rows, "d1", EV, "2026-01-05", stage="funnel").status == PARTIAL_WINDOW
    assert select_outcome([orep("b", 30, "2026-01-02")], "d1", EV, "2026-01-05").status == CONFIRMED


# ---- secondary selection ----------------------------------------------------------
def test_secondary_pending_then_settled():
    rows = [srep("a", None, "2026-06-05", 28, "2026-06-08"), srep("b", 0, "2026-06-08", 28)]
    s = select_secondary(rows, "d1", "m", "2026-06-05")
    assert (s.numerator, s.denominator, s.status, s.settles_on) == (None, 28, PENDING, "2026-06-08")
    assert s.future_report_ids == ("b",)
    s2 = select_secondary(rows, "d1", "m", "2026-06-08")
    assert (s2.numerator, s2.denominator, s2.status) == (0, 28, CONFIRMED)  # measured zero stays 0


def test_secondary_later_null_overrides_earlier_value():
    rows = [srep("a", 85, "2026-11-09", 98), srep("b", None, "2026-11-12", 98, "2026-11-18")]
    assert select_secondary(rows, "d1", "m", "2026-11-13").status == PENDING
    assert select_secondary(rows, "d1", "m", "2026-11-10").numerator == 85


def test_secondary_ignores_other_metrics_and_missing():
    rows = [srep("a", 1, "2026-01-01", metric="decoy")]
    assert select_secondary(rows, "d1", "m", "2026-02-01").status == UNAVAILABLE
    assert select_secondary(rows, "d1", "m", "2025-12-01").status == UNAVAILABLE


def test_split_deliveries_by_date():
    d = lambda i, dt: Delivery(i, "s", dt, 1, 1, None, None, 1.0, "ad")  # noqa: E731
    keep, drop = split_deliveries([d("a", "2026-01-01"), d("b", "2026-01-02"), d("c", "2026-01-03")], "2026-01-02")
    assert [x.delivery_id for x in keep] == ["a", "b"] and [x.delivery_id for x in drop] == ["c"]


# ---- real data ------------------------------------------------------------------------
def test_delivery_04_secondary_pending_at_cutoff(store, reqs):
    r = reqs["case_01"]
    assert r.as_of == "2026-06-05"
    s = select_secondary(store.secondary_reports(["delivery_04"]), "delivery_04", r.secondary_metric, r.as_of)
    assert (s.status, s.numerator, s.denominator, s.report_id) == (PENDING, None, 28, "secondary-report_04")
    assert s.future_report_ids == ("secondary-report_05",)
    # once the report arrives (06-08) the measured zero is visible
    s2 = select_secondary(store.secondary_reports(["delivery_04"]), "delivery_04", r.secondary_metric, "2026-06-08")
    assert (s2.status, s2.numerator) == (CONFIRMED, 0)


def test_delivery_1000_restatement(store, reqs):
    # delivery_1000 (case_247, as_of 2026-08-27): signed restatement 70 is dated 2026-08-28,
    # i.e. AFTER the real cutoff, so 140 stands; with a cutoff >= 08-28 the restatement wins.
    r = reqs["case_247"]
    reports = store.outcome_reports(["delivery_1000"])
    at_cutoff = select_outcome(reports, "delivery_1000", r.success_event, r.as_of)
    assert (at_cutoff.value, at_cutoff.report_id) == (140, "outcome-report_2056")
    assert at_cutoff.future_report_ids == ("outcome-report_2059",)
    later = select_outcome(reports, "delivery_1000", r.success_event, "2026-08-28")
    assert (later.value, later.report_id) == (70, "outcome-report_2059")
    assert later.superseded_report_ids == ("outcome-report_2056",)
    assert later.definition_kind is DefinitionKind.SIGNED_RESTATEMENT


def test_case_323_signed_restatement_beats_newer_dashboard(store, reqs):
    r = reqs["case_323"]
    b = store.case_bundle("case_323")
    s = select_outcome(b.outcome_reports, "delivery_1061", r.success_event, r.as_of)
    assert (s.value, s.report_id) == (13, "outcome-report_2200")  # not 27 (dashboard) nor 23 (older signed)
    assert s.ignored_report_ids == ("outcome-report_5211",)


def test_case_164_future_restatement_excluded(store, reqs):
    r = reqs["case_164"]
    b = store.case_bundle("case_164")
    s = select_outcome(b.outcome_reports, "delivery_923", r.success_event, r.as_of)
    assert s.value == 23 and "outcome-report_1882" in s.future_report_ids


def test_funnel_stage_stays_accessible(store, reqs):
    r = reqs["case_01"]
    b = store.case_bundle("case_01")
    snaps = select_case_snapshots(r, b.deliveries, b.outcome_reports, b.secondary_reports)
    assert snaps.funnel, "funnel snapshots expected"
    assert all(ev != r.success_event for (_, ev) in snaps.funnel)
    assert set(snaps.outcomes) == {d.delivery_id for d in b.deliveries}
    assert not snaps.excluded_delivery_ids


def test_no_leakage_in_sample_cases_and_dataset_deliveries(store, reqs):
    """No used/superseded/ignored report is dated after as_of; no delivery post-dates as_of."""
    late_seen = 0
    for cid in [c for c, r in reqs.items() if r.is_sample]:
        r = reqs[cid]
        b = store.case_bundle(cid)
        snaps = select_case_snapshots(r, b.deliveries, b.outcome_reports, b.secondary_reports)
        assert not snaps.excluded_delivery_ids, cid
        by_id = {x.report_id: x for x in (*b.outcome_reports, *b.secondary_reports)}
        for sn in (*snaps.outcomes.values(), *snaps.secondaries.values(), *snaps.funnel.values()):
            for rid in (*sn.used_report_ids, *sn.superseded_report_ids, *getattr(sn, "ignored_report_ids", ())):
                assert by_id[rid].reported_on <= r.as_of, (cid, rid)
            late_seen += len(sn.future_report_ids)
            for rid in sn.future_report_ids:
                assert by_id[rid].reported_on > r.as_of
    assert late_seen > 0  # the samples do contain post-cutoff rows that were excluded
