"""as_of-aware selection of outcome / secondary report snapshots (issue #6).

The raw report tables are *not* cut off at ``Request.as_of``: for the request
cases 54 outcome rows and 71 secondary rows are reported after the cutoff, and
using them would leak the future.  Everything the metrics calculator, allocator
and evidence builder needs goes through this module.

Selection rules
---------------
* Only rows with ``reported_on <= as_of`` are visible.  Rows after the cutoff
  are never used; their ids are kept in ``future_report_ids`` purely so that
  tests / the evaluator can prove they were excluded (never cite them).
* Rows are grouped per ``(delivery_id, event)`` for outcomes and
  ``(delivery_id, metric)`` for secondaries, and the **latest visible** row
  (by ``reported_on``; the schema makes it unique per key) wins.  Earlier rows
  are listed in ``superseded_report_ids``.
* Only ``stage == 'outcome' and event == request.success_event`` is the
  primary count (``select_outcome`` defaults); only
  ``metric == request.secondary_metric`` is the secondary.  Other metrics
  (~30 decoy rows) and ``funnel``-stage rows stay reachable through
  ``select_outcome(..., stage='funnel')`` / ``CaseSnapshots.funnel`` because
  later funnel stages explain funnel-vs-final disagreements.
* ``count`` / ``numerator`` ``NULL`` means *pending* (such rows carry
  ``settles_on``).  It is **not** zero; a measured ``0`` stays ``0``.
* A delivery with no visible row at all is ``unavailable``.
* Deliveries dated after ``as_of`` are excluded (``split_deliveries``); the
  data has none today (0 of 2110) but the guard is cheap.

``measurement_definition`` survey (outcome_reports; request cases only)
-----------------------------------------------------------------------
Distinct families (counts are rows over all 537 request cases) and treatment:

=================================================================  =========================================
Definition family                                                  Treatment (``DefinitionKind`` / flag)
=================================================================  =========================================
NULL / empty (2058 funnel, 1991 outcome)                           ``plain`` - normal cumulative snapshot
"Signed review replacing the cumulative snapshot. Exclusions ..."  ``signed_restatement``: supersedes the
(42), "Signed return reconciliation ..." (1), "...Signed seven-    earlier cumulative value.  A visible
day reconciliation ... Signed review replacing ..." (2)            restatement beats every non-restatement row
                                                                   (when both <= as_of the restatement wins,
                                                                   e.g. 140 -> 70).  A restatement dated after
                                                                   as_of is ignored (the old value stands).
"Signed seven-day reconciliation. One eligible kit request ..."    ``signed_restatement`` (a signed, final
(4; settled cohort reports)                                        record; ranked with signed reviews)
"Operational dashboard export. Rolling 14-day request              ``dashboard`` - NON-authoritative, never
submissions at refresh time ..." (2 outcome-stage rows)            selected as the primary count even though
                                                                   it can be the *newest* row (case_164/323);
                                                                   listed in ``ignored_report_ids``.
"Dashboard placeholder. The signed qualifying outcome report       ``dashboard`` (funnel; 20) - flag only
controls the decision." / "Numerator|Denominator for the old       (never primary: wrong event/stage).
dashboard engagement rate" / "Session denominator for this         The "incomplete final day"/"first six hours"
dashboard. The final day is incomplete." / "Engaged sessions.      ones also carry ``partial_window``.
The final day is a partial export."
"Provisional browser-session completions. Previews and migrated    ``provisional`` (funnel) - non-authoritative.
drafts may appear more than once."
"Planning deck labels this result as ad_NN across two delivery     ``planning_attribution`` (funnel, 34) -
records. This is a planning attribution ..."                       non-authoritative; the delivery row, not
                                                                   the label, says which ad produced it.
"Qualification review still open for this cohort." (60, count      ``pending_review``; count NULL -> status
NULL) / "...Migration reconciliation pending." (2, NULL)           ``pending`` until a later row arrives.
"Final unique qualifying outcomes after reconciliation." (60) /    ``final`` - the settled value; wins by being
"Reconciled unique qualifying sandbox publications ..." (2) /      the latest row after a pending row.
"Final attributed outcome for the randomized placement pilot." (60)
"Counts paid orders with a fulfilled pickup record. ...            ``plain`` + flag ``cohort_review_note``
cancellation review covers the full paid pickup cohort." (1)       (question-specific, see case_513).
Peer / "Brand campaign outcome. ..." / event-description texts     ``plain`` (just describe the event).
"Paid outbound clicks...", "Eligible first delivery attempts ...",
"Attributed new Copilot app installations." (funnel)
=================================================================  =========================================

``partial_window`` status is produced only from evidence: a selected row whose
definition says the window / final day is incomplete or partial.  It is never
derived from ``window_days`` alone.  (No stage='outcome' primary row has such a
definition today; funnel rows do.)

``secondary_reports`` has no definition column; the same latest-visible rule
applies.  A later *null-numerator* row (e.g. a newly opened re-review) makes
the delivery ``pending`` even if an earlier row had a value (case_189).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Iterable, Sequence

from campaign_agent.data.models import (
    Delivery,
    OutcomeReport,
    Request,
    SecondaryReport,
)

CONFIRMED = "confirmed"
PENDING = "pending"
UNAVAILABLE = "unavailable"
PARTIAL_WINDOW = "partial_window"


class DefinitionKind(StrEnum):
    PLAIN = "plain"
    SIGNED_RESTATEMENT = "signed_restatement"
    FINAL = "final"
    PENDING_REVIEW = "pending_review"
    DASHBOARD = "dashboard"  # non-authoritative
    PROVISIONAL = "provisional"  # non-authoritative
    PLANNING_ATTRIBUTION = "planning_attribution"  # non-authoritative


NON_AUTHORITATIVE = frozenset(
    {DefinitionKind.DASHBOARD, DefinitionKind.PROVISIONAL, DefinitionKind.PLANNING_ATTRIBUTION}
)

_PARTIAL_RE = re.compile(
    r"final day is (?:a partial export|incomplete)|only the first .{0,20}hours of the following day|"
    r"partial export|window is incomplete",
    re.I,
)
_SIGNED_RE = re.compile(r"^signed |signed review replacing|signed return reconciliation", re.I)
_DASHBOARD_RE = re.compile(r"\bdashboard\b", re.I)


def classify_definition(text: str | None) -> tuple[DefinitionKind, tuple[str, ...]]:
    """Classify a ``measurement_definition`` into (kind, flags)."""
    t = (text or "").strip()
    flags: list[str] = []
    if not t:
        return DefinitionKind.PLAIN, ()
    if _PARTIAL_RE.search(t):
        flags.append("partial_window")
    low = t.lower()
    if low.startswith("planning deck labels") or "planning attribution" in low:
        kind = DefinitionKind.PLANNING_ATTRIBUTION
    elif low.startswith("provisional"):
        kind = DefinitionKind.PROVISIONAL
    elif _SIGNED_RE.search(t):
        kind = DefinitionKind.SIGNED_RESTATEMENT
    elif _DASHBOARD_RE.search(t):
        kind = DefinitionKind.DASHBOARD
    elif low.startswith("qualification review still open") or "reconciliation pending" in low:
        kind = DefinitionKind.PENDING_REVIEW
    elif low.startswith(("final ", "reconciled ")):
        kind = DefinitionKind.FINAL
    else:
        kind = DefinitionKind.PLAIN
    if "cancellation review covers" in low:
        flags.append("cohort_review_note")
    if kind in NON_AUTHORITATIVE:
        flags.append("non_authoritative")
    return kind, tuple(flags)


# --------------------------------------------------------------------------
# snapshots
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OutcomeSnapshot:
    delivery_id: str
    event: str
    stage: str
    value: int | None  # None unless status in {confirmed, partial_window}
    status: str
    report_id: str | None  # row the value/status came from
    reported_on: str | None
    settles_on: str | None
    definition_kind: DefinitionKind | None
    superseded_report_ids: tuple[str, ...] = ()  # visible rows replaced by report_id
    ignored_report_ids: tuple[str, ...] = ()  # visible but non-authoritative rows
    future_report_ids: tuple[str, ...] = ()  # reported after as_of (do not cite)
    flags: tuple[str, ...] = ()

    @property
    def used_report_ids(self) -> tuple[str, ...]:
        return (self.report_id,) if self.report_id else ()


@dataclass(frozen=True, slots=True)
class SecondarySnapshot:
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    status: str  # confirmed | pending | unavailable
    report_id: str | None
    window_days: int | None
    reported_on: str | None
    settles_on: str | None
    superseded_report_ids: tuple[str, ...] = ()
    future_report_ids: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()

    @property
    def used_report_ids(self) -> tuple[str, ...]:
        return (self.report_id,) if self.report_id else ()


def _unavailable_outcome(delivery_id, event, stage, ignored, future, flags) -> OutcomeSnapshot:
    return OutcomeSnapshot(
        delivery_id, event, stage, None, UNAVAILABLE, None, None, None, None,
        (), tuple(ignored), tuple(future), tuple(flags),
    )


def select_outcome(
    reports: Iterable[OutcomeReport],
    delivery_id: str,
    event: str,
    as_of: str,
    *,
    stage: str = "outcome",
) -> OutcomeSnapshot:
    """Latest authoritative outcome row for (delivery, event) visible at ``as_of``."""
    rows = [r for r in reports if r.delivery_id == delivery_id and r.event == event and r.stage == stage]
    rows.sort(key=lambda r: (r.reported_on, r.report_id))
    visible = [r for r in rows if r.reported_on <= as_of]
    future = tuple(r.report_id for r in rows if r.reported_on > as_of)
    flags: list[str] = []
    if future:
        flags.append("later_reports_excluded")

    info = {r.report_id: classify_definition(r.measurement_definition) for r in visible}
    ignored = [r for r in visible if info[r.report_id][0] in NON_AUTHORITATIVE] if stage == "outcome" else []
    ignored_ids = tuple(r.report_id for r in ignored)
    if ignored:
        flags.append("non_authoritative_report_ignored")
    cand = [r for r in visible if r.report_id not in ignored_ids]
    if not cand:
        return _unavailable_outcome(delivery_id, event, stage, ignored_ids, future, flags + ["no_visible_report"])

    restated = [r for r in cand if info[r.report_id][0] is DefinitionKind.SIGNED_RESTATEMENT]
    chosen = restated[-1] if restated else cand[-1]
    kind, dflags = info[chosen.report_id]
    superseded = tuple(r.report_id for r in cand if r.report_id != chosen.report_id)
    if restated and superseded:
        flags.append("signed_restatement_used")
    flags.extend(f for f in dflags if f not in flags)

    if chosen.count is None:
        status, value = PENDING, None
        if chosen.settles_on and chosen.settles_on <= as_of:
            flags.append("overdue_settlement")
    elif "partial_window" in dflags:
        status, value = PARTIAL_WINDOW, chosen.count
    else:
        status, value = CONFIRMED, chosen.count
    return OutcomeSnapshot(
        delivery_id, event, stage, value, status, chosen.report_id, chosen.reported_on,
        chosen.settles_on, kind, superseded, ignored_ids, future, tuple(flags),
    )


def select_secondary(
    reports: Iterable[SecondaryReport], delivery_id: str, metric: str, as_of: str
) -> SecondarySnapshot:
    """Latest secondary row for (delivery, metric) visible at ``as_of``."""
    rows = [r for r in reports if r.delivery_id == delivery_id and r.metric == metric]
    rows.sort(key=lambda r: (r.reported_on, r.report_id))
    visible = [r for r in rows if r.reported_on <= as_of]
    future = tuple(r.report_id for r in rows if r.reported_on > as_of)
    flags: list[str] = ["later_reports_excluded"] if future else []
    if not visible:
        return SecondarySnapshot(
            delivery_id, metric, None, None, UNAVAILABLE, None, None, None, None, (), future,
            tuple(flags + ["no_visible_report"]),
        )
    chosen = visible[-1]
    superseded = tuple(r.report_id for r in visible[:-1])
    if chosen.numerator is None:
        status = PENDING
        if chosen.settles_on and chosen.settles_on <= as_of:
            flags.append("overdue_settlement")
    else:
        status = CONFIRMED
    return SecondarySnapshot(
        delivery_id, metric, chosen.numerator, chosen.denominator, status, chosen.report_id,
        chosen.window_days, chosen.reported_on, chosen.settles_on, superseded, future, tuple(flags),
    )


# --------------------------------------------------------------------------
# deliveries & bulk helper
# --------------------------------------------------------------------------
def split_deliveries(deliveries: Iterable[Delivery], as_of: str) -> tuple[list[Delivery], list[Delivery]]:
    """(visible, excluded) by ``delivery_date <= as_of``."""
    keep: list[Delivery] = []
    drop: list[Delivery] = []
    for d in deliveries:
        (keep if d.delivery_date <= as_of else drop).append(d)
    return keep, drop


@dataclass(frozen=True, slots=True)
class CaseSnapshots:
    """Snapshots for every visible delivery of a case."""

    as_of: str
    outcomes: dict[str, OutcomeSnapshot]  # delivery_id -> success-event outcome
    secondaries: dict[str, SecondarySnapshot]  # delivery_id -> request secondary metric
    funnel: dict[tuple[str, str], OutcomeSnapshot] = field(default_factory=dict)  # (delivery_id, event)
    excluded_delivery_ids: tuple[str, ...] = ()  # delivery_date > as_of

    def outcome(self, delivery_id: str) -> OutcomeSnapshot:
        return self.outcomes[delivery_id]

    def secondary(self, delivery_id: str) -> SecondarySnapshot:
        return self.secondaries[delivery_id]


def select_case_snapshots(
    request: Request,
    deliveries: Sequence[Delivery],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
) -> CaseSnapshots:
    """Bulk selection for a case bundle's deliveries (pass ``bundle.deliveries`` etc.)."""
    as_of = request.as_of
    visible, dropped = split_deliveries(deliveries, as_of)
    by_o: dict[str, list[OutcomeReport]] = {}
    for r in outcome_reports:
        by_o.setdefault(r.delivery_id, []).append(r)
    by_s: dict[str, list[SecondaryReport]] = {}
    for r in secondary_reports:
        by_s.setdefault(r.delivery_id, []).append(r)

    outcomes: dict[str, OutcomeSnapshot] = {}
    secondaries: dict[str, SecondarySnapshot] = {}
    funnel: dict[tuple[str, str], OutcomeSnapshot] = {}
    for d in visible:
        did = d.delivery_id
        orows = by_o.get(did, [])
        outcomes[did] = select_outcome(orows, did, request.success_event, as_of)
        secondaries[did] = select_secondary(by_s.get(did, []), did, request.secondary_metric, as_of)
        for ev in sorted({r.event for r in orows if r.stage == "funnel"}):
            funnel[(did, ev)] = select_outcome(orows, did, ev, as_of, stage="funnel")
    return CaseSnapshots(as_of, outcomes, secondaries, funnel, tuple(d.delivery_id for d in dropped))
