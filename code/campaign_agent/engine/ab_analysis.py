"""Completed A/B analyzer (issue #14): ``comparisons_json`` entries with ``status='analyzed'``.

Data shape (``ab_tests``, 210 rows / 98 comparisons, one row per arm *delivery*)
------------------------------------------------------------------------------
* Every comparison has exactly 2 arms (``arm_01`` / ``arm_02``) and lives wholly inside **one
  client case**: no comparison mixes case and peer deliveries or spans cases (surveyed).  Each
  arm uses a single ad; arms of a comparison share date + (normally) scope.  14 comparisons have
  an arm (always ``arm_02``) made of 2 deliveries.
* ``reported_on`` is identical for all rows of a comparison and is always <= the case ``as_of``
  in the data (equal for the 14 pooled ones); the cut-off is still enforced
  (:func:`comparison_visible`) so future comparisons are never used.
* ``assignment_method`` / ``changed_element`` / ``held_fixed`` are free text (87 / 121 / ~100
  distinct strings, templated with brand/place/date/quote fill-ins).  Families:

assignment_method (classified by :func:`classify_assignment`)
    ``randomized`` / ``audited_roster`` -> *clean* (usable for isolation and pooling):
      "Arm A drew its control group at random ..." / "Arm B received a randomized share ..."
      (114 rows), "Owner-signed pilot audit. Eligibility was established before randomization ..."
      (60), "independent post-flight roster reconciliation ... disjoint subjects" (18),
      "returns team added seven returns ... roster passed deduplication" (3).
    ``contaminated`` -> *not clean* (5 comparisons; no element credit, arms are NOT pooled):
      ab-test_219/541 (audience expansion / unlinked "retry" roster in a refill delivery),
      ab-test_52 (open QR list with repeat shoppers, no cross-list key), ab-test_58 (publisher
      check still open, migrated draft IDs), ab-test_596 (legacy CRM household overlap,
      opt-in-only first treatment delivery).  Anything not whitelisted is treated the same
      (``unverified``), so a new text can never silently grant isolation.

changed_element (what differs; :func:`detect_changes`)
    ``presentation`` family ("The planned comparison changed the presentation ...", 30 rows /
    ~15 comparisons) names nothing: the difference is read from the ad catalogue (``ads``:
    copy / CTA / media) and the delivery playback window (``video_segment_metrics`` min start..
    max end).  Other families spell it out: "caption adds <line> before the original first
    sentence" / "Added an opening line ..." (opening line), "The CTA changed from X to Y" /
    "traffic handoff also reports a CTA difference" (CTA label), "Primary ad copy language from
    English to Marathi" / "captions are written in different languages" (language), "attachment
    changed from video to text only" (media), "product image changed in both cup composition and
    featured flavor" (flavor + composition), "different advertised PDF edition and destination"
    (edition + destination).  The ad rows are ground truth for copy/CTA/media; free text only
    adds names.  The ``held_fixed`` text is cross-checked against the ad rows: "CTA label"/"media"
    held always agrees with the ads (it is omitted when the CTA changed); the only contradiction
    in the data is "destination" held in the two PDF-edition comparisons (241, 579), dropped.

Isolation (:class:`ComparisonResult.isolated`)
    ``isolated`` iff the assignment is clean AND exactly one element differs (one of: media,
    playback window, CTA label, opening line, copy language).  Several elements changed
    (opening line + CTA: 16 comparisons; CTA + media: 4; flavor + composition; edition +
    destination; language + CTA) or a contaminated assignment -> ``isolated=False``: the result
    is a *full-ad* comparison and no single element may be credited.

Pooling (:class:`ArmResult.pooled`)
    An arm with 2 deliveries is pooled (via :func:`compute_pair`: summed spend/outcomes,
    summed numerators / denominators) only when both deliveries share ad AND scope AND the
    assignment is clean (9 comparisons: 107, 161, 355, 412, 449, 457, 565, 638, 639).  The 5
    contaminated ones (52, 58, 219, 541, 596) are reported per delivery and do not drive a
    winner.

``varied`` / ``held_fixed``
    ``varied`` = short phrases for the detected changes ("video attached versus text only",
    "flavor", "composition", "CTA label (Learn More versus Shop Now)", ...).  ``held_fixed`` =
    the tokens of the ``held_fixed`` text mapped to a small vocabulary (copy, caption, CTA,
    offer, audience, placement, media, destination, spend, market, channel) in text order;
    "delivery dates", cohorts, rosters and audit windows are protocol, not creative, and are
    dropped (the worked samples drop "delivery dates" too).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from campaign_agent.data import DataStore
from campaign_agent.data.models import ABTestRow, Ad, Delivery, Request, VideoSegment

from .metrics import PairMetrics, compute_pair
from .snapshots import CONFIRMED, PARTIAL_WINDOW, PENDING, CaseSnapshots, select_case_snapshots

# decision impact ------------------------------------------------------------
SUPPORTS_ARM = "supports_arm"  # one arm is the clear pick (passes limit / better primary)
NO_ARM_PASSES = "no_arm_passes_limit"
TIE = "tie"
INCONCLUSIVE_PENDING = "inconclusive_pending"
INCONCLUSIVE_UNAVAILABLE = "inconclusive_unavailable"
INCONCLUSIVE_PARTIAL = "inconclusive_partial_window"
UNRELIABLE_ASSIGNMENT = "unreliable_assignment"

# assignment classes ----------------------------------------------------------
RANDOMIZED = "randomized"
AUDITED_ROSTER = "audited_roster"
CONTAMINATED = "contaminated"
UNVERIFIED = "unverified"
CLEAN_ASSIGNMENTS = frozenset({RANDOMIZED, AUDITED_ROSTER})

_CLEAN_RANDOM_RE = re.compile(r"drew its control group at random|received a randomized share", re.I)
_CLEAN_AUDIT_RE = re.compile(
    r"Owner-signed pilot audit\. Eligibility was established before randomization|"
    r"independent post-flight roster reconciliation found one eligible assignment per subject|"
    r"assignment roster passed deduplication and no replacements joined it",
    re.I,
)
_CONTAMINATED_RE = re.compile(
    r"never used the first-install assignment roster|automatic audience expansion|"
    r"No cross-list receipt or shopper key|open countertop QR list|"
    r"unlinked roster|cannot be joined back|publisher check .{0,60}still open|"
    r"cannot clear household overlap|already exposed households",
    re.I,
)

# elements --------------------------------------------------------------------
MEDIA = "media"
PLAYBACK_WINDOW = "playback_window"
CTA = "cta"
OPENING_LINE = "opening_line"
COPY_LANGUAGE = "copy_language"
COPY_OTHER = "copy"
FLAVOR = "flavor"
COMPOSITION = "composition"
EDITION = "edition"
DESTINATION = "destination"

_VIDEO_EXT = (".mp4", ".mov", ".webm", ".m4v")


@dataclass(frozen=True, slots=True)
class Change:
    element: str  # one of the element constants above
    phrase: str  # short phrase used in ``varied``


@dataclass(frozen=True, slots=True)
class ArmResult:
    arm_id: str
    label: str
    ad_ids: tuple[str, ...]
    scope_ids: tuple[str, ...]
    delivery_ids: tuple[str, ...]
    spend_usd: float
    metrics: PairMetrics  # pooled over all deliveries (compute_pair)
    per_delivery: tuple[PairMetrics, ...]  # one PairMetrics per delivery (also for single-delivery arms)
    pooled: bool  # >1 delivery combined into ``metrics``
    pooling_supported: bool  # True for single-delivery arms and for pooled arms with evidence
    pooling_note: str = ""

    @property
    def primary_value(self) -> float | int | None:
        return self.metrics.primary.value

    @property
    def secondary_value(self) -> float | None:
        return self.metrics.secondary.value

    @property
    def meets_limit(self) -> bool | None:
        return self.metrics.secondary.meets_limit

    @property
    def pending(self) -> bool:
        return PENDING in (self.metrics.primary.status, self.metrics.secondary.status)

    @property
    def source_ids(self) -> tuple[str, ...]:
        return self.metrics.source_ids


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    comparison_id: str
    case_id: str
    reported_on: str
    arms: tuple[ArmResult, ...]
    assignment: str  # randomized | audited_roster | contaminated | unverified
    changes: tuple[Change, ...]
    varied: tuple[str, ...]
    held_fixed: tuple[str, ...]
    isolated: bool  # one element differs AND clean assignment -> element credit allowed
    finding: str
    winner_arm_id: str | None  # decision-grade winner (None unless assignment is reliable)
    directional_winner_arm_id: str | None  # who leads on the numbers ignoring reliability
    winner_basis: str  # why (see _decide)
    decision_impact: str  # SUPPORTS_ARM | NO_ARM_PASSES | TIE | INCONCLUSIVE_* | UNRELIABLE_ASSIGNMENT
    flags: tuple[str, ...] = ()
    dropped_held_fixed: tuple[str, ...] = ()  # held_fixed claims contradicted by the ad rows

    status: str = "analyzed"

    # ---- provenance ------------------------------------------------------
    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(a.arm_id for a in self.arms)

    @property
    def delivery_ids(self) -> tuple[str, ...]:
        return tuple(d for a in self.arms for d in a.delivery_ids)

    @property
    def report_ids(self) -> tuple[str, ...]:
        return tuple(r for a in self.arms for r in (*a.metrics.outcome_report_ids, *a.metrics.secondary_report_ids))

    @property
    def source_ids(self) -> tuple[str, ...]:
        """Ids a citation may reference: comparison id, deliveries, ads, report ids."""
        ads = tuple(dict.fromkeys(i for a in self.arms for i in a.ad_ids))
        return (self.comparison_id, *self.delivery_ids, *ads, *self.report_ids)

    @property
    def winner_ad_id(self) -> str | None:
        arm = self.arm(self.winner_arm_id) if self.winner_arm_id else None
        return arm.ad_ids[0] if arm else None

    @property
    def has_pending_arm(self) -> bool:
        return any(a.pending for a in self.arms)

    @property
    def has_pooled_arm(self) -> bool:
        return any(a.pooled for a in self.arms)

    def arm(self, arm_id: str) -> ArmResult:
        return next(a for a in self.arms if a.arm_id == arm_id)

    def to_json(self, extended: bool = False) -> dict[str, Any]:
        """Exact published shape; ``extended`` adds the structured decision fields."""
        d: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": list(self.arm_ids),
            "varied": list(self.varied),
            "held_fixed": list(self.held_fixed),
            "finding": self.finding,
        }
        if extended:
            d.update(
                {
                    "isolated": self.isolated,
                    "assignment": self.assignment,
                    "winner_arm": self.winner_arm_id,
                    "decision_impact": self.decision_impact,
                    "deliveries": {a.arm_id: list(a.delivery_ids) for a in self.arms},
                }
            )
        return d


# --------------------------------------------------------------------------
# classification helpers
# --------------------------------------------------------------------------
def classify_assignment(texts: list[str]) -> str:
    """Classify the ``assignment_method`` strings of every row of a comparison."""
    joined = " ".join(texts)
    if _CONTAMINATED_RE.search(joined):
        return CONTAMINATED
    if all(_CLEAN_RANDOM_RE.search(t) for t in texts):
        return RANDOMIZED
    if all(_CLEAN_RANDOM_RE.search(t) or _CLEAN_AUDIT_RE.search(t) for t in texts):
        return AUDITED_ROSTER
    return UNVERIFIED


def _media_kind(path: str | None) -> str:
    if not path:
        return "text"
    return "video" if path.lower().endswith(_VIDEO_EXT) else "image"


_MEDIA_PHRASE = {"video": "video attached", "image": "image attached", "text": "text only"}


def _cta_txt(cta: str | None) -> str:
    return cta if cta else "no label"


def _window(segs: list[VideoSegment]) -> tuple[int, int] | None:
    if not segs:
        return None
    return (min(s.segment_start_ms for s in segs), max(s.segment_end_ms for s in segs))


def _secs(ms: int) -> str:
    return f"{ms / 1000:g}s"


def _split_added(a: str | None, b: str | None) -> bool:
    """True when one copy is the other with an extra leading line/sentence."""
    a, b = (a or "").strip(), (b or "").strip()
    if not a or not b or a == b:
        return False
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return long_.endswith(short)


def detect_changes(
    texts: list[str],
    ad_a: Ad,
    ad_b: Ad,
    seg_a: list[VideoSegment],
    seg_b: list[VideoSegment],
) -> list[Change]:
    """Elements that differ between arm A and arm B (ad rows first, free text for names)."""
    txt = " ".join(texts)
    out: list[Change] = []

    # media -----------------------------------------------------------------
    if ad_a.media_path != ad_b.media_path:
        ka, kb = _media_kind(ad_a.media_path), _media_kind(ad_b.media_path)
        if re.search(r"product image changed in both cup composition and featured flavor", txt):
            out += [Change(FLAVOR, "flavor"), Change(COMPOSITION, "composition")]
        elif re.search(r"different advertised PDF edition and destination", txt):
            out += [Change(EDITION, "advertised guide edition"), Change(DESTINATION, "destination")]
        elif ka != kb:
            out.append(Change(MEDIA, f"{_MEDIA_PHRASE[ka]} versus {_MEDIA_PHRASE[kb]}"))
        else:
            out.append(Change(MEDIA, f"different {ka} asset"))
    else:
        wa, wb = _window(seg_a), _window(seg_b)
        if wa and wb and wa != wb:
            out.append(
                Change(
                    PLAYBACK_WINDOW,
                    f"video segment shown ({_secs(wa[0])}-{_secs(wa[1])} versus {_secs(wb[0])}-{_secs(wb[1])})",
                )
            )

    # CTA -------------------------------------------------------------------
    if (ad_a.cta or None) != (ad_b.cta or None):
        out.append(Change(CTA, f"CTA label ({_cta_txt(ad_a.cta)} versus {_cta_txt(ad_b.cta)})"))

    # copy ------------------------------------------------------------------
    if (ad_a.ad_copy or "").strip() != (ad_b.ad_copy or "").strip():
        lang = re.search(r"Primary ad copy language from (\w+) to (\w+)", txt)
        if lang:
            out.append(Change(COPY_LANGUAGE, f"ad copy language ({lang.group(1)} versus {lang.group(2)})"))
        elif re.search(r"captions are written in different languages", txt):
            out.append(Change(COPY_LANGUAGE, "ad copy language"))
        elif _split_added(ad_a.ad_copy, ad_b.ad_copy) or re.search(
            r"Added an opening line|caption adds .* before the original first sentence", txt
        ):
            out.append(Change(OPENING_LINE, "added opening line"))
        else:
            out.append(Change(COPY_OTHER, "ad copy wording"))
    return out


# held_fixed vocabulary (ordered patterns; text order is preserved by position) ---------
_HELD_TOKENS: tuple[tuple[str, str], ...] = (
    (r"audience(?: eligibility)?", "audience"),
    (r"platform and placement|placement", "placement"),
    (r"media asset|\bmedia\b", "media"),
    (r"original body copy|\bcopy\b", "copy"),
    (r"\bcaption\b", "caption"),
    (r"CTA label|\bCTA\b", "CTA"),
    (r"\boffer\b", "offer"),
    (r"\bdestination\b", "destination"),
    (r"total arm spend", "spend"),
    (r"\bmarket\b", "market"),
    (r"\bchannel\b", "channel"),
)
# which held tokens a detected change contradicts
_CONTRADICTS = {
    MEDIA: {"media"}, FLAVOR: {"media"}, COMPOSITION: {"media"}, EDITION: {"media"},
    CTA: {"CTA"}, DESTINATION: {"destination"}, COPY_LANGUAGE: {"copy", "caption"},
    COPY_OTHER: {"copy", "caption"},
}


def parse_held_fixed(text: str) -> list[str]:
    """Map a ``held_fixed`` sentence to canonical short tokens, in text order."""
    # drop the "The <brand> control ran on <platform> in <place> on <date>" tail (not a held item)
    body = re.split(r"(?<=\.)\s+(?=(?:The|For the) .{0,60}? (?:control|treatment) (?:ran|in)\b)", text)[0]
    body = re.sub(r"(?:The|For the) .{0,60}? (?:control|treatment) ran on .*?\d{4}-\d\d-\d\d\.?", "", body)
    body = re.sub(r"The placement was [^.]*\.", "", body)
    hits: list[tuple[int, str]] = []
    for pat, tok in _HELD_TOKENS:
        m = re.search(pat, body, re.I)
        if m:
            hits.append((m.start(), tok))
    hits.sort()
    seen: list[str] = []
    for _, tok in hits:
        if tok not in seen:
            seen.append(tok)
    return seen


# --------------------------------------------------------------------------
# metrics-driven decision
# --------------------------------------------------------------------------
def _better(objective: str, a: float, b: float) -> int:
    """+1 if a better than b, -1 if worse, 0 tie."""
    if a == b:
        return 0
    lower_better = objective == "cost_per_outcome"
    return 1 if ((a < b) if lower_better else (a > b)) else -1


def _decide(request: Request, arms: tuple[ArmResult, ...]) -> tuple[str | None, str, str]:
    """(winner_arm_id, winner_basis, decision_impact) from the arms' metrics alone."""
    ms = [a.metrics for a in arms]
    if any(m.primary.status == PENDING or m.secondary.status == PENDING for m in ms):
        return None, "pending_arm", INCONCLUSIVE_PENDING
    if any(m.primary.status == PARTIAL_WINDOW for m in ms):
        return None, "partial_window", INCONCLUSIVE_PARTIAL
    if any(m.primary.status != CONFIRMED or m.secondary.status != CONFIRMED for m in ms):
        return None, "unavailable_metric", INCONCLUSIVE_UNAVAILABLE
    passers = [a for a in arms if a.meets_limit]
    if not passers:
        return None, "no_arm_meets_limit", NO_ARM_PASSES
    if len(passers) == 1:
        return passers[0].arm_id, "only_limit_passer", SUPPORTS_ARM
    cmp = _better(request.objective, passers[0].primary_value, passers[1].primary_value)
    if cmp == 0:
        return None, "primary_tie", TIE
    return (passers[0] if cmp > 0 else passers[1]).arm_id, "better_primary_among_limit_passers", SUPPORTS_ARM


# --------------------------------------------------------------------------
# text formatting
# --------------------------------------------------------------------------
def _num(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s or "0"


def _usd(x: float) -> str:
    return f"${x:,.2f}".replace(".00", "") if abs(x) < 1e15 else f"${x}"


def _words(snake: str) -> str:
    return snake.replace("_", " ")


UNIT = "qualifying outcome"


def outcome_label(event: str) -> str:
    """Humanized success event (``first_fulfilled_attributed_app_order`` -> ``first fulfilled attributed app order``)."""
    return _words(event)


def _plural(n: int, unit: str = UNIT) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")


def _secondary_phrase(sec, with_counts: bool = True) -> str:
    sname = _words(sec.name)
    kind = "limit" if sec.operator in ("<=", "<") else "minimum"
    if sec.status == PENDING:
        return f"{sname} pending (limit {sec.operator}{_num(sec.limit)}%)"
    if sec.status != CONFIRMED or sec.value is None:
        return f"{sname} unavailable"
    verdict = "met" if sec.meets_limit else "missed"
    counts = f" ({sec.numerator}/{sec.denominator})" if with_counts and sec.numerator is not None else ""
    return f"{_num(sec.value)}% {sname}{counts} {verdict} the {_num(sec.limit)}% {kind}"


def _primary_phrase(request: Request, m: PairMetrics) -> str:
    if m.primary.status == PENDING:
        return f"{UNIT} count pending"
    if m.qualifying_outcomes is None:
        return f"{UNIT} count unavailable"
    txt = _plural(m.qualifying_outcomes)
    v = m.primary.value
    if request.objective == "cost_per_outcome":
        txt += f" at {_usd(v)} each" if v is not None else " (cost per outcome unavailable)"
    elif request.objective == "net_value":
        txt += f", net value {_usd(v)}" if v is not None else ", net value unavailable"
    return txt


def _arm_sentence(request: Request, arm: ArmResult, show_spend: bool = True) -> str:
    head = f"{arm.label} ({arm.arm_id}): "
    if not arm.pooling_supported:
        reason = arm.pooling_note.removeprefix("not pooled: ")
        dets = "; ".join(
            f"{pm.delivery_ids[0]} {_usd(pm.spend_usd)} spend, {_primary_phrase(request, pm)}, "
            f"{_secondary_phrase(pm.secondary)}"
            for pm in arm.per_delivery
        )
        return f"{head}deliveries not pooled ({reason}); by delivery: {dets}."
    parts: list[str] = []
    if show_spend:
        parts.append(f"{_usd(arm.spend_usd)} spend")
    parts.append(_primary_phrase(request, arm.metrics))
    parts.append(_secondary_phrase(arm.metrics.secondary))
    s = head + "; ".join(parts) + "."
    if arm.pooled:
        s += f" Pooled from {len(arm.delivery_ids)} deliveries ({', '.join(arm.delivery_ids)})."
    return s


# --------------------------------------------------------------------------
# core analysis
# --------------------------------------------------------------------------
def comparison_visible(rows: list[ABTestRow], as_of: str) -> bool:
    """A comparison is usable only if every row was reported on or before ``as_of``."""
    return bool(rows) and all(r.reported_on <= as_of for r in rows)


def _arm_label(arm_id: str, ad: Ad, other: Ad, changes: list[Change], index: int) -> str:
    kinds = [c.element for c in changes]
    if len(kinds) == 1:
        k = kinds[0]
        if k == MEDIA and _media_kind(ad.media_path) != _media_kind(other.media_path):
            return _MEDIA_PHRASE[_media_kind(ad.media_path)].replace(" attached", "").capitalize()
        if k == CTA:
            return f"CTA {_cta_txt(ad.cta)}"
        if k == OPENING_LINE:
            return "With opening line" if len(ad.ad_copy or "") > len(other.ad_copy or "") else "Original opening"
    return ad.ad_id


def analyze_comparison(
    store: DataStore,
    request: Request,
    comparison_id: str,
    *,
    deliveries: dict[str, Delivery],
    snaps: CaseSnapshots,
) -> ComparisonResult | None:
    """Analyze one comparison for ``request``; None if it cannot be used at ``as_of``."""
    rows = store.ab_test(comparison_id)
    if not rows or not comparison_visible(rows, request.as_of):
        return None
    if any(r.delivery_id not in deliveries or r.delivery_id not in snaps.outcomes for r in rows):
        return None  # arm delivery outside this case (or after the cutoff)

    by_arm: dict[str, list[ABTestRow]] = {}
    for r in rows:
        by_arm.setdefault(r.arm_id, []).append(r)
    arm_ids = sorted(by_arm)
    if len(arm_ids) != 2:
        return None  # data has only 2-arm comparisons; refuse to guess otherwise

    assignment = classify_assignment([r.assignment_method for r in rows])
    clean = assignment in CLEAN_ASSIGNMENTS
    texts_changed = sorted({r.changed_element for r in rows})

    ds_by_arm = {a: [deliveries[r.delivery_id] for r in by_arm[a]] for a in arm_ids}
    ads = {a: store.ad(ds_by_arm[a][0].ad_id) for a in arm_ids}
    segs = {a: store.video_segments(d.delivery_id for d in ds_by_arm[a]) for a in arm_ids}
    changes = detect_changes(texts_changed, ads[arm_ids[0]], ads[arm_ids[1]], segs[arm_ids[0]], segs[arm_ids[1]])

    flags: list[str] = []
    arms: list[ArmResult] = []
    for i, a in enumerate(arm_ids):
        ds = ds_by_arm[a]
        same_ad = len({d.ad_id for d in ds}) == 1
        same_scope = len({d.scope_id for d in ds}) == 1
        multi = len(ds) > 1
        supported = (not multi) or (same_ad and same_scope and clean)
        note = ""
        if multi:
            if supported:
                note = "pooled: same ad and scope, assignment audited as non-overlapping"
            else:
                why = []
                if not same_ad:
                    why.append("different ads")
                if not same_scope:
                    why.append("different scopes")
                if not clean:
                    why.append(f"assignment {assignment}")
                note = "not pooled: " + ", ".join(why)
                flags.append(f"pooling_unsupported:{a}")
            flags.append(f"pooled_arm:{a}")
        sid = "+".join(dict.fromkeys(d.scope_id for d in ds))
        per_d = tuple(
            compute_pair(request, d.ad_id, d.scope_id, [d], snaps, include_counts=True) for d in ds
        )
        pm = compute_pair(request, ds[0].ad_id, sid, ds, snaps, include_counts=True)
        other = ads[arm_ids[1 - i]]
        arms.append(
            ArmResult(
                arm_id=a,
                label=_arm_label(a, ads[a], other, changes, i),
                ad_ids=tuple(dict.fromkeys(d.ad_id for d in ds)),
                scope_ids=tuple(dict.fromkeys(d.scope_id for d in ds)),
                delivery_ids=tuple(d.delivery_id for d in ds),
                spend_usd=pm.spend_usd,
                metrics=pm,
                per_delivery=per_d,
                pooled=multi and supported,
                pooling_supported=supported,
                pooling_note=note,
            )
        )
    arms_t = tuple(arms)

    # ---- isolation ------------------------------------------------------------
    isolated = clean and len(changes) == 1
    if not clean:
        flags.append(f"assignment_{assignment}")
    if len(changes) > 1:
        flags.append("several_elements_changed")
    if not changes:
        flags.append("element_unidentified")

    # ---- varied / held_fixed ----------------------------------------------
    varied = tuple(c.phrase for c in changes)
    held_raw = parse_held_fixed(sorted({r.held_fixed for r in rows})[0])
    contradicted = {t for c in changes for t in _CONTRADICTS.get(c.element, ())}
    held = tuple(t for t in held_raw if t not in contradicted)
    dropped = tuple(t for t in held_raw if t in contradicted)
    if dropped:
        flags.append("held_fixed_contradicted")
    if "spend" in held and len({round(a.spend_usd, 2) for a in arms}) > 1:
        held = tuple(t for t in held if t != "spend")
        flags.append("spend_not_equal")

    # ---- decision ---------------------------------------------------------------
    dir_winner, basis, impact = _decide(request, arms_t)
    winner = dir_winner
    if any(not a.pooling_supported for a in arms) or not clean:
        winner = None
        basis = "unreliable_assignment" if basis not in ("pending_arm",) else basis
        impact = UNRELIABLE_ASSIGNMENT if impact not in (INCONCLUSIVE_PENDING,) else impact

    finding = _finding(request, arms_t, changes, isolated, assignment, winner, dir_winner, impact, held)
    case_id = request.case_id
    return ComparisonResult(
        comparison_id=comparison_id,
        case_id=case_id,
        reported_on=max(r.reported_on for r in rows),
        arms=arms_t,
        assignment=assignment,
        changes=tuple(changes),
        varied=varied,
        held_fixed=held,
        isolated=isolated,
        finding=finding,
        winner_arm_id=winner,
        directional_winner_arm_id=dir_winner,
        winner_basis=basis,
        decision_impact=impact,
        flags=tuple(flags),
        dropped_held_fixed=dropped,
    )


def _finding(
    request: Request,
    arms: tuple[ArmResult, ...],
    changes: list[Change],
    isolated: bool,
    assignment: str,
    winner: str | None,
    dir_winner: str | None,
    impact: str,
    held: tuple[str, ...] = (),
) -> str:
    a, b = arms
    parts: list[str] = []

    equal_spend = abs(a.spend_usd - b.spend_usd) < 0.005
    show_spend = not equal_spend
    if equal_spend:
        parts.append(f"At {_usd(a.spend_usd)} per arm:")
    parts.append(" ".join(_arm_sentence(request, arm, show_spend) for arm in arms))

    # outcome lift at equal spend (cost_per_outcome only, both arms comparable)
    ao, bo = a.metrics.qualifying_outcomes, b.metrics.qualifying_outcomes
    if (
        equal_spend and a.pooling_supported and b.pooling_supported and ao is not None and bo is not None
        and ao != bo and min(ao, bo) > 0 and request.objective == "cost_per_outcome"
    ):
        hi, lo = (a, b) if ao > bo else (b, a)
        hn, ln = hi.metrics.qualifying_outcomes, lo.metrics.qualifying_outcomes
        gap = hn - ln
        parts.append(f"{hi.arm_id} delivered {gap} more {UNIT}{'' if gap == 1 else 's'} ({_num(100 * gap / ln)}% lift) at equal spend.")

    # verdict
    pend = [x.arm_id for x in arms if x.pending]
    if impact == INCONCLUSIVE_PENDING:
        parts.append(f"Result pending for {', '.join(pend)}: inconclusive until it settles.")
    elif impact == INCONCLUSIVE_UNAVAILABLE:
        parts.append("A metric is unavailable at the cutoff: inconclusive.")
    elif impact == INCONCLUSIVE_PARTIAL:
        parts.append("An arm has only a partial reporting window: inconclusive.")
    elif impact == UNRELIABLE_ASSIGNMENT:
        lead = f" {dir_winner} leads on the numbers but" if dir_winner else ""
        parts.append(f"Assignment is not clean ({assignment});{lead} treat as directional only.")
    elif impact == NO_ARM_PASSES:
        parts.append("Neither arm meets the secondary limit.")
    elif impact == TIE:
        parts.append("Arms tie on the primary metric among those meeting the limit.")
    elif winner:
        wa = next(x for x in arms if x.arm_id == winner)
        other = b if wa is a else a
        if other.meets_limit is False:
            parts.append(f"Only {winner} meets the secondary limit.")
        else:
            parts.append(f"Both meet the limit; {winner} is better on the primary metric.")

    # isolation
    if isolated:
        how = "randomized" if assignment == RANDOMIZED else "audited non-overlapping roster"
        fixed = f"; held fixed: {', '.join(held)}" if held else ""
        parts.append(f"Isolates one element: {changes[0].phrase}. Assignment: {how}{fixed}.")
    elif changes and assignment in CLEAN_ASSIGNMENTS:
        names = " and ".join(c.phrase for c in changes) if len(changes) <= 2 else ", ".join(c.phrase for c in changes)
        parts.append(f"Not isolated: {names} changed together, so compare the full ads; no single element earns credit.")
    elif not changes:
        parts.append("The changed element could not be identified: compare the full ads only.")
    elif impact == UNRELIABLE_ASSIGNMENT:
        parts.append("No single element earns credit; compare the full ads only.")
    else:
        parts.append(f"Assignment is not clean ({assignment}): compare the full ads only; no single element earns credit.")
    return " ".join(p for p in parts if p)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def case_comparison_ids(store: DataStore, request: Request) -> list[str]:
    """Comparison ids touching any delivery of the case (before cut-off / completeness checks)."""
    dids = [d.delivery_id for d in store.deliveries(request.case_id)]
    return sorted({r.comparison_id for r in store.ab_tests_for_deliveries(dids)})


def analyze_case_comparisons(store: DataStore, request: Request) -> list[ComparisonResult]:
    """Analyzed comparisons usable for ``request`` at ``request.as_of`` (sorted by comparison id).

    A comparison is skipped when reported after ``as_of``, when any arm delivery is outside the
    case (none in the data) or has no visible snapshot.
    """
    dels = store.deliveries(request.case_id)
    dids = [d.delivery_id for d in dels]
    cids = sorted({r.comparison_id for r in store.ab_tests_for_deliveries(dids)})
    if not cids:
        return []
    deliveries = {d.delivery_id: d for d in dels}
    snaps = select_case_snapshots(request, dels, store.outcome_reports(dids), store.secondary_reports(dids))
    out: list[ComparisonResult] = []
    for cid in cids:
        res = analyze_comparison(store, request, cid, deliveries=deliveries, snaps=snaps)
        if res is not None:
            out.append(res)
    return out


def comparisons_to_json(results: list[ComparisonResult], extended: bool = False) -> list[dict[str, Any]]:
    return [r.to_json(extended) for r in results]
