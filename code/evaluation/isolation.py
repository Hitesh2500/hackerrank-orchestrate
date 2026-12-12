"""Independent A/B isolation classifier (issue #31).

Decides from the raw ``ab_tests`` rows and the arm ads whether a recorded comparison isolates
exactly one element, i.e. whether the result may be credited to that element.  Deliberately does
not import :mod:`campaign_agent.engine.ab_analysis`.

Rules (all must hold for ``isolated``):

1. **Clean assignment.**  Every row's ``assignment_method`` shows a clean split (random / mutually
   exclusive / disjoint / deduplicated roster) and none shows contamination (overlap, paced or
   refilled after assignment, non-random subset, unlinked or unverifiable rosters, open batches).
2. **One declared element.**  ``changed_element`` text names exactly one element class among
   ``copy`` (opening line, caption, language), ``cta``, ``media`` (image / video / attachment) and
   ``destination`` (edition, landing page, offer).  Phrases such as "also reports a CTA difference"
   or "different PDF edition and destination" add a class.
3. **Ads agree.**  The arm ads (``ads`` table) differ in no element class beyond the declared one;
   a differing class the rows say is held fixed (or never mention) breaks isolation.
4. **Both arms present** with at least one delivery each.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from campaign_agent.data import DataStore

COPY, CTA, MEDIA, DEST = "copy", "cta", "media", "destination"

CLEAN_RE = re.compile(r"at random|randomi[sz]ed|mutually exclusive|disjoint|deduplication|no replacements|"
                      r"preassigned|one eligible assignment per subject", re.I)
CONTAM_RE = re.compile(
    r"cannot clear|cannot be joined|never used|also paced|replenished|overlap|legacy|only households|"
    r"repeat shoppers|no cross-list|has not been signed|unlinked|do not share|still open|migrated|"
    r"within each delivery only|recorded separately|browser sessions|"
    r"already exposed|additional device assignment|general .{0,20}pool|not signed off", re.I)

_ELEMENT_RES = (
    (COPY, re.compile(r"opening line|caption adds|primary ad copy language|"
                      r"written in different languages|wording|headline", re.I)),
    (CTA, re.compile(r"CTA changed|CTA difference|button (?:changed|text)|label changed", re.I)),
    (MEDIA, re.compile(r"attachment changed|image changed|video changed|media changed|product image|"
                       r"opening shot|thumbnail", re.I)),
    (DEST, re.compile(r"destination|PDF edition|landing page|offer changed|price changed", re.I)),
)
# the ``changed_element`` text names several sub-changes of the media in one sentence
MULTI_RE = re.compile(r"changed in both|both .{0,40} and ", re.I)


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\u2019", "'").strip()).lower()


@dataclass(frozen=True, slots=True)
class Isolation:
    comparison_id: str
    isolated: bool
    assignment_clean: bool
    declared: frozenset[str]
    ad_diffs: frozenset[str]
    reasons: tuple[str, ...] = field(default=())

    @property
    def element(self) -> str | None:
        both = self.declared | self.ad_diffs
        return next(iter(both)) if self.isolated and len(both) == 1 else None


PRESENTATION_RE = re.compile(r"changed the presentation", re.I)


def declared_elements(texts: list[str]) -> tuple[set[str], bool]:
    """(element classes named by the ``changed_element`` rows, whether a sentence lists several changes)."""
    found: set[str] = set()
    multi = False
    for t in texts:
        # quoted copy text is evidence, not a description of the change
        t = re.sub(r"[\u201c\"][^\u201d\"]*[\u201d\"]", " ", t)
        for name, rx in _ELEMENT_RES:
            if rx.search(t):
                found.add(name)
        if MULTI_RE.search(t):
            multi = True
    return found, multi


def arm_ads(store: DataStore, rows: list) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in rows:
        d = store.delivery(r.delivery_id)
        out.setdefault(r.arm_id, set())
        if d is not None:
            out[r.arm_id].add(d.ad_id)
    return out


def ad_differences(store: DataStore, ads_by_arm: dict[str, set[str]]) -> set[str]:
    """Element classes in which the arms' ads differ (copy / cta / media_path)."""
    arms = [a for a in ads_by_arm.values() if a]
    if len(arms) < 2:
        return set()
    sig: list[dict[str, set[str]]] = []
    for ids in arms:
        s = {COPY: set(), CTA: set(), MEDIA: set()}
        for ad_id in ids:
            ad = store.ad(ad_id)
            if ad is None:
                continue
            s[COPY].add(_norm(ad.ad_copy))
            s[CTA].add(_norm(ad.cta))
            s[MEDIA].add(_norm(ad.media_path))
        sig.append(s)
    return {k for k in (COPY, CTA, MEDIA) if any(sig[0][k] != x[k] for x in sig[1:])}


def classify(store: DataStore, comparison_id: str, rows: list | None = None) -> Isolation:
    rows = rows if rows is not None else store.ab_test(comparison_id)
    reasons: list[str] = []
    if not rows:
        return Isolation(comparison_id, False, False, frozenset(), frozenset(), ("comparison not recorded",))
    methods = [r.assignment_method for r in rows]
    contam = [m for m in methods if CONTAM_RE.search(m)]
    unclean = [m for m in methods if not CLEAN_RE.search(m)]
    clean = not contam and not unclean
    if contam:
        reasons.append("assignment contaminated")
    elif unclean:
        reasons.append("assignment not verified as a clean split")
    arms = {r.arm_id for r in rows}
    if len(arms) < 2:
        reasons.append("fewer than two arms")
    declared, multi = declared_elements([r.changed_element for r in rows])
    if multi:
        reasons.append("several changes inside one element")
    diffs = ad_differences(store, arm_ads(store, rows))
    # "the planned comparison changed the presentation" is generic: unless the copy (or language)
    # explains it, it is a change to what the media shows (e.g. the opening video segment)
    if any(PRESENTATION_RE.search(r.changed_element) for r in rows) and COPY not in (declared | diffs):
        declared = declared | {MEDIA}
    if len(declared | diffs) != 1:
        reasons.append(f"changed elements: declared {sorted(declared) or 'none'}, ads differ in {sorted(diffs) or 'none'}")
    elements = declared | diffs
    ok = clean and len(arms) >= 2 and not multi and len(elements) == 1
    return Isolation(comparison_id, ok, clean, frozenset(declared), frozenset(diffs), tuple(reasons))


CAVEAT_RE = re.compile(
    r"no single element|not isolated|compare the full ads?|full[- ]ads?|whole ads?|full creatives?|"
    r"not credit|no credit|cannot credit|can't credit|does not isolate|doesn't isolate|not a clean|"
    r"changed together|as tested|both .{0,40} changed|directional only|treat as directional|contaminated|unverified|not clean|cannot be credited",
    re.I)
