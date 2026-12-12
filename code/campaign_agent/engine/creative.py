"""Deterministic creative-recommendation candidates (``creative_recommendations_json``).

``creative_candidates(store, request, constraints, plan, pairs, proposed=None) -> list[dict]``

Each entry has the published shape ``{ad_variant_id | null, element, proposed_change, reference?,
reason?, source_id?}`` plus the internal ``source_ids`` list (records to cite; the pipeline adds a
cited evidence ref for each and strips the key).  A ``null`` ``ad_variant_id`` is a new idea with no
base variant.  Everything is derived from data (video segment windows, ad copy, peer ads, briefs); no
model is involved.  A later multimodal stage (issue #25) can enrich the structured candidates --
see :class:`CreativeCandidate` (``kind``, ``needs_visual``, ``evidence``) and
:func:`creative_candidates_detailed`.

When is a recommendation emitted?  (calibrated on the 37 sample plans)
---------------------------------------------------------------------
All 7 sample plans with creative recommendations (case_01, 30, 32, 33, 34, 636, 637) also carry a
*proposed* test, and none of the 30 samples with ``[]`` does, so a recommendation accompanies the
element a proposed test varies (:func:`creative_candidates` takes the pipeline's ``proposed`` list;
called without it, it asks ``test_design.propose_tests`` itself).  Additional triggers, which no
sample exercises either way:

``video``      the request asks for a timestamp / the ``video_segment_analysis`` archetype and the ad has
               visible segment windows -> strongest window moved to the opening (``00:04–00:07.8``)
``peer``       ``peer_creative_idea`` (or a named peer brand) -> a line inspired by the peer ad, cited as
               a flagged peer record, with the comparability verdict in the reason
``brief``      the request asks for a *new* creative ("a brief for one new still-image ad") -> entries with a
               null ad id for scene, headline/copy and CTA built from the campaign brief and the best
               performing copy / CTA
``keep``       ``placement_approval_creative`` ("what exactly should we keep visible") -> keep the required
               creative on the funded ad
``apply``      ``apply_proposed_edit`` / ``creative_edit_credit_claim`` -> keep or apply the compared element
               only when the completed comparison isolates it

Element routing for a proposed test (:func:`classify_subject`): an opening / scene / shot on an ad with
segment windows -> ``video``; a sentence / wording / line / instruction / CTA -> ``copy`` (reference = the
exact existing line, element named by its position -- "second sentence of the copy" -- replacement borrowed
from the best-performing sibling variant's copy when one carries the idea); a still-image detail (cup count,
crop, background) -> ``image`` (reference = the media file; a vision model must describe the detail).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from campaign_agent.data import DataStore
from campaign_agent.data.models import Ad, Request
from campaign_agent.engine import peers as peers_mod
from campaign_agent.engine import video as video_mod
from campaign_agent.engine.metrics import PairMetrics

MAX_ENTRIES = 3

# --------------------------------------------------------------------------
# structured candidate
# --------------------------------------------------------------------------
KIND_VIDEO = "video_window"
KIND_COPY = "copy_edit"
KIND_IMAGE = "image_edit"
KIND_PEER = "peer_idea"
KIND_NEW_SCENE = "new_creative_scene"
KIND_NEW_COPY = "new_creative_copy"
KIND_NEW_CTA = "new_creative_cta"
KIND_KEEP = "keep_required"
KIND_APPLY = "apply_edit"


@dataclass(slots=True)
class CreativeCandidate:
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None
    source_ids: list[str] = field(default_factory=list)
    # ---- structured context for a later (LLM) stage; never written to the output ----------------
    kind: str = KIND_COPY
    needs_visual: bool = False  # a vision model should describe the referenced frame / image detail
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json(self, internal: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {"ad_variant_id": self.ad_variant_id, "element": self.element,
                             "proposed_change": self.proposed_change}
        if self.reference:
            d["reference"] = self.reference
        if self.reason:
            d["reason"] = self.reason
        if self.source_id:
            d["source_id"] = self.source_id
        if internal:
            d["source_ids"] = list(dict.fromkeys(self.source_ids + ([self.source_id] if self.source_id else [])))
        return d


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
_AD_RE = re.compile(r"\bad_\d+\b")
_ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]


def _lines(copy: str | None) -> list[str]:
    """Sentences / lines of an ad copy, in order (newline or sentence boundary)."""
    out: list[str] = []
    for chunk in re.split(r"\n+", copy or ""):
        out += [p.strip() for p in re.split(r"(?<=[.!?])\s+", chunk) if p.strip()]
    return out


def _better(request: Request, a: PairMetrics, b: PairMetrics) -> bool:
    """True when ``a`` beats ``b`` on the request's primary metric (ties: not better)."""
    if a.primary.value is None:
        return False
    if b.primary.value is None:
        return True
    return a.primary.value < b.primary.value if request.objective == "cost_per_outcome" \
        else a.primary.value > b.primary.value


def _ranked_ads(request: Request, plan: Any, pairs: Sequence[PairMetrics]) -> list[str]:
    """Ad ids: funded first (allocation order), then by primary metric, then the rest."""
    out = [a.ad_id for a in plan.allocations]
    known = [p for p in pairs if p.primary.value is not None]
    sign = 1 if request.objective == "cost_per_outcome" else -1
    out += [p.ad_id for p in sorted(known, key=lambda p: (sign * p.primary.value, p.scope_id, p.ad_id))]
    out += [p.ad_id for p in pairs]
    return list(dict.fromkeys(out))


def _proposed_ad_ids(proposed: Sequence[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    for entry in proposed:
        for arm in entry.get("arms", []) or []:
            ids += _AD_RE.findall(str(arm))
    return list(dict.fromkeys(ids))


def _subject_text(request: Request, constraints: Any, proposed: Sequence[dict[str, Any]]) -> str:
    """Text naming the element under test: proposal ``varied`` / arms first, then the draft question,
    then the request."""
    own: list[str] = []
    for entry in proposed:
        own += [str(v) for v in entry.get("varied", []) or []]
        own += [str(a) for a in entry.get("arms", []) or []]
    parts = ["; ".join(own)] if own else []
    draft = getattr(constraints, "draft_test_question", None)
    if draft:
        parts.append(draft)
    parts.append(request.question)
    return " | ".join(parts)


_VIDEO_RX = re.compile(
    r"opening (?:shot|scene|cut|edit)|opening(?! line| sentence| copy| message)|first[- ](?:flavor )?shot|first seconds|"
    r"booth cut|\bscene\b|timestamp|selector|\bvideo\b|\bcut\b|\bclip\b|\bshot\b", re.I)
_COPY_RX = re.compile(
    r"sentence|wording|opening line|first line|\bline\b|copy|caption|instruction|verification|\bmessage\b|\bcta\b|"
    r"call to action|headline|\bcue\b|check|qualif", re.I)
_IMAGE_RX = re.compile(r"\bcups?\b|crop|\bstill\b|image|photo|framing|composition|background|product shot", re.I)


def classify_subject(text: str, ad: Ad | None, has_segments: bool) -> str:
    """``'video' | 'copy' | 'image'`` for the element a test varies, given the base ad."""
    is_video = bool(ad and (ad.media_path or "").lower().endswith((".mp4", ".mov", ".webm", ".m4v")))
    first = text.split(" | ")[0]  # the proposal's own words weigh most
    for t in (first, text):
        if re.search(r"opening line|first line|opening sentence|opening copy", t, re.I):
            return "copy"
        if _VIDEO_RX.search(t) and (is_video or has_segments):
            return "video"
        if _IMAGE_RX.search(t) and ad is not None and not is_video:
            return "image"
        if _COPY_RX.search(t):
            return "copy"
    return "video" if has_segments else "copy"


# --------------------------------------------------------------------------
# video
# --------------------------------------------------------------------------
def _video_candidate(store: DataStore, request: Request, ad_id: str, analysis: video_mod.AdVideoAnalysis
                     ) -> CreativeCandidate | None:
    late, opening = analysis.strongest_late, analysis.opening
    top = analysis.strongest
    if top is None:
        return None
    ev = {"ad_id": ad_id, "analysis": analysis.to_json()}
    if late is not None and opening is not None and late.cta_per_100 is not None and opening.cta_per_100 is not None \
            and late.cta_per_100 > opening.cta_per_100 and late is top:
        reason = (f"The {late.window} window drew {late.cta_clicks} CTA clicks from {late.playbacks_at_start} playbacks "
                  f"at its start ({late.cta_per_100:.2f} per 100) against {opening.cta_per_100:.2f} per 100 in the "
                  f"opening ({opening.window}). That gives us a shot to test up front.")
        change = f"Open with the {late.window} footage, the window with the highest CTA rate."
        return CreativeCandidate(
            ad_id, "opening shot", change, late.window, reason, late.segment_ids[0],
            [ad_id, *late.segment_ids, *opening.segment_ids], KIND_VIDEO, True,
            {**ev, "window": late.to_json(), "opening": opening.to_json()})
    if opening is None:  # windows never start at 0 (a late clip of a long video): compare with the weakest
        weak = analysis.weakest
        extra = (f" against {weak.cta_per_100:.2f} per 100 in {weak.window}"
                 if weak is not None and weak is not top and weak.cta_per_100 is not None else "")
        reason = (f"The {top.window} window drew {top.cta_clicks} CTA clicks from {top.playbacks_at_start} playbacks at "
                  f"its start ({top.cta_per_100:.2f} per 100){extra}.")
        return CreativeCandidate(
            ad_id, "opening shot", f"Open with the {top.window} footage, the strongest reported window.", top.window,
            reason, top.segment_ids[0], [ad_id, *top.segment_ids], KIND_VIDEO, True, {**ev, "window": top.to_json()})
    # the opening is already the strongest window (or there is no later window): keep it
    base = opening
    reason = (f"The {base.window} window already draws the most CTA clicks per 100 playbacks "
              f"({base.cta_per_100:.2f})." if base.cta_per_100 is not None else "The opening window has no CTA count.")
    return CreativeCandidate(
        ad_id, "opening shot", "Keep the current opening.", base.window, reason, base.segment_ids[0],
        [ad_id, *base.segment_ids], KIND_VIDEO, False, {**ev, "window": base.to_json()})


def _pick_video(request: Request, ranked: Sequence[str], analyses: Sequence[video_mod.AdVideoAnalysis],
                prefer: Sequence[str]) -> video_mod.AdVideoAnalysis | None:
    by_ad = {a.ad_id: a for a in analyses}
    for ad_id in [*prefer, *ranked]:
        if ad_id in by_ad:
            return by_ad[ad_id]
    return analyses[0] if analyses else None


# --------------------------------------------------------------------------
# copy
# --------------------------------------------------------------------------
_COPY_KEYS: list[tuple[str, str]] = [
    (r"starter[- ]test", r"starter[- ]tests?"),
    (r"verif|expected|compare|check|confirm", r"verif|expected|compare|check|confirm"),
    (r"tests?\b", r"test"),
    (r"deliver", r"deliver"),
    (r"size", r"size"),
    (r"compatib", r"compatib"),
    (r"cost|price", r"cost|price|\$|₹"),
    (r"rewards?", r"reward"),
    (r"pin[- ]?code", r"pin[- ]?code"),
    (r"booking|book", r"book"),
    (r"qualif|four", r"qualif|four|lines"),
]


def _subject_key(text: str) -> str | None:
    """Line regex for the idea under test: the proposal's own words first, then the draft / request."""
    for t in (text.split(" | ")[0].lower(), text.lower()):
        for trigger, line_rx in _COPY_KEYS:
            if re.search(trigger, t):
                return line_rx
    return None


def _ordinal_element(index: int, total: int) -> str:
    if index == 0 and total > 1:
        return "opening line"
    if index < len(_ORDINALS):
        return f"{_ORDINALS[index]} sentence of the copy"
    return "copy"


def _sibling_line(store: DataStore, request: Request, base: Ad, key: str | None, ranked: Sequence[str],
                  like: str | None = None) -> tuple[str, str] | None:
    """A line of another client variant's copy that carries the idea (``key`` regex).  With ``like`` (the
    line being replaced) the closest-length candidate wins -- a swap keeps the layout -- else the
    best-performing variant's.  ``(ad_id, line)``."""
    if not key:
        return None
    mine = {ln.lower() for ln in _lines(base.ad_copy)}
    ads = {a.ad_id: a for a in store.ads(request.campaign_id, include_peer=False)}
    order = [i for i in ranked if i in ads] + [i for i in sorted(ads) if i not in ranked]
    found: list[tuple[int, str, str]] = []
    for pos, ad_id in enumerate(order):
        if ad_id == base.ad_id:
            continue
        for line in _lines(ads[ad_id].ad_copy):
            if re.search(key, line, re.I) and line.lower() not in mine:
                found.append((pos, ad_id, line))
    if not found:
        return None
    if like:
        found.sort(key=lambda t: (abs(len(t[2]) - len(like)), t[0], t[1]))
    else:
        found.sort(key=lambda t: (t[0], t[1]))
    return found[0][1], found[0][2]


def _copy_candidate(store: DataStore, request: Request, ad: Ad, subject: str, ranked: Sequence[str]
                    ) -> CreativeCandidate:
    key = _subject_key(subject)
    lines = _lines(ad.ad_copy)
    if re.search(r"\bcta\b|call to action", subject.split(" | ")[0], re.I) and ad.cta:
        return CreativeCandidate(
            ad.ad_id, "CTA", f"Test a revised call to action against “{ad.cta}”.", ad.cta,
            "The comparison varies the call to action only.", ad.ad_id, [ad.ad_id], KIND_COPY)
    idx = next((i for i, ln in enumerate(lines) if key and re.search(key, ln, re.I)), None)
    if idx is None and lines and re.search(r"opening line|first line|opening sentence|opening copy|new opening",
                                           subject, re.I):
        idx = 0
    sib = _sibling_line(store, request, ad, key, ranked, like=lines[idx] if idx is not None else None)
    if idx is not None:
        element = _ordinal_element(idx, len(lines))
        ref = lines[idx]
        if sib:
            change = f"Replace the {element} with the line that {sib[0]} runs: “{sib[1]}”"
            reason = f"{sib[0]} already carries this idea in its copy."
            ids = [ad.ad_id, sib[0]]
        else:
            change = f"Rewrite the {element} so it names the exact step the viewer must complete."
            reason = "The current line does not name the step to complete."
            ids = [ad.ad_id]
        return CreativeCandidate(ad.ad_id, element, change, ref, reason, ad.ad_id, ids, KIND_COPY)
    if sib:
        return CreativeCandidate(
            ad.ad_id, "primary copy", f"Lead with “{sib[1]}”", None,
            f"{sib[0]} carries the idea and {ad.ad_id}'s copy does not.", sib[0], [ad.ad_id, sib[0]], KIND_COPY)
    first = lines[0] if lines else None
    return CreativeCandidate(
        ad.ad_id, "primary copy", "Test one revised line of the copy and keep everything else fixed.", first,
        "The request calls for a copy test; the element is not named in the copy.", ad.ad_id, [ad.ad_id], KIND_COPY)


# --------------------------------------------------------------------------
# image
# --------------------------------------------------------------------------
def _media_candidate(ad: Ad, proposed: Sequence[dict[str, Any]]) -> CreativeCandidate:
    """Edit of a visual element of an image or of a video without usable segment windows.  The element
    comes from the proposal; the reference is the media file (a vision model must describe the detail)."""
    video = (ad.media_path or "").lower().endswith((".mp4", ".mov", ".webm", ".m4v"))
    varied = next((str(v) for e in proposed for v in (e.get("varied") or [])), None)
    element = varied or ("cut" if video else "image detail")
    media = ad.media_path or None
    noun = re.sub(r"^(?:different|the)\s+", "", element)
    what = "cut" if video else "still"
    return CreativeCandidate(
        ad.ad_id, element, f"Make a version of the {what} that changes only the {noun}; keep the rest of the "
        "creative, caption and offer.", media,
        "The request calls for an isolated change of one visual element.", ad.ad_id, [ad.ad_id],
        KIND_VIDEO if video else KIND_IMAGE, True, {"media_path": media})


# --------------------------------------------------------------------------
# peers
# --------------------------------------------------------------------------
def _peer_requested(request: Request, constraints: Any, peer_ads: Sequence[Ad]) -> bool:
    arch = set(getattr(constraints, "archetypes", []) or [])
    if "peer_creative_idea" in arch or getattr(constraints, "peer_brand", None):
        return True
    q = request.question.lower()
    return any(a.brand and a.brand.lower() in q for a in peer_ads)


def _peer_candidate(store: DataStore, request: Request, constraints: Any, base_ad: str | None
                    ) -> CreativeCandidate | None:
    peer_ads = [a for a in store.ads(request.campaign_id) if a.ad_source == "peer"]
    if not peer_ads:
        return None
    q = request.question.lower()
    named = [a for a in peer_ads if a.brand and a.brand.lower() in q]
    brand = getattr(constraints, "peer_brand", None)
    if brand:
        named = [a for a in peer_ads if a.brand.lower() == brand.lower()] or named
    assessments = peers_mod.assess_case_peers(store, request, constraints)
    ideas = peers_mod.peer_ideas_for_case(store, request, constraints, assessments)
    if named:
        ideas = [i for i in ideas if i.brand in {a.brand for a in named}] or ideas
    if not ideas:
        return None
    hint = request.question.lower()

    def score(i: peers_mod.PeerIdea) -> tuple[int, int]:
        copy = (store.ad(i.peer_ad_id).ad_copy or "").lower()
        in_hint = sum(1 for w in re.findall(r"free delivery|rewards?|returns?|delivery|discount|offer|pickup", hint)
                      if w in copy)
        return (-in_hint, 0 if i.peer_delivery_id else 1)

    idea = sorted(ideas, key=score)[0]
    verdict = peers_mod.best_assessment_for_ad(assessments, idea.peer_ad_id)
    if verdict is not None and verdict.comparable:
        why = (f"{idea.brand}'s {idea.peer_ad_id} ({idea.angle}) ran with a comparable goal, audience and window, "
               f"so its result can inform the test.")
    elif verdict is not None:
        why = (f"{idea.brand}'s {idea.peer_ad_id} is only an idea: its closest delivery {verdict.delivery_id} is not "
               f"a fair benchmark ({'; '.join(verdict.reasons)}).")
    else:
        why = f"{idea.brand}'s {idea.peer_ad_id} is a peer ad; its results are not a benchmark for this client."
    ids = [i for i in (base_ad, *idea.source_ids) if i]
    if verdict is not None and verdict.delivery_id not in ids:
        ids.append(verdict.delivery_id)
    change = (f"Test one {idea.angle} line modelled on {idea.brand}'s “{idea.detail}” that the client can actually "
              f"offer.")
    return CreativeCandidate(
        base_ad, idea.element, change, idea.detail, why, idea.peer_ad_id, ids, KIND_PEER, bool(idea.media_path),
        {"peer_ad_id": idea.peer_ad_id, "peer_media": idea.media_path,
         "assessments": [a.to_json() for a in assessments if a.ad_id == idea.peer_ad_id]})


# --------------------------------------------------------------------------
# new creative brief
# --------------------------------------------------------------------------
_NEW_CREATIVE_RX = re.compile(
    r"\ba brief for\b|\bnew (?:still|video|image|creative|ad|still-image)\b|\bone new\b|design creates a new|\bmake a new\b",
    re.I)
_SECTION_RE = re.compile(r"^## What the campaign is about\s*\n+(.+?)(?:\n## |\Z)", re.S | re.M)


def _brief_goal(store: DataStore, campaign_id: str) -> str:
    try:
        text = store.brief(campaign_id)
    except KeyError:
        return ""
    m = _SECTION_RE.search(text)
    return " ".join((m.group(1) if m else "").split())


def _brief_candidates(store: DataStore, request: Request, constraints: Any, plan: Any, pairs: Sequence[PairMetrics],
                      ranked: Sequence[str], peer_idea: CreativeCandidate | None) -> list[CreativeCandidate]:
    best_id = ranked[0] if ranked else None
    best = store.ad(best_id) if best_id else None
    goal = _brief_goal(store, request.campaign_id)
    scopes = [s for s in store.scopes(request.case_id) if s.eligible] or store.scopes(request.case_id)
    audience = scopes[0].audience if scopes else ""
    place = scopes[0].region or scopes[0].country if scopes else ""
    ids = [i for i in (best_id,) if i]
    media_kind = "video" if best and (best.media_path or "").lower().endswith(".mp4") else "image"
    if re.search(r"video|clip|reel", request.question, re.I):
        media_kind = "video"
    elif re.search(r"still|image|photo", request.question, re.I):
        media_kind = "image"
    borrow = f" Borrow the detail from {peer_idea.source_id}: {peer_idea.reference}" if peer_idea and peer_idea.reference else ""
    scene = CreativeCandidate(
        None, f"{media_kind} scene",
        f"Show {audience or 'the target audience'}{f' in {place}' if place else ''} at the moment the offer matters: "
        f"{goal.rstrip('.')}.{borrow}",
        None, "Scene follows the campaign brief and the audience of the eligible placement.",
        None, [*ids, *(peer_idea.source_ids if peer_idea else [])], KIND_NEW_SCENE, True,
        {"brief_goal": goal, "audience": audience})
    out = [scene]
    if best and best.ad_copy:
        line = _lines(best.ad_copy)[0]
        out.append(CreativeCandidate(
            None, "headline and copy", f"Lead with the message of the best-performing copy: “{line}”", line,
            f"{best.ad_id} has the best result among the ads shown to this audience.", best.ad_id, ids,
            KIND_NEW_COPY))
    if best and best.cta:
        out.append(CreativeCandidate(
            None, "call to action", f"Use the “{best.cta}” call to action.", best.cta,
            f"{best.ad_id}, the best-performing variant, uses this call to action.", best.ad_id, ids, KIND_NEW_CTA))
    return out


# --------------------------------------------------------------------------
# keep required creative / completed comparison
# --------------------------------------------------------------------------
def _keep_candidate(store: DataStore, request: Request, constraints: Any, ranked: Sequence[str]
                    ) -> CreativeCandidate | None:
    required = getattr(constraints, "required_creative", None)
    if not required or not ranked:
        return None
    ad_id = ranked[0]
    return CreativeCandidate(
        ad_id, "required creative", f"Keep the {required} visible in the shipped creative.", required,
        "Placement approval requires it, so any edit must preserve it.", ad_id, [ad_id], KIND_KEEP, True,
        {"required_creative": required})


def _apply_candidate(request: Request, comparisons: Sequence[Any]) -> CreativeCandidate | None:
    for c in comparisons:
        win = getattr(c, "winner_ad_id", None)
        if getattr(c, "isolated", False) and win and getattr(c, "varied", ()):
            element = c.varied[0]
            return CreativeCandidate(
                win, element, f"Apply the tested change ({element}); the clean comparison isolates it.", None,
                f"{c.comparison_id} changed only this element and {win}'s arm won.", c.comparison_id,
                [c.comparison_id, win], KIND_APPLY, False, {"comparison_id": c.comparison_id})
    return None


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------
def _wants_video(constraints: Any) -> bool:
    arch = set(getattr(constraints, "archetypes", []) or [])
    return bool(getattr(constraints, "asks_for_timestamp", False) or "video_segment_analysis" in arch)


def _dedupe(cands: Iterable[CreativeCandidate]) -> list[CreativeCandidate]:
    seen: set[tuple[str | None, str]] = set()
    out: list[CreativeCandidate] = []
    for c in cands:
        k = (c.ad_variant_id, c.element)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out[:MAX_ENTRIES]


def creative_candidates_detailed(
    store: DataStore,
    request: Request,
    constraints: Any,
    plan: Any,
    pairs: Sequence[PairMetrics],
    proposed: Sequence[dict[str, Any]] | None = None,
    comparisons: Sequence[Any] = (),
) -> list[CreativeCandidate]:
    """Structured candidates (see module docstring for the emission rules)."""
    if proposed is None:
        try:
            from campaign_agent.engine.test_design import propose_tests

            proposed = propose_tests(store, request, constraints, plan, list(pairs))
        except Exception:  # a missing / failing designer only removes the proposal trigger
            proposed = []
    proposed = list(proposed or [])
    arch = set(getattr(constraints, "archetypes", []) or [])
    ranked = _ranked_ads(request, plan, pairs)
    out: list[CreativeCandidate] = []
    q_ads = _proposed_ad_ids(proposed)
    base_id = (q_ads or ranked or [None])[0]
    base = store.ad(base_id) if base_id else None

    analyses = video_mod.analyze_case_video(store, request)
    peer_ads = [a for a in store.ads(request.campaign_id) if a.ad_source == "peer"]
    new_creative = bool(_NEW_CREATIVE_RX.search(request.question))

    # ---- new creative brief ------------------------------------------------------------------------
    if new_creative:
        peer = _peer_candidate(store, request, constraints, None) if (peer_ads and _peer_requested(
            request, constraints, peer_ads)) else None
        out += _brief_candidates(store, request, constraints, plan, pairs, ranked, peer)
        return _dedupe(out)

    # ---- peer idea ---------------------------------------------------------------------------------
    if _peer_requested(request, constraints, peer_ads) and peer_ads and (proposed or "peer_creative_idea" in arch):
        pc = _peer_candidate(store, request, constraints, base_id or (ranked[0] if ranked else None))
        if pc:
            out.append(pc)

    # ---- video window / copy / image ----------------------------------------------------------------
    if (proposed or _wants_video(constraints)) and not out:
        seg_ads = {a.ad_id for a in analyses}
        wants_video = _wants_video(constraints) and bool(analyses)
        subject = _subject_text(request, constraints, proposed)
        kind = classify_subject(subject, base, base_id in seg_ads) if proposed else "video"
        if wants_video:
            kind = "video"
        if kind == "video":
            an = _pick_video(request, ranked, analyses, q_ads)
            if an is not None and (wants_video or an.ad_id == base_id or not proposed):
                c = _video_candidate(store, request, an.ad_id, an)
                if c:
                    out.append(c)
            elif base is not None:
                out.append(_media_candidate(base, proposed))
        elif proposed and base is not None:
            out.append(_media_candidate(base, proposed) if kind == "image"
                       else _copy_candidate(store, request, base, subject, ranked))

    # ---- keep required creative -------------------------------------------------------------------
    if "placement_approval_creative" in arch and not out:
        k = _keep_candidate(store, request, constraints, ranked)
        if k:
            out.append(k)

    # ---- apply / credit a completed comparison -----------------------------------------------------
    if ({"apply_proposed_edit", "creative_edit_credit_claim"} & arch) and not out:
        a = _apply_candidate(request, comparisons)
        if a:
            out.append(a)
    return _dedupe(out)


def creative_candidates(
    store: DataStore,
    request: Request,
    constraints: Any,
    plan: Any,
    pairs: Sequence[PairMetrics],
    proposed: Sequence[dict[str, Any]] | None = None,
    comparisons: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """``creative_recommendations_json`` entries (with the internal ``source_ids`` key)."""
    return [c.to_json(internal=True) for c in
            creative_candidates_detailed(store, request, constraints, plan, pairs, proposed, comparisons)]


def make_creative_fn(store: DataStore | None = None) -> Callable[[Any], list[dict[str, Any]]]:
    """Callable for ``PipelineHooks(creative_fn=...)`` -- it receives the pipeline's pending ``PlanResult``.

    Wiring (one line)::

        PipelineHooks(creative_fn=make_creative_fn())

    The pipeline does not hand its store to ``creative_fn``, so the returned callable opens its own
    read-only :class:`DataStore` lazily (cached; call ``fn.close()`` to release it) unless ``store`` is given.
    Failures are not swallowed here: the pipeline owns the error policy.
    """
    holder: dict[str, DataStore | None] = {"store": store}
    owned = store is None

    def creative_fn(result: Any) -> list[dict[str, Any]]:
        st = holder["store"]
        if st is None:
            st = holder["store"] = DataStore()
        return creative_candidates(st, result.request, result.constraints, result.plan, result.pairs,
                                   result.proposed, getattr(result, "comparisons", ()))

    def close() -> None:
        if owned and holder["store"] is not None:
            holder["store"].close()
            holder["store"] = None

    creative_fn.close = close  # type: ignore[attr-defined]
    return creative_fn
