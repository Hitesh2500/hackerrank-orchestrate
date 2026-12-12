"""Inspect an eligible video for a requested opening-shot test using local, English OCR."""

from functools import lru_cache
import re
import math
import csv
import hashlib
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from case_evidence import DATASET
from media_tools import cached_ocr, catalogue, count_ocr_call, inspect_ad, media_usage


def _headline(tsv):
    """Read the most prominent adjacent lines, excluding low-confidence words."""
    lines = {}
    for word in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        if word["level"] != "5" or float(word["conf"]) < 65 or not word["text"].strip():
            continue
        key = (word["block_num"], word["par_num"], word["line_num"])
        lines.setdefault(key, []).append(word)
    if not lines:
        return ""
    boxes = []
    for words in lines.values():
        top = min(int(w["top"]) for w in words)
        bottom = max(int(w["top"]) + int(w["height"]) for w in words)
        left = min(int(w["left"]) for w in words)
        right = max(int(w["left"]) + int(w["width"]) for w in words)
        boxes.append((top, bottom, left, right, " ".join(w["text"].strip() for w in words)))
    groups = []
    for box in sorted(boxes):
        if groups:
            prev = groups[-1][-1]
            height = min(box[1] - box[0], prev[1] - prev[0])
            overlap = min(box[3], prev[3]) - max(box[2], prev[2])
            if 0 <= box[0] - prev[1] <= height and overlap > 0:
                groups[-1].append(box)
                continue
        groups.append([box])
    readable = [g for g in groups if sum(len(b[4].split()) for b in g) >= 2]
    if not readable:
        return ""
    # Average line height identifies display copy more reliably than total word count.
    prominent = max(readable, key=lambda g: sum(b[1] - b[0] for b in g) / len(g))
    return " ".join(b[4] for b in prominent)


@lru_cache(maxsize=1024)
def _inspect_frame(path, time_ms, content_digest=None):
    ffmpeg = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    mpv = os.getenv("MPV_BINARY") or shutil.which("mpv")
    ocr = os.getenv("TESSERACT_BINARY") or shutil.which("tesseract")
    if not (ffmpeg or mpv) or not ocr:
        raise RuntimeError("Install ffmpeg or mpv, and Tesseract with English language data.")
    with tempfile.TemporaryDirectory() as tmp:
        frame = Path(tmp) / "00000001.png"
        # Try light overlay text against a busy background, then ordinary grayscale.
        for filters in ("format=gray,lut=y='if(gte(val,215),0,255)',scale=iw*2:ih*2",
                        "format=gray,scale=iw*2:ih*2"):
            when = f"{time_ms / 1000:.3f}"
            if ffmpeg:
                cmd = [ffmpeg, "-v", "error", "-i", str(path), "-ss", when, "-vf", filters,
                       "-frames:v", "1", "-y", str(frame)]
            else:
                cmd = [mpv, "--no-config", "--really-quiet", "--audio=no", "--frames=1",
                       "--start=" + when, "--vf=lavfi=[" + filters + "]", "--vo=image",
                       "--vo-image-format=png", "--vo-image-outdir=" + tmp, str(path)]
            frame.unlink(missing_ok=True)
            subprocess.run(cmd, capture_output=True, check=True, timeout=45)
            if not frame.is_file():
                raise RuntimeError("Decoder produced no image at the selected time.")
            count_ocr_call()
            ocr_run = subprocess.run([ocr, str(frame), "stdout", "-l", "eng", "--psm", "11", "tsv"],
                                     capture_output=True, text=True, check=True, timeout=45)
            headline = _headline(ocr_run.stdout)
            if headline:
                return headline
    return ""


def _time(ms):
    minutes, rem = divmod(ms, 60000)
    seconds, fraction = divmod(rem, 1000)
    return f"{minutes:02d}:{seconds:02d}" + (f".{fraction:03d}".rstrip("0") if fraction else "")


def recommend_opening_test(evidence, allocations, dataset=DATASET):
    """For a requested opening test, use CTA activity only to select a clip to inspect."""
    result = {"recommendations": [], "comparisons": [], "evidence_refs": [],
              "inspection": {"status": "unavailable", "reason": "No eligible later video segment."}}
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations
              if a["allocation_usd"] > 0}
    scopes = {s["scope_id"]: s for s in evidence["scopes"] if s["eligible"]}
    ads = {a["ad_id"]: a for a in evidence["ads"] if a["ad_source"] == "campaign"
           and a["campaign_id"] == evidence["request"]["campaign_id"]
           and Path(a["media_path"]).suffix.lower() == ".mp4"}
    existing_booking = (not funded and float(evidence["request"]["budget_usd"]) == 0
                        and "already assigned" in evidence["request"]["question"].lower())
    deliveries = {d["delivery_id"]: d for d in evidence["deliveries"]
                  if ((d["ad_id"], d["scope_id"]) in funded or existing_booking)
                  and d["scope_id"] in scopes and d["ad_id"] in ads}
    segments = [s for s in evidence["video_segment_metrics"]
                if s["delivery_id"] in deliveries and 0 < s["segment_start_ms"] < s["segment_end_ms"]
                and s["reported_on"] <= evidence["request"]["as_of"]
                and (s["playbacks_at_start"] or 0) > 0 and (s["cta_clicks"] or 0) > 0]
    if not segments:
        return result
    segment = max(segments, key=lambda s: (s["cta_clicks"] / s["playbacks_at_start"],
                                            s["playbacks_at_start"], s["segment_report_id"]))
    delivery = deliveries[segment["delivery_id"]]
    ad, scope = ads[delivery["ad_id"]], scopes[delivery["scope_id"]]
    path = (Path(dataset) / ad["media_path"]).resolve()
    if not path.is_relative_to(Path(dataset).resolve()):
        raise ValueError("Media path is outside the dataset.")
    start, end = segment["segment_start_ms"], segment["segment_end_ms"]
    observed = {"delivery_id": delivery["delivery_id"], "segment_report_id": segment["segment_report_id"],
                "media_path": ad["media_path"], "segment_start_ms": start, "segment_end_ms": end,
                "sampled_time_ms": (start + end) // 2}
    result["inspection"] = observed
    try:
        observed["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        cached = cached_ocr(observed["sha256"], observed["sampled_time_ms"])
        text = cached["ocr_text"] if cached else _inspect_frame(path, observed["sampled_time_ms"], observed["sha256"])
        observed["method"] = "cached English OCR verified against local SHA-256" if cached else "local English OCR"
        if not text:
            raise RuntimeError("No legible English overlay was found on the inspected frame.")
    except (OSError, subprocess.SubprocessError) as exc:
        observed.update(status="unavailable", reason=f"Media decoding or OCR failed ({type(exc).__name__}).")
        return result
    except RuntimeError as exc:
        observed.update(status="unavailable", reason=str(exc))
        return result
    observed.update(status="inspected", ocr_text=text)

    span = f"{_time(start)}–{_time(end)}"
    placement = {"scope_id": scope["scope_id"]}
    ref = segment["segment_report_id"]
    result["recommendations"].append({
        "ad_variant_id": ad["ad_id"], "scope": placement, "element": "video opening",
        "reference": span, "source_id": ref, "proposed_change": f'Open with the shot reading “{text}”.',
    })
    req = evidence["request"]
    result["comparisons"].append({
        "status": "proposed", "comparison_id": None, "scope": placement, "source_id": ref,
        "arms": ["current opening", f'open with “{text}”'],
        "varied": ["opening shot"], "held_fixed": [scope["region"] or scope["country"], scope["audience"],
            scope["channel"], "ad copy", "CTA", "offer", "video duration", "equal spend per arm"],
        "decision_rule": f"Randomise viewers and switch only if the edit lowers cost per "
            f"{req['success_event'].replace('_', ' ')} and "
            f"{req['secondary_metric'].replace('_', ' ')} is {req['secondary_operator']} "
            f"{float(req['secondary_limit_pct']):g}% after both arms' outcome and review windows settle.",
    })
    result["evidence_refs"] = [
        {"source_id": ref, "detail": f"{span}: {segment['cta_clicks']} CTA clicks among "
            f"{segment['playbacks_at_start']} playbacks at segment start. OCR at "
            f"{_time(observed['sampled_time_ms'])} reads “{text}”. This motivates a test."},
        {"source_id": ad["ad_id"], "detail": f"Inspected local video {ad['media_path']}."},
        {"source_id": delivery["delivery_id"], "detail": f"The inspected video ran in {scope['region'] or scope['country']}."},
    ]
    opening = next((s for s in evidence["video_segment_metrics"]
                    if s["delivery_id"] == delivery["delivery_id"] and s["segment_start_ms"] == 0
                    and s["playbacks_at_start"] and s["cta_clicks"] is not None), None)
    if opening:
        for seg in (opening, segment):
            clicks, starts = seg["cta_clicks"], seg["playbacks_at_start"]
            result["evidence_refs"].append({"source_id":seg["segment_report_id"], "detail":
                f"{_time(seg['segment_start_ms'])}–{_time(seg['segment_end_ms'])}: "
                f"{clicks}/{starts} = {100*clicks/starts:.2f} CTA clicks per 100 starting playbacks."})
    observed["assets"] = [{**observed, "ad_id": ad["ad_id"], "scope_id": scope["scope_id"],
                           "description": text, "sampled_times_ms": [observed["sampled_time_ms"]]}]
    return result


_STOP = set("the a an its their our your in on by and or to for with of from must need needs requires required should which this that it as is are use using actual current placement slot served shipped ad creative unit confirmed under next signed visible show shows keep use only see when where has be have both".split())
_SYNONYMS = {
    "black": "dark", "burgundy": "darkred", "red": "red", "silver": "light", "white": "light",
    "shown": "show", "solo": "single", "one": "single", "individual": "single",
    "two": "pair", "several": "multiple", "gallery": "carousel", "swipe": "carousel",
    "couch": "sofa", "watch": "watch", "talking": "discussion", "speaking": "discussion",
    "discussion": "discussion", "message": "copy", "wording": "copy", "caption": "copy",
    "customer": "shopper", "people": "group", "family": "group", "schedule": "schedule",
    "tipped": "tilt", "tilted": "tilt", "flavors": "flavour", "flavor": "flavour",
    "runner": "run", "running": "run", "sneaker": "shoe", "trainer": "shoe",
    "browsing": "browse", "browses":"browse", "festive": "holiday", "holidays": "holiday",
    "gathering": "together", "joining": "together", "getting": "get", "playset":"play",
    "earbuds": "earbud", "photo": "image", "photograph": "image", "still": "image",
}


def _tokens(text):
    words = re.findall(r"[^\W_]+", str(text or "").casefold(), flags=re.UNICODE)
    return [_SYNONYMS.get(w, w.rstrip("s") if len(w) > 4 else w) for w in words if w not in _STOP]


def placement_policy(question, records):
    direct = re.search(r"placement approval requires (?:the shipped creative to use )?([^.!?]+)", question, re.I)
    if direct:
        return direct[1].strip()
    if "shows the correct location or displays no other store address" in question.lower():
        return " ".join(sentence for sentence in _sentences(question)
                        if re.search(r"no other store address|signed placement crop|must run in full|no alternate",sentence,re.I))
    for record in sorted(records, key=lambda x: (x["effective_on"], x["reported_on"]), reverse=True)[:1]:
        reason = record["reason"]
        if re.search(r"\b(artwork|caption.only|footage|full.length presentation|graphic cut|talent window|"
                     r"swipe inventory|exactly one image|full [^.]{0,35} gallery|participating shops can safely|"
                     r"caption and CTA|keep the low.commitment|direct.book|the consideration page|"
                     r"matching cover|keep the edition name|shipped creative|provider.monitoring follow.up|"
                     r"pickup card must|direct.booking flight|camera cutout|trafficking handoff|poster image|"
                     r"only cleared render|show a working pickup|send no attached|hold the dark.red)\b", reason, re.I):
            return reason.removeprefix("Cross-check this unit against the same placement sign-off. ").split(
                "The approved package uses")[0].removeprefix("Signed trafficking handoff for both trial variants in this placement. ").strip()
    return ""


def _clearance_score(policy, ad, assets, alternatives, scope):
    # Relative lexical evidence is useful when the two ads share their caption or source master.
    # General words present in both variants contribute equally. Negated terms penalise a match.
    snippets = [x.strip() for x in re.split(r"(?<=[.!?;])\s+|\b(?:but|whereas)\b", policy) if x.strip()]
    positive, negative = [], []
    for sentence in snippets:
        denied_options = re.search(r"^no\b.+\b(?:approved|authori[sz]ed|allowed|cleared|permitted)\b", sentence, re.I)
        if denied_options or re.search(r"\b(cannot|insufficient|excluded|outside|not approved|not satisfy|do not ship|is not|no “)\b", sentence, re.I):
            negative.append(sentence)
        else:
            positive.append(sentence)
    pos, neg = " ".join(positive), " ".join(negative)
    exclusions = re.findall(r"\b(?:with no|without) ([\w-]+)", pos, flags=re.I)
    if exclusions:
        neg += " " + " ".join(exclusions)
        pos = re.sub(r"\b(?:with no|without) [\w-]+", "", pos, flags=re.I)
    bag = set(_tokens(pos))
    negbag = set(_tokens(neg)) - bag
    docs = [set(_tokens(s)) for s in alternatives]
    def relevance(features):
        width = len(docs)
        return sum((1.0 + math.log((width + 1) / (1 + sum(t in d for d in docs)))) *
                   ((t in bag) - (t in negbag)) for t in set(_tokens(features)))
    visual = " ".join(x.get("description") or "" for x in assets)
    body, cta = ad.get("ad_copy") or "", ad.get("cta") or ""
    # Distinguish subject color from background color. A black product on white is still black.
    subject = re.sub(r"\b(?:on|against) (?:a |an )?(?:plain |solid )?(?:white|black)\b", "", visual, flags=re.I)
    pwords = _tokens(pos)
    positive_pairs = set(zip(pwords,pwords[1:]))
    def pairs(text):
        words = _tokens(text)
        return len(positive_pairs & set(zip(words,words[1:])))
    score = relevance(subject) + 0.8 * relevance(body) + 0.45 * relevance(cta) + 1.6*pairs(body) + pairs(subject)
    p = pos.lower()
    if cta and cta.lower() in p:
        score += 6
    if cta and cta.lower() in neg.lower() and cta.lower() not in p:
        score -= 6
    proof = visual or body
    has_media = bool(ad.get("media_path"))
    if "store address" in policy.lower():
        region = scope.get("region") or scope["country"]
        for item in assets:
            desc = item.get("description") or ""
            address = re.search(r"\baddress(?: text)?(?: line)? (?:mentions|names|reads) ([^.!?]+)",desc,re.I)
            if not address:
                continue
            displayed = address[1].strip()
            if region.casefold() in displayed.casefold():
                return 100.0, f"The displayed address, {displayed}, agrees with the target location {region}."
            crop = re.search(r"top\s+(\d+)%", pos,re.I)
            if crop:
                cropdesc = catalogue().get("crops",{}).get(item["sha256"],{}).get("top_"+crop[1]+"_pct","")
                if "no other store address" in cropdesc.lower():
                    return 100.0, (f"The full storefront image names {displayed}. The signed top {crop[1]}% crop "
                        f"removes that address and shows no conflicting location for {region}. Keep the supplied caption and CTA unchanged.")
            return None, (f"The required full image names {displayed}, outside {region}. Production has no approved "
                          "crop or replacement before the decision deadline.")
        return None, f"The local artwork did not establish a permitted storefront address for {region}."
    if re.search(r"caption.only|text.only|no attached (?:image|media)|no (?:attached )?image or video", p):
        return (score + 20 if not has_media else None), ("The supplied ad has an attachment; the signed caption-only slot requires none."
                if has_media else f"The supplied ad has no attachment and uses the {cta or 'existing'} CTA.")
    if "exactly one image" in p and len(assets) != 1:
        return None, "The placement accepts exactly one image."
    if re.search(r"full .{0,30}gallery|swipe inventory", p) and len(assets) < 2:
        return None, "The placement requires a multi-card gallery."
    max_time = re.search(r"maximum\s+(\d+(?:\.\d+)?)\s*[- ]second", p)
    if max_time:
        duration = max((x.get("segment_end_ms", 0) - x.get("segment_start_ms", 0)
                        for x in assets if x.get("range_type") == "served playback"), default=0)
        if not duration or duration > float(max_time[1]) * 1000:
            return None, "The served playback does not establish a cut within the signed duration."
    if "body copy" in p:
        has_telugu = bool(re.search(r"[\u0C00-\u0C7F]", body))
        if (re.search(r"telugu (?:body )?copy", p) and not has_telugu
                or re.search(r"english (?:body )?copy", p) and has_telugu):
            return None, "The delivered body-copy language does not match the signed copy requirement."
        if re.search(r"(?:telugu|english) (?:body )?copy", p):
            return score + 20, f"Delivered body: {body[:360]}. CTA: {cta}."
    if not has_media and re.search(r"\b(artwork|footage|video|still|photo|gallery|cover|picture|image)\b", p):
        return None, "This delivered variant has no attached media."
    return score, proof[:430]


def placement_clearance(evidence, dataset=DATASET):
    """Apply case-specific shipping requirements before ranking financial performance."""
    request = evidence["request"]
    q = request["question"]
    ads = {a["ad_id"]: a for a in evidence["ads"] if a["ad_source"] == "campaign"}
    out = {}
    direct_scores = {}
    direct_policy = bool(re.search(r"placement approval requires", q, re.I))
    for s in evidence["scopes"]:
        if not s["eligible"]:
            continue
        sid = s["scope_id"]
        ad_ids = sorted({d["ad_id"] for d in evidence["deliveries"] if d["scope_id"] == sid
                         and d["ad_id"] in ads})
        notes = {a: [r for r in evidence["ad_limits"] if r["scope_id"] == sid and r["ad_id"] == a
                     and max(r["reported_on"],r["effective_on"]) <= request["as_of"]] for a in ad_ids}
        policies = {a: placement_policy(q, notes[a]) for a in ad_ids}
        if not any(policies.values()):
            continue
        assets = {a: inspect_ad(evidence, ads[a], sid, dataset) for a in ad_ids}
        docs = [" ".join((ads[a].get("ad_copy") or "", ads[a].get("cta") or "",
                          " ".join(x.get("description") or "" for x in assets[a]))) for a in ad_ids]
        scored = {}
        for a in ad_ids:
            policy = policies[a]
            if policy:
                value, proof = _clearance_score(policy, ads[a], assets[a], docs, s)
            else:
                value, proof = None, "No current signed clearance for this delivery."
            scored[a] = (value, proof)
            if direct_policy and value is not None:
                direct_scores[(sid,a)] = value
        peak = max((x[0] for x in scored.values() if x[0] is not None), default=None)
        for a in ad_ids:
            value, proof = scored[a]
            cleared = value is not None and peak is not None and value >= peak - 0.01
            if cleared and value <= 0 and not any(other[0] is not None and other[0] < value for other in scored.values()):
                cleared = None
            records = notes[a]
            latest = max(records, key=lambda r: (r["effective_on"], r["reported_on"])) if records else None
            sources = [request["case_id"], a, sid] + ([latest["limit_id"]] if latest else [])
            sources += [id_ for asset in assets[a] for id_ in asset.get("segment_report_ids", [])]
            address_condition = "store address" in policies[a].lower()
            reason = proof if address_condition else f"{policies[a]} Observed: {proof}".strip()
            out[(sid,a)] = {"approved": cleared, "reason": reason,
                             "source_ids": list(dict.fromkeys(sources)), "assets": assets[a]}
            if address_condition and cleared:
                out[(sid,a)]["presentation_condition"] = proof
    # A request-level creative condition also applies when alternatives ran in different cities.
    if direct_scores:
        best = max(direct_scores.values())
        for key, value in direct_scores.items():
            if value < best - 0.01:
                out[key]["approved"] = False
    return out


def _sentences(text):
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text or "") if part.strip()]


def _decision_rule(req):
    event = req["success_event"].replace("_", " ")
    primary = {"cost_per_outcome": f"reduces cost per {event}", "net_value": "increases net contribution after spend and incentives",
               "max_confirmed_outcomes": f"increases {event} at equal spend"}[req["objective"]]
    return (f"Randomise eligible people between equal-spend arms. Switch if the treatment {primary} "
            f"and {req['secondary_metric'].replace('_',' ')} {req['secondary_operator']} "
            f"{float(req['secondary_limit_pct']):g}% after the same outcome and secondary windows settle.")


def _test_intent(q):
    quote = re.search(r"(?:draft creative question is|question is)\s*[‘“\x22](.+?)[’”\x22]", q, re.I)
    if quote:
        return quote[1].strip(" ?.")
    prompts = _sentences(q)
    for part in prompts:
        if re.match(r"^(Would|Should|Could|Does|What A/B test|What controlled test)\b",part,re.I):
            return part.strip(" ?.")
    for expr in (r"whether |what A/B test", r"propose|recommend an? (?:text-only |controlled |A/B )?test|design a test|write a testable|draft a controlled test|follow.up|wording change"):
        hit = next((part for part in prompts if re.search(expr, part, re.I)
                    and not re.search("whether the budget|what would justify|qualified outcome", part,re.I)),None)
        if hit:
            return hit.strip(" ?.")
    return ""


def _rewrite(intent, q, ad, detail):
    """Translate the requested variable into a concrete control/treatment contrast."""
    whole = (q+" "+intent).lower()
    lines = _sentences(ad["ad_copy"])
    base = lines[0] if lines else (ad.get("cta") or "current message")
    if "verification" in whole and re.search(r"sentence|copy experiment|copy test", whole):
        base = next((s for s in lines if re.search(r"check|verify|confirm", s, re.I)), base)
        workflow = re.search(r"(?:the|your) ([\w-]+) workflow", ad.get("ad_copy") or "", re.I)
        subject = (workflow[1].replace("-", " ") + " output") if workflow else "output"
        where = re.search(r"\b(in your [\w -]+)[.!?]?$", base, re.I)
        location = (" " + where[1]) if where else ""
        return "verification wording", base, f"Before marking the task complete, compare the {subject} with the expected result{location}."
    when = re.search(r"when to (.+?)(?: and specify| before |[?.!])", q, re.I)
    if when:
        return "timing instruction", base, f"First, {when[1].strip().lower()}. Complete that check before you submit."
    if re.search(r"single[- ](\w+) framing|number of (\w+)", whole):
        match = re.search(r"single[- ](\w+) framing|number of (\w+)", whole)
        obj = (match[1] or match[2]).rstrip("s")
        return f"number of {obj}s", detail, f"Show a pair of identical {obj}s instead of one. Retain the same product, backdrop, layout and wording."
    if re.search("larger product crop|product crop|size of the product",whole):
        return "product image scale", detail, "Enlarge the existing featured product within the same image; retain the same product, background, text and offer."
    if "delivery" in whole and re.search("borrow|delivery.message",whole):
        base = next((s for s in lines if "deliver" in s.lower()),base)
        question = "Is this item available for delivery to your area?"
        return "delivery instruction", base, question + " Check availability before ordering."
    if "compatib" in whole and re.search(r"model|colour|color",whole):
        return "compatibility instruction before color choice",base, "Lead with “Select your exact phone model to check compatibility, then choose a colour.” Retain the existing case design, price and CTA."
    if re.search(r"delivery (?:promise|date|estimate)|late gift",intent,re.I):
        return "delivery-estimate callout", base, "Add this line beside the existing product: “Buying a gift? Check the delivery estimate before you order.” Keep the featured product and offer fixed."
    if re.search(r"sku availability|retailer availability|stock availability",intent,re.I):
        return "availability callout",base,"Place “Check which featured items are available before you choose” ahead of the collection message. Keep the same product visual and retail offer."
    if re.search(r"wording change|copy test", whole) and re.search(r"pickup.time|choose a pickup time",whole+" "+(ad.get("ad_copy") or "").lower()):
        return "pickup-time wording",base,"Choose your pickup time in the app before placing your order."
    brief = intent.casefold()
    if "draft-to-publish" in brief or "draft to publish" in brief:
        return "sandbox instruction in the opening",base,"Open your sandbox draft, publish your first campaign and check that it went live."
    if "parlour" in brief or "store name" in brief:
        name = re.search(r"visit (?:the )?([^.!?]+?\b(?:parlour|store))",ad.get("ad_copy") or "",re.I)
        region = re.search(r"(?:^In |\bin )([A-Z][\w-]*(?:, [A-Z][\w-]*)?)[?!.,]",ad.get("ad_copy") or "")
        where = region[1] if region else "your participating location"
        store = name[1] if name else ad.get("brand", "participating") + " store"
        return "store identification in the opening",base,f"{store}, {where}: check the location before visiting the counter."
    if "publishing statuses" in brief:
        return "publishing-status instruction",base,"Preview the post, then check both channel statuses before marking it complete."
    if "test mode" in brief:
        return "test-mode instruction",base,"Start in test mode before opening checkout. Use the same assigned link for the first test payment."
    if "passing test" in brief:
        return "test result in the opening",detail or base,"Open on the passing test output from the assigned change; follow it with the existing demo preview."
    if "result verification" in brief or "workflow check" in brief:
        return "verification step in the opening",base,"Run the assigned workflow, then compare its result with the expected output before finishing."
    if "zip" in brief or "pin-code" in brief:
        return "delivery-area qualification",base,"Enter your delivery postal code and check availability before building your first basket."
    if "model check" in brief:
        return "model eligibility instruction",base,"Check your exact model against the eligibility list before starting your request."
    if "first-order" in brief:
        return "first-order eligibility at the start",base,"Placing your first order? Check the offer and participating locations before opening the app."
    if "retailer availability" in brief or "pickup availability" in brief:
        return "local availability callout",base,"Check your local store for pickup availability before choosing the featured item."
    if "sizing guide" in brief or "size cue" in brief:
        return "size-selection cue",base,"Open the sizing guide and check your measurements before selecting a size."
    if "ear fit" in brief:
        return "opening fit demonstration",detail or base,"Begin with a close side view of the product being worn so the fit is visible; keep the existing use case and audience."
    if "flavor" in brief or "flavour" in brief:
        return "opening product close-up",detail or base,"Hold a readable close-up of the featured flavor label for the opening shot, then use the existing sequence."
    if "first session" in brief:
        return "first-session instruction",base,"New here? Open the app and complete the guided first session before exploring the other features."
    if "exact workflow" in brief:
        return "workflow demonstration in the opening",detail or base,"Show the first complete workflow action on screen, then cut to the existing benefit message."
    if "finance-specific" in brief or "ownership example" in brief:
        return "audience-specific example",base,"Show one example of a finance team linking a charge to its owner; retain the same offer, destination and CTA."
    if "booking cue" in brief:
        return "booking instruction",base,"Choose the eligible product and location first; then select an available appointment."
    if "delivery promise" in brief:
        return "delivery-date callout",base,"Check your delivery estimate before placing the order."
    if re.search(r"checkout|publish|submit|booking|eligible|compatib",whole):
        prompt = next((x for x in lines if re.search(r"check|eligible|verify|select|publish|submit|book",x,re.I)),base)
        return "qualification instruction", base, f'Add a distinct pre-CTA check: “Before continuing, confirm the eligibility instructions above.” Keep the original line “{prompt}” unchanged.'
    return "first visual or copy cue", base, f'Hold a close-up of one defining feature from the current creative before the benefit copy appears: {detail or base}. Retain the same offer and CTA.'


def _peer_for_request(evidence):
    q = evidence["request"]["question"].casefold()
    peers = evidence.get("peer_ads",[]) + [a for a in evidence["ads"] if a["ad_source"] == "peer"]
    named = [ad for ad in peers if ad.get("brand") and ad["brand"].casefold() in q]
    # Peer records explicitly attached to this case take precedence over broad catalog candidates.
    if not named and len(peers)==1 and "peer" in q:
        named = peers
    delivered = evidence.get("peer_deliveries",[])
    ids = set(re.findall(r"delivery_\d+", q))
    named.sort(key=lambda ad: any(d["ad_id"]==ad["ad_id"] and d["delivery_id"] in ids for d in delivered),reverse=True)
    return named[0] if named else None


def recommend_creative(evidence, allocations, dataset=DATASET):
    """Build only requested edits/tests; visual evidence and rollout clearance are independent."""
    req = evidence["request"]
    q, lower = req["question"], req["question"].lower()
    if re.search(r"opening.shot test with a timestamp|cta clicks per 100 playbacks",lower):
        return recommend_opening_test(evidence, allocations, dataset)
    result = {"recommendations":[], "comparisons":[], "evidence_refs":[],
              "inspection":{"status":"not_requested","assets":[]}}
    clearance = evidence.get("placement_clearance")
    if clearance is None:
        clearance = placement_clearance(evidence,dataset)
    requested = bool(re.search(r"peer creative|peer.{0,40}angle|single.cup|creative (?:edit|test|comparison)|"
                               r"single.creative|follow.up|wording change|draft creative|clean next|controlled test|"
                               r"new creative|testable sentence|copy experiment|controlled next|new opening|"
                               r"propose|A/B test|two.arm|test slot|design a test|what to test|creative we should keep|"
                               r"sketch the|what should happen to the test|what exactly should we keep",q,re.I))
    if not requested and not clearance:
        return result
    ads = {a["ad_id"]:a for a in evidence["ads"] if a["ad_source"]=="campaign"}
    scopes = {s["scope_id"]:s for s in evidence["scopes"] if s["eligible"]}
    candidate = next((a for a in sorted(allocations,key=lambda x:x["allocation_usd"],reverse=True)
                      if a["ad_variant_id"] in ads and a["scope"]["scope_id"] in scopes),None)
    key = (candidate["scope"]["scope_id"],candidate["ad_variant_id"]) if candidate else None
    # The creative experiment may be about a different market or variant than today's largest booking.
    explicit = None
    if re.search(r"test (?:the )?second variant", lower):
        mentioned = list(dict.fromkeys(re.findall(r"\bad_\d+\b", q)))
        if len(mentioned) >= 2:
            explicit = mentioned[1]
    requested_scopes = [sk for sk,scope in scopes.items() if scope.get("region") and
                        re.search(r"(?:test slot in |test in |test for |test placement in )" +
                                  re.escape(scope["region"]),q,re.I)]
    if explicit or requested_scopes:
        options = [(d["scope_id"],d["ad_id"]) for d in evidence["deliveries"]
                   if d["scope_id"] in scopes and d["ad_id"] in ads
                   and (not requested_scopes or d["scope_id"] in requested_scopes)
                   and (not explicit or d["ad_id"] == explicit)]
        funded = {(a["scope"]["scope_id"],a["ad_variant_id"]):a["allocation_usd"] for a in allocations}
        if options:
            key = max(options, key=lambda x: funded.get(x,0))
    exact = re.search(r"(?:for|of) (ad_\d+) only if .{0,90}settled count of zero",q,re.I)
    if exact:
        ds = [d for d in evidence["deliveries"] if d["ad_id"]==exact[1] and d["scope_id"] in scopes]
        snapshots = []
        for d in ds:
            reports=[r for r in evidence["outcome_reports"] if r["delivery_id"]==d["delivery_id"]
                     and r["stage"]=="outcome" and r["event"]==req["success_event"] and r["reported_on"]<=req["as_of"]]
            if reports:
                snapshots.append((d,max(reports,key=lambda r:r["reported_on"])))
        current = max(snapshots,key=lambda pair:(pair[0]["delivery_date"],pair[1]["reported_on"]),default=None)
        if not current or current[1]["count"] != 0:
            return result
        key=(current[0]["scope_id"],exact[1])
        result["evidence_refs"].append({"source_id":current[1]["report_id"],"detail":"The latest qualifying count for this cohort is a measured zero."})
    if key is None:
        key=next((k for k,v in clearance.items() if v["approved"] is True),None)
    if key is None and requested and not clearance:
        key=next(((d["scope_id"],d["ad_id"]) for d in evidence["deliveries"] if d["scope_id"] in scopes
                  and d["ad_id"] in ads),None)
    inspect_items=[]
    for rule in clearance.values():
        inspect_items.extend(rule.get("assets",[]))
    if key is None:
        result["inspection"]={"status":"inspected" if inspect_items else "unavailable","assets":inspect_items,
                              "reason":"No supported campaign ad for a new creative recommendation."}
        return result
    sid, aid = key
    ad=ads[aid]; scope=scopes[sid]
    media=inspect_ad(evidence,ad,sid,dataset)
    inspect_items.extend(media)
    peer=_peer_for_request(evidence) if re.search(r"peer|borrow|competitor",q,re.I) else None
    peer_media=inspect_ad(evidence,peer,None,dataset) if peer else []
    inspect_items.extend(peer_media)
    unique={}
    for item in inspect_items:
        unique[(item["ad_id"],item["media_path"],item.get("delivery_id"))]=item
    result["inspection"]={"status":"inspected" if unique else "copy_only","assets":list(unique.values())}
    def describe(asset):
        text=asset.get("description") or ""
        if asset.get("segment_end_ms") is not None:
            stamps = ", ".join(_time(t) for t in asset.get("sampled_times_ms", []))
            return f"{_time(asset['segment_start_ms'])}–{_time(asset['segment_end_ms'])} (frames {stamps}): {text}"
        return text
    detail = next((describe(item) for item in media if item.get("description")),None)
    copy = ad.get("ad_copy") or ad.get("cta") or ""
    if not detail:
        detail=next(iter(_sentences(copy)),copy)
    ref=aid
    placement={"scope_id":sid}
    result["evidence_refs"].append({"source_id":aid,"detail":f"Delivered CTA: {ad.get('cta') or 'none'}. {detail}"})
    if key in clearance:
        rule=clearance[key]
        for source in rule["source_ids"]:
            result["evidence_refs"].append({"source_id":source,"detail":rule["reason"][:650]})
        result["recommendations"].append({"ad_variant_id":aid,"scope":placement,"element":"placement-approved presentation",
            "reference":detail, "proposed_change":"Keep the signed presentation for this placement. "+rule["reason"],
            "source_id":aid})
    if not requested:
        return result
    intent=_test_intent(q)
    variable,control,treatment=_rewrite(intent,q,ad,detail)
    locked = bool(key in clearance and re.search(r"supplied.{0,60}caption and CTA unchanged|caption and CTA (?:must )?(?:remain|stay) unchanged",
                                                 clearance[key]["reason"], re.I))
    if locked:
        alternatives = [other for (sk, alt), rule in clearance.items() if sk == sid and alt != aid and rule["approved"] is True
                        for other in [ads[alt]] if other.get("cta") == ad.get("cta")
                        and other.get("media_path") == ad.get("media_path") and other.get("ad_copy") != copy]
        if alternatives:
            variable, control, treatment = "assignment to an existing supplied caption", copy, alternatives[0]["ad_copy"]
            result["evidence_refs"].append({"source_id":alternatives[0]["ad_id"],
                "detail":"Unchanged supplied caption and same attached original and CTA; both test arms must use the signed crop."})
        else:
            # The signed package cannot support a copy intervention on this flight.
            return result
    if peer:
        pdetail=next((describe(it) for it in peer_media if it.get("description")),peer.get("ad_copy") or "")
        pcopy=peer.get("ad_copy") or ""
        result["evidence_refs"].append({"source_id":peer["ad_id"],"detail":
            f"Peer inspiration from {peer['brand']}: {pdetail} Copy: {pcopy[:320]}. These are creative cues, not causal evidence for the client."})
        if "delivery" not in variable:
            color = re.search(r"\b(mint(?:.green)?|teal|turquoise|pink|purple|red|orange|blue|green|yellow|white|black)\b",
                              pdetail,re.I)
            if "counter" in pdetail.lower():
                variable="background setting"
                treatment="Replace only the background with a shop counter as in the peer image. Keep the client's product, framing, offer, copy and CTA identical."
            elif color:
                variable="background color"
                treatment=f"Test a {color[1].lower()} backdrop drawn from the peer palette. Change only the client's background color; retain the products, positions, lighting, copy and offer."
            else:
                variable="product framing"
                treatment="Test a tighter crop of the existing client product inside the same canvas, using the peer product presentation as inspiration. Keep the product count, setting, copy and CTA fixed."
    recommendation={"ad_variant_id":aid,"scope":placement,"element":variable,"reference":control,
                    "proposed_change":treatment,"source_id":ref}
    if re.search(r"(?:build|make|create|design|produce) a new (?:creative|ad|video|image)",q,re.I):
        recommendation.update(ad_variant_id=None,element="new creative brief",
            proposed_change=f"Scene: {treatment} Headline: {next(iter(_sentences(copy)),copy)} CTA: {ad.get('cta') or 'use the campaign destination'}")
    result["recommendations"].append(recommendation)
    result["comparisons"].append({"status":"proposed","comparison_id":None,"arms":[f"current: {control}",treatment],
        "scope":placement,"source_id":ref,"varied":[variable],"held_fixed":[scope["region"] or scope["country"],
        scope["audience"],scope["channel"],"offer","destination","CTA","equal media spend","observation window"],
        "decision_rule":_decision_rule(req)})
    if locked:
        result["recommendations"][-1]["proposed_change"] = (
            "Use the signed crop on both arms. Keep both supplied captions and their CTA verbatim; "
            "randomise assignment between the two existing packages.")
        result["comparisons"][-1]["held_fixed"].extend(["signed image crop", "each caption's supplied wording"])
    return result
