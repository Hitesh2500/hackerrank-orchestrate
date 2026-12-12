"""Compile future two-arm designs and price only the test terms visible at the cutoff."""

import calendar
from datetime import date, timedelta
from decimal import Decimal, ROUND_DOWN
import math
import re


MONEY = r"(\d+(?:\.\d+)?)"
MONTHS = "|".join(calendar.month_name[1:])
DATE = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|(?:{MONTHS})\s+\d{{1,2}}(?:,\s*\d{{4}})?)"
DAY_NUMBERS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen".split(),
        range(15),
    )
)


def _number(text, *patterns):
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            result = match.group(1).lower()
            return (
                DAY_NUMBERS[result]
                if result in DAY_NUMBERS
                else float(result)
                if re.fullmatch(r"\d+(?:\.\d+)?", result)
                else None
            )
    return None


def _date_from_text(text, as_of):
    if not text:
        return None
    if text[:4].isdigit():
        return date.fromisoformat(text)
    month, day, *year = text.replace(",", "").split()
    return date(
        int(year[0]) if year else as_of.year, list(calendar.month_name).index(month.title()), int(day)
    )


def _scope_for_test(question, evidence, allocation):
    scopes = [s for s in evidence["scopes"] if s["eligible"]]
    target = re.search(
        r"(?:test slot in|test slot for|test inventory in) ([^.,]+?)(?: using | with |[.,]|$)", question, re.I
    )
    if target:
        match = next((s for s in scopes if s["region"] and s["region"].lower() in target[1].lower()), None)
        if match:
            return match
    for s in scopes:
        region = s["region"]
        if region and re.search(
            re.escape(region) + r"\s+(?:test|video experiment|trial|readout)", question, re.I
        ):
            return s
    scope_id = next((a["scope"]["scope_id"] for a in allocation.get("allocations", [])), None)
    return next((s for s in scopes if s["scope_id"] == scope_id), None) or next(iter(scopes), {})


def _quote(evidence, scope):
    request = evidence["request"]
    candidates = []
    for row in evidence["ad_limits"]:
        text = row.get("reason") or ""
        if row["reported_on"] > request["as_of"] or row["effective_on"] > request["as_of"]:
            continue
        if re.search(r"provisional|not a per-arm test fee|too late to use", text, re.I):
            continue
        if re.search(
            r"(?:\$\d+(?:\.\d+)? (?:of media )?(?:per|for each) arm|slots attach|for each arm and the experiment)",
            text,
            re.I,
        ):
            candidates.append(row)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda r: (r["scope_id"] == scope.get("scope_id"), r["reported_on"], r["effective_on"]),
    )


def _add_feasibility(slot, balance, start, review_days, deadline):
    cost = slot.get("estimated_cost_usd")
    fee = slot.get("setup_fee_usd", 0)
    if cost is not None:
        slot.update(
            available_for_test_usd=balance,
            fits_budget=cost <= balance,
            headroom_usd=round(max(balance - cost, 0), 2),
            shortfall_usd=round(max(cost - balance, 0), 2),
            affordable_media_per_arm_usd=float(
                (max(Decimal(str(balance)) - Decimal(str(fee)), 0) / Decimal(2)).quantize(
                    Decimal("0.01"), rounding=ROUND_DOWN
                )
            ),
        )
    need, available, daily = [slot.get(k) for k in ("required_per_arm", "available_per_arm", "daily_per_arm")]
    if need is not None and available is not None:
        slot["fits_inventory"] = available >= need
        slot["inventory_shortfall_per_arm"] = max(need - available, 0)
    if start is not None:
        slot["start_date"] = start.isoformat()
    if review_days is not None:
        slot["review_days"] = int(review_days)
    if deadline is not None:
        slot["result_deadline"] = deadline.isoformat()
    if need is not None and daily and start and review_days is not None:
        duration = math.ceil(need / daily)
        result = start + timedelta(days=duration + review_days)
        slot.update(delivery_days=duration, result_date=result.isoformat())
        if deadline is not None:
            slot["fits_deadline"] = result <= deadline
    return slot


def _feasibility(evidence, balance, scope):
    request = evidence["request"]
    question = request["question"]
    source = _quote(evidence, scope)
    text = source["reason"] if source else question
    refs = [request["case_id"]] + ([source["limit_id"]] if source else [])
    as_of = date.fromisoformat(request["as_of"])
    day_match = re.search(rf"\b({DATE})\b", question, re.I) if source else None
    deadline = _date_from_text(day_match[1], as_of) if day_match else None
    start_match = re.search(rf"(?:\bstart\s+|begins\s+|slot is\s+)({DATE})", text, re.I)
    start = _date_from_text(start_match[1], as_of) if start_match else None
    days = _number(text, r"allow\s+(\d+|[a-z]+)\s+(?:more )?days? after delivery")
    # Each mutually exclusive inventory quote is assessed before selecting a slot.
    options = []
    for m in re.finditer(r"\b([A-Za-z][\w-]*) costs \$(\d+(?:\.\d+)?) total, ([^.]+)\.", text, re.I):
        name, total, conditions = m.groups()
        required = _number(conditions, r"needs (\d+)")
        available = _number(conditions, r"has (\d+) (?:approved unique users |available )?per arm")
        daily = _number(conditions, r"(?:delivers|can deliver) (\d+) per arm per day")
        opt = (
            dict(
                slot=name,
                quoted_total_usd=float(total),
                estimated_cost_usd=float(total),
                required_per_arm=int(required),
                available_per_arm=int(available),
                daily_per_arm=int(daily),
            )
            if None not in (required, available, daily)
            else None
        )
        if opt:
            options.append(_add_feasibility(opt, balance, start, days, deadline))
    if options:
        feasible = [
            o
            for o in options
            if all(o.get(k, True) for k in ("fits_inventory", "fits_budget", "fits_deadline"))
        ]
        # If routing is blocked, identify the alternative closest to feasibility without selecting it.
        best = (
            max(feasible, key=lambda o: (o["required_per_arm"], -o["estimated_cost_usd"]))
            if feasible
            else min(
                options,
                key=lambda o: (
                    sum(not o.get(k, True) for k in ("fits_inventory", "fits_budget", "fits_deadline")),
                    o.get("inventory_shortfall_per_arm", 0),
                    o["estimated_cost_usd"],
                ),
            )
        )
        return {
            **best,
            "selected_slot": best["slot"] if feasible else None,
            "slot_options": options,
            "source_ids": refs,
            "readiness": "Book the largest fully feasible sample."
            if feasible
            else "Hold the test. Increase approved unique recipients to the arm minimum or change the review deadline to permit a slower available slot.",
        }
    per_arm = _number(text, rf"\${MONEY}[- ](?:of media )?(?:for each|per|each)[- ]arm")
    if per_arm is None:
        return {}
    fee = (
        _number(
            text,
            rf"(?:one[- ]time|setup(?: fee)? (?:is|of))\s*\${MONEY}",
            rf"\${MONEY}\s+(?:setup|one[- ]time)\s+(?:fee|charge)",
        )
        or 0
    )
    slot = dict(
        media_per_arm_usd=per_arm,
        setup_fee_usd=fee,
        estimated_cost_usd=round(2 * per_arm + fee, 2),
        source_ids=refs,
    )
    specs = {
        "required_per_arm": (r"each arm must book (\d+)", r"slot takes (\d+)"),
        "available_per_arm": (r"with (\d+) available per arm",),
        "daily_per_arm": (r"(\d+) assigned per arm per day", r"room to assign (\d+) per arm each day"),
    }
    for k, patterns in specs.items():
        value = _number(text, *patterns)
        if value is not None:
            slot[k] = int(value)
    return _add_feasibility(slot, balance, start, days, deadline)


def _intent(question):
    draft = re.search(r"(?:draft creative question is|hypothesis is)\s*['‘“](.*?)['’”]", question, re.I)
    if draft:
        return draft[1].rstrip("?")
    questions = re.split(r"(?<=[.!?])\s+", question)
    patterns = [
        r"(?:wants to try|wants to know whether) ([^.?]+)",
        r"(?:test|comparison) that (?:tests? |shows? )?(?:whether )?([^.?]+)",
        r"test that (?:would )?(?:show|isolate) ([^.?]+)",
        r"(?:test|show|determine) whether ([^.?]+)",
        r"(?:test|design) (?:of|for) (?:the |a |an )?([^.?]+)",
        r"(?:testable sentence|first line|opening line) (?:aimed at |that )?([^.?]+)",
        r"(?:propose|recommend|sketch) (?:a |an |the )?([^.?]+?) (?:test|comparison|experiment)\b",
        r"((?:put|move|show|surface) [^.?]{4,80}? earlier)",
        r"([\w-]+ (?:copy|opening|framing|instruction|message)) (?:caused|test|comparison|experiment)",
    ]
    for pattern in patterns:
        for sentence in questions:
            match = re.search(pattern, sentence, re.I)
            if match:
                phrase = re.split(
                    r"\s+(?:and tell|and calculate|and give|alongside)\b", match[1], flags=re.I
                )[0]
                if not re.search(
                    r"^the next [\w -]*flight|whether the balance|arms can (?:report|settle)|^(?:result|review) by ",
                    phrase,
                    re.I,
                ):
                    return phrase.strip().rstrip("?")
    return ""


def _one_edit(question, intent, base_ad, ads, audience):
    """Turn a requested contrast into an intervention that preserves the incumbent offer."""
    lower = question.lower()
    cue = intent or "the qualifying action"
    if "larger product crop" in lower:
        return "Change only the crop to enlarge the same product in the incumbent still.", "product crop"
    if "framing" in lower and ("single" in lower or "one" in lower):
        return (
            "Create a matched still with two of the same featured item. Preserve its flavor, lighting, background, and caption.",
            "number of featured items in frame",
        )
    if re.search(r"verif(?:y|ied|ication).*(?:copy|message)|(?:sentence|message).*?verification", lower):
        sentences = re.split(r"(?<=[.!?])\s+", base_ad.get("ad_copy") or "")
        current = next((s for s in sentences if re.search(r"check|verify|confirm", s, re.I)), None)
        if current:
            return (
                f"In place of “{current}”, use “Compare the output from your assigned workflow with the expected result before you finish.”",
                "verification instruction",
            )
    if re.search(r"first line|opening[- ]copy", lower) and audience:
        target = re.search(r"first line aimed at ([^.,?]+)", question, re.I)
        recipient = target[1].strip() if target else audience
        current = re.split(r"(?<=[.!?])\s+|\n", base_ad.get("ad_copy") or "")[0].strip()
        if current:
            return (
                f"Change only the opening from “{current}” to “For {recipient}: {current}” and keep all following copy, the destination, asset and CTA fixed.",
                "first-line audience cue",
            )
    if re.search(r"(?:timing|earlier|first|leading|before)", cue, re.I) and re.search(
        r"(?:prompt|opening|shot|demonstration|overlay|framing|booth cut)", question, re.I
    ):
        return (
            f"Move the existing approved cue earlier in the same cut to test {cue}. Retain the same message and total runtime.",
            "timing of one existing cue",
        )

    # Reuse a relevant, concrete instruction already present in the client's catalogue.
    # Offer terms in competitor copy must never turn into client promises.
    def terms(value):
        return {
            w.rstrip("s")
            for w in re.findall(r"[a-z]{3,}", value.lower())
            if w
            not in {
                "the",
                "which",
                "this",
                "what",
                "when",
                "from",
                "should",
                "current",
                "there",
                "whether",
                "test",
                "tests",
                "comparison",
                "their",
                "next",
                "only",
                "that",
                "would",
                "copy",
                "controlled",
            }
        }

    vocabulary = terms(cue)
    base_text = base_ad.get("ad_copy") or ""
    candidates = []
    for ad in ads:
        if ad.get("ad_source") != "campaign":
            continue
        for line in re.split(r"(?<=[.!?])\s+|\n+", ad.get("ad_copy") or ""):
            overlap = len(terms(line) & vocabulary)
            if overlap and re.search(
                r"\b(?:check|compare|confirm|choose|run|visit|verify|select|enter|publish|book)\b", line, re.I
            ):
                candidates.append((overlap, line in base_text, line))
    if candidates:
        _, in_base, line = max(candidates)
        if in_base and not base_text.startswith(line):
            return (
                f"Move “{line}” to the first position. Keep all other words and the offer fixed.",
                "position of the qualifying instruction",
            )
        if not in_base:
            return (
                f"Test this client-catalogue instruction as the first line: “{line}” Keep the remaining copy and offer fixed.",
                "first-line instruction",
            )
    # An unimplemented hypothesis does not specify a reproducible intervention.
    return None, None


def _production_limits(evidence, scope_id):
    req = evidence["request"]
    latest = {}
    for row in sorted(evidence["ad_limits"], key=lambda r: (r["effective_on"], r["reported_on"])):
        if row["scope_id"] == scope_id and max(row["effective_on"], row["reported_on"]) <= req["as_of"]:
            latest[row["ad_id"]] = row
    records = [(req["case_id"], req["question"])] + [(r["limit_id"], r["reason"]) for r in latest.values()]
    locked = [
        (source, text)
        for source, text in records
        if re.search(
            r"production is locked|only cleared render|no (?:other|alternate) (?:asset|artwork)|approved package uses the delivered ad|(?:caption|copy) and (?:the )?CTA unchanged",
            text,
            re.I,
        )
    ]
    caption_locked = any(
        re.search(r"(?:caption|copy) and (?:the )?CTA unchanged", t, re.I) for _, t in locked
    )
    return locked, caption_locked


def _supplied_caption_pair(evidence, scope_id, proposals):
    placements = {d["delivery_id"]: d for d in evidence["deliveries"] if d["scope_id"] == scope_id}
    client = {a["ad_id"]: a for a in evidence["ads"] if a["ad_source"] == "campaign"}
    for design in {r["comparison_id"] for r in evidence["ab_tests"]}:
        by_arm = {}
        for r in evidence["ab_tests"]:
            if (
                r["comparison_id"] == design
                and r["delivery_id"] in placements
                and r["reported_on"] <= evidence["request"]["as_of"]
            ):
                ad = client.get(placements[r["delivery_id"]]["ad_id"])
                if ad:
                    by_arm[r["arm_id"]] = ad
        if len(by_arm) != 2:
            continue
        a, b = [by_arm[k] for k in sorted(by_arm)]
        if a["media_path"] != b["media_path"] or a["cta"] != b["cta"] or a["ad_copy"] == b["ad_copy"]:
            continue
        if not (a["ad_copy"] and b["ad_copy"]):
            continue
        exact = [a["ad_copy"], b["ad_copy"]]
        supplied = next(
            (
                p
                for p in proposals
                if all(any(c in arm for arm in p["arms"]) for c in exact)
                and any("existing supplied caption" in v.lower() for v in p["varied"])
            ),
            None,
        )
        return supplied or {
            "status": "proposed",
            "comparison_id": None,
            "scope": {"scope_id": scope_id},
            "arms": [f"{a['ad_id']} as supplied: {exact[0]}", f"{b['ad_id']} as supplied: {exact[1]}"],
            "varied": ["assignment to one of the two extant captions"],
            "held_fixed": [
                "each supplied caption's wording",
                "signed render",
                "CTA",
                "offer",
                "placement",
                "eligible population",
                "eligibility window",
                "equal spend",
            ],
        }
    return None


def proposed_tests(evidence, metrics, allocation, creative):
    """Return the final list of future tests. A price estimate never spends rollout dollars."""
    req = evidence["request"]
    question = req["question"]
    q = question.lower()
    proposals = [dict(p) for p in creative.get("comparisons", []) if p.get("status") == "proposed"]
    conditional = re.search(
        r"follow-up creative test for (ad_\d+) only if .*?settled count of zero", question, re.I
    )
    if conditional:
        eligible = {s["scope_id"] for s in evidence["scopes"] if s["eligible"]}
        dates = {d["delivery_id"]: d["delivery_date"] for d in evidence["deliveries"]}
        cohort = [
            m for m in metrics if m["ad_variant_id"] == conditional[1] and m["scope"]["scope_id"] in eligible
        ]
        last = max((dates[m["delivery_id"]] for m in cohort), default=None)
        current = [m for m in cohort if dates[m["delivery_id"]] == last]
        if not current or any(m["qualifying_outcomes"] != 0 or not m["report_ids"] for m in current):
            return []
    trigger = re.search(
        r"\b(?:a/b (?:design|test)|(?:propose|recommend|design|sketch|price|reserve|run) (?:a |an |the |one )?(?:controlled |future |clean |separate |text.only )?(?:comparison|test|experiment)|separate test slot|test that|controlled test|next creative test|obtain a clean comparison|draft creative question|follow.up|experiment at|copy experiment|test inventory|useful next test|testable sentence|if we test|signed production note|test slot|opening.copy test|test .*? by the .*?readout|comparison if needed)",
        q,
    )
    scope = _scope_for_test(question, evidence, allocation)
    cash = allocation["unallocated_budget_usd"]
    priced = _feasibility(evidence, cash, scope)
    explicit = re.search(
        r"\b(?:propose|design|sketch|specify|recommend)\b[^.!?]{0,90}\b(?:test|experiment|comparison)\b", q
    )
    if not proposals and not trigger and not priced and not explicit:
        return []
    if priced:
        signed = set(priced.get("source_ids", []))
        match = next((r for r in evidence["ad_limits"] if r["limit_id"] in signed), None)
        if match:
            scope = next((s for s in evidence["scopes"] if s["scope_id"] == match["scope_id"]), scope)
    locked, caption_locked = _production_limits(evidence, scope.get("scope_id"))
    if caption_locked:
        allowed = _supplied_caption_pair(evidence, scope.get("scope_id"), proposals)
        if allowed is None:
            return []
        proposals = [allowed]
    success = req["success_event"].replace("_", " ")
    how = {
        "cost_per_outcome": f"reduces cost per {success}",
        "net_value": f"increases net contribution from {success} at equal spend",
        "max_confirmed_outcomes": f"increases confirmed {success} at equal spend",
    }[req["objective"]]
    rule = (
        f"Randomize distinct eligible subjects 1:1 before delivery and retain their assigned arm. "
        f"Adopt B only if it {how} and {req['secondary_metric'].replace('_', ' ')} is "
        f"{req['secondary_operator']} {float(req['secondary_limit_pct']):g}% after both cohorts settle. "
        f"Keep the current version if results are inconclusive."
    )
    if not proposals:
        allocated = allocation.get("allocations", [])
        base = next(
            (a["ad_variant_id"] for a in allocated if a["scope"]["scope_id"] == scope.get("scope_id")), None
        )
        if conditional:
            base = conditional[1]
        recommendations = [
            r
            for r in creative.get("recommendations", [])
            if r.get("element") != "placement-approved presentation"
        ]
        rec = next((r for r in recommendations if base and r.get("ad_variant_id") == base), None) or next(
            iter(recommendations), {}
        )
        base = (rec.get("ad_variant_id") or base) if not conditional else conditional[1]
        if not base:
            base = next(
                (m["ad_variant_id"] for m in metrics if m["scope"]["scope_id"] == scope.get("scope_id")), None
            )
        if rec.get("ad_variant_id") and not priced and not conditional:
            rec_scope = (rec.get("scope") or {}).get("scope_id") or next(
                (a["scope"]["scope_id"] for a in allocated if a["ad_variant_id"] == base), None
            )
            scope = next(
                (s for s in evidence["scopes"] if s["eligible"] and s["scope_id"] == rec_scope), scope
            )
        intent = _intent(question)
        control = f"{base} as currently delivered" if base else "currently approved creative"
        base_ad = next((a for a in evidence["ads"] if a["ad_id"] == base), {})
        inferred_change, inferred_element = _one_edit(
            question, intent, base_ad, evidence["ads"], scope.get("audience")
        )
        intervention = rec.get("proposed_change") or inferred_change
        varied = rec.get("element") or inferred_element
        if not base_ad or not intervention or not varied:
            return []
        fixed = [
            str(x)
            for x in (
                scope.get("region"),
                scope.get("audience"),
                scope.get("channel"),
                "offer",
                "destination",
                "CTA",
                "dates",
                "allocation criteria",
                "equal media spend",
                "measurement window",
            )
            if x
        ]
        proposals = [
            dict(
                status="proposed",
                comparison_id=None,
                arms=[control, intervention],
                varied=[varied],
                held_fixed=fixed,
                decision_rule=rule,
            )
        ]
        if scope:
            proposals[0]["scope"] = {"scope_id": scope["scope_id"]}
    if priced:
        # A single quoted slot funds one future experiment independently of today's rollout.
        proposals = proposals[:1]
        proposals[0].update(priced)
        if scope:
            proposals[0]["scope"] = {"scope_id": scope["scope_id"]}
    for proposal in proposals:
        if not proposal.get("decision_rule"):
            proposal["decision_rule"] = rule
        if "awaiting approval" in q:
            proposal["readiness"] = (
                "Await experiment approval. Use observed rollout evidence for today's spending."
            )
        if priced and not all(
            priced.get(k, True) for k in ("fits_budget", "fits_inventory", "fits_deadline")
        ):
            proposal["readiness"] = priced.get(
                "readiness",
                "Hold this test until budget, eligible inventory and delivery plus reporting time all cover both arms.",
            )
        if locked:
            proposal["requires_separate_experiment_approval"] = True
            proposal["source_ids"] = list(
                dict.fromkeys([*proposal.get("source_ids", []), *(record[0] for record in locked)])
            )
            approval = "Obtain separate clearance for a randomized future slot. Today's authorization covers only the signed production treatment."
            proposal["readiness"] = " ".join(filter(None, (proposal.get("readiness"), approval)))

    def arm_identity(arm):
        arm = re.sub(r"^\s*(?:current|control|treatment|[AB])\s*:\s*", "", arm, flags=re.I)
        return " ".join(arm.casefold().split()).strip(" .“”'\x22")

    return [
        p for p in proposals if len(p.get("arms", [])) == 2 and len({arm_identity(a) for a in p["arms"]}) == 2
    ]
