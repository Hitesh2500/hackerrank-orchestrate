"""Deterministic, regex/keyword-first extraction of request constraints.

``extract_constraints(question, request)`` is pure: same input, same output, no
I/O, no network.  Precision beats recall: a fragment that *looks* like a rule
(money, percentages, caps, deadlines ...) but is not understood by any handler
is recorded in ``RequestConstraints.unparsed`` instead of being guessed.

LLM hook
--------
``llm_fallback`` is an optional callable ``(question, unparsed_fragments) ->
Mapping[str, Any]``.  It is **never called when it is ``None``** (the default).
It will be wired up once the LLM provider is chosen.  Contract for that
wiring:

* it is only invoked when ``unparsed`` is non-empty;
* it may only supply values for fragments listed in ``unparsed``; the result is
  stored under ``RequestConstraints.llm_extras`` and never overwrites a field
  that the deterministic pass already filled;
* results are cached by ``question_hash`` (module-level ``_LLM_CACHE``) so a
  question is sent at most once per process.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from .models import RequestConstraints

# --------------------------------------------------------------------------
# vocab
# --------------------------------------------------------------------------

# longest first so "New York City" beats "New York" and "Greater London" beats "London"
_MARKETS = [
    "Greater London", "West Midlands", "New York City", "New York", "Twin Cities",
    "Dallas–Fort Worth", "Dallas-Fort Worth", "Delhi NCR", "Los Angeles", "Orange County",
    "Mexico City", "United States", "Canada", "US Eastern", "US Pacific", "West Coast",
    "Northeast", "Midwest", "California", "Texas", "Colorado", "Florida", "Massachusetts",
    "Seattle", "Boston", "Chicago", "Houston", "Mumbai", "Atlanta", "Hyderabad", "Pune",
    "Nashik", "Parbhani", "London",
]
_MARKET_RE = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(m) for m in _MARKETS) + r")(?![\w])"
)
_AREA_RE = re.compile(r"\barea ([A-Z])\b")
_MARKET_ALT = "|".join(re.escape(m) for m in _MARKETS)
_LANGUAGES = ["English", "Spanish", "Telugu", "Hindi", "French", "German", "Portuguese", "Tamil", "Marathi"]
_LANG_RE = re.compile(r"\b(" + "|".join(_LANGUAGES) + r")\b")

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_ALT = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_MONEY = r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_MONEY_RE = re.compile(_MONEY + r"|\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?USD\b")
_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MD_RE = re.compile(r"\b(" + _MONTH_ALT + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?!\s*(?:%|installs|qualifying))")

_LLM_CACHE: dict[str, Mapping[str, Any]] = {}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def parse_money(text: str) -> float | None:
    """First money amount in ``text``: ``$125``, ``$1,250``, ``$12.50``, ``125 USD``."""
    m = _MONEY_RE.search(text)
    if not m:
        return None
    return float((m.group(1) or m.group(2)).replace(",", ""))


def parse_all_money(text: str) -> list[float]:
    return [float((m.group(1) or m.group(2)).replace(",", "")) for m in _MONEY_RE.finditer(text)]


def _as_of_date(request: Mapping[str, Any] | None) -> date | None:
    if not request:
        return None
    raw = request.get("as_of")
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        return None


def resolve_month_day(month: str, day: int, as_of: date | None) -> str | None:
    """'Dec 15' -> ISO date; the year comes from ``as_of`` (rolled forward if far in the past)."""
    mon = _MONTHS.get(month.lower()[:4].rstrip("."), None) or _MONTHS.get(month.lower()[:3])
    if not mon or as_of is None:
        return None
    try:
        d = date(as_of.year, mon, day)
    except ValueError:
        return None
    if (as_of - d).days > 180:
        try:
            d = date(as_of.year + 1, mon, day)
        except ValueError:
            return None
    return d.isoformat()


def parse_dates(text: str, as_of: date | None) -> list[str]:
    """All dates in ``text`` as ISO strings, in order of appearance."""
    found: list[tuple[int, str]] = []
    for m in _ISO_RE.finditer(text):
        found.append((m.start(), m.group(0)))
    for m in _MD_RE.finditer(text):
        iso = resolve_month_day(m.group(1), int(m.group(2)), as_of)
        if iso:
            found.append((m.start(), iso))
    return [d for _, d in sorted(found)]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+|(?<=[.?!][’”])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _uniq(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for i in items:
        seen.setdefault(i, None)
    return list(seen)


def _find_markets(text: str) -> list[str]:
    out = [m.group(1).replace("Dallas-Fort Worth", "Dallas–Fort Worth") for m in _MARKET_RE.finditer(text)]
    out += [f"area {m.group(1)}" for m in _AREA_RE.finditer(text)]
    return _uniq(out)


# --------------------------------------------------------------------------
# sentence-level handlers.  Each returns True when it fully understood the
# sentence (so it is not reported as ``unparsed``).
# --------------------------------------------------------------------------

_OUTCOME_DEF_RE = re.compile(
    r"^(?:count\b|credit\b|treat an\b|use (?:the first paid|paid, fulfilled)|only\b.*\b(?:count|confirmed)|"
    r"for the booked ad, count|(?:an?|the)\b[^.?!]*?\b(?:counts?|credited|is one success)\b|"
    r"a kept eligible\b[^.?!]*\bis one success|a claim counts|only confirmed fulfilled|"
    r"each eligible company counts once|for this buy,? a\b[^.?!]*\bcounts once|give the ad credit only when|"
    r"use fulfilled orders for the advertised|judge the edit on|a rollout success is)",
    re.I,
)


def _h_outcome_definition(s: str, c: RequestConstraints, ctx: dict) -> bool:
    if _OUTCOME_DEF_RE.search(s) and not re.search(r"\bat least\b|\bshared cap\b|\bper arm\b", s, re.I):
        c.outcome_definition = s if c.outcome_definition is None else f"{c.outcome_definition} {s}"
        return True
    return False


def _h_account_note(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.match(r"Account note:\s*(.+)$", s)
    if not m:
        return False
    c.notes.append(s)
    body = m.group(1)
    if re.search(r"use the available room in each approved market", body, re.I):
        c.use_available_room = True
    m2 = re.search(
        r"follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero", body, re.I
    )
    if m2:
        c.conditional_followup = {"ad_id": m2.group(1), "only_if": "settled_count_zero"}
    return True


def _h_min_outcomes(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.search(r"require at least (\d+) confirmed outcomes?", s, re.I)
    if m:
        c.min_confirmed_outcomes = int(m.group(1))
        return True
    return False


def _h_reference_delivery(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.search(r"use (delivery_\d+) as the reference extract", s, re.I)
    if m:
        c.reference_delivery_id = m.group(1)
        return True
    return False


def _h_peer(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.match(r"Can we use (.+?) to set an engagement target", s)
    if m:
        c.peer_brand = m.group(1)
        return True
    return bool(
        re.search(r"past campaign report looks stronger|usable benchmark|idea from the peer creative", s, re.I)
    )


def _h_shared_cap(s: str, c: RequestConstraints, ctx: dict) -> bool:
    if not re.search(r"\bshared cap\b", s, re.I):
        return False
    m = re.search(r"shared cap covers (.+?) together", s, re.I)
    if m:
        c.shared_cap_ads = _uniq(re.findall(r"ad_\d+", m.group(1)))
        mk = _find_markets(s)
        if len(mk) == 1:
            c.shared_cap_market = mk[0]
        sc = re.findall(r"scope_\d+", s)
        if len(sc) == 1:
            c.shared_cap_scope = sc[0]
        return True
    m = re.search(r"published and effective on (.+?) (was|is|will be) " + _MONEY, s, re.I)
    if m:
        dates = parse_dates(m.group(1), ctx["as_of"])
        amount = float(m.group(3).replace(",", ""))
        if dates:
            c.shared_cap_history.append(
                {"effective_on": dates[0], "cap_usd": amount, "tense": m.group(2).lower()}
            )
            return True
    return False


def _h_value_terms(s: str, c: RequestConstraints, ctx: dict) -> bool:
    handled = False
    m = re.search(r"terms published and effective on (.+?) (?:are|is)\b", s, re.I)
    if m:
        dates = parse_dates(m.group(1), ctx["as_of"])
        if dates:
            c.value_terms_effective_on = dates[0]
        pairs = re.findall(
            _MONEY + r"(?:\s+per\s+[\w\- ]+?)?\s+for\s+(ad_\d+)", s[m.end():], re.I
        )
        for amount, ad in pairs:
            c.value_terms[ad] = float(amount.replace(",", ""))
        handled = bool(pairs) and bool(dates)
        if not handled:
            return False
    if re.search(r"amounts already reflect returns and offer credits", s, re.I):
        c.value_terms_include_returns_and_credits = True
        handled = True
    if re.search(r"calculate value using the signed contribution per qualifying unit", s, re.I):
        handled = True
    if re.search(r"maximi[sz]e the contribution from retained eligible units", s, re.I):
        handled = True
    return handled


def _h_block_rules(s: str, c: RequestConstraints, ctx: dict) -> bool:
    handled = False
    if re.search(r"book at most one complete block at its signed amount", s, re.I):
        c.max_blocks = 1
        c.blocks_indivisible = True
        handled = True
    if re.search(r"\bno partial blocks\b", s, re.I):
        c.blocks_indivisible = True
        handled = True
    if re.search(r"for each block, divide its quoted budget by the historical spend", s, re.I):
        c.projection_rule = "floor(block_price / historical_ad_spend * historical_qualifying_outcomes)"
        handled = True
    if re.search(r"round the projected count down to a whole outcome", s, re.I):
        handled = True
    if re.search(r"reservations are full-budget alternatives", s, re.I):
        c.reservations_full_budget = True
        c.blocks_indivisible = True
        handled = True
    if re.search(r"use at most one and leave the budget unallocated if neither", s, re.I):
        c.max_blocks = 1
        c.leave_unallocated_if_nonpositive = True
        handled = True
    if re.search(r"for each, project whole qualifying outcomes by multiplying its reservation price", s, re.I):
        c.projection_rule = "floor(reservation_price * historical_outcomes / historical_ad_spend)"
        handled = True
    if re.search(r"use the signed contribution per qualifying order before incentives", s, re.I):
        c.net_value_rule = (
            "net = outcomes * (signed_contribution_per_order - per_order_incentive) - reservation_price"
        )
        handled = True
    if re.search(r"use the settled historical secondary rate to check eligibility", s, re.I):
        c.eligibility_by_settled_secondary = True
        handled = True
    if re.search(r"We can run one more " + _MONEY + r" block for", s):
        amt = parse_money(s)
        c.block_options.append({"label": "block", "total_usd": amt, "components": [], "indivisible": False})
        if c.stated_budget_usd is None:
            c.stated_budget_usd = amt
        handled = True
    if re.search(r"\bup to (?:[\w ’']+? )?caps?\b", s, re.I):
        c.fund_up_to_caps = True
        handled = True
    return handled


def _h_priced_test(s: str, c: RequestConstraints, ctx: dict) -> bool:
    handled = False
    m = re.search(r"at least " + _MONEY + r" of media (?:per|for each) arm", s, re.I)
    if m:
        c.per_arm_media_usd = float(m.group(1).replace(",", ""))
        c.test_arms = 2
        handled = True
    m = re.search(r"experiment at " + _MONEY + r" of media for each arm", s, re.I)
    if m:
        c.per_arm_media_usd = float(m.group(1).replace(",", ""))
        c.test_arms = 2
        handled = True
    m = re.search(_MONEY + r"-per-arm minimum", s, re.I)
    if m:
        c.per_arm_media_usd = float(m.group(1).replace(",", ""))
        c.test_arms = 2
        handled = True
    m = re.search(r"one-time " + _MONEY + r" setup fee", s, re.I)
    if m:
        c.setup_fee_usd = float(m.group(1).replace(",", ""))
        handled = True
    m = re.search(r"(\d+)\s+(?:recipients|people|users|households)\s+per arm", s, re.I)
    if m:
        c.recipients_per_arm = int(m.group(1))
        handled = True
    m = re.search(r"(\d+)\s+(?:sends|recipients|emails|messages|impressions)\s+(?:a|per)\s+day", s, re.I)
    if m:
        c.daily_capacity = int(m.group(1))
        handled = True
    m = re.search(r"(\d+)[- ]day (?:review|settlement|settling) (?:window|period)", s, re.I)
    if m:
        c.review_days = int(m.group(1))
        handled = True
    if re.search(r"signed (?:new york )?placement quote|signed production note|signed test inventory|approved slot quotes|current signed quote|signed block quotes|signed .{0,30}quote", s, re.I):
        c.price_from_signed_quote = True
        handled = handled or bool(c.result_deadline)
    return handled


def _h_deadline(s: str, c: RequestConstraints, ctx: dict) -> bool:
    """Result / readout / review deadline stated as a calendar date."""
    as_of = ctx["as_of"]
    handled = False
    m = re.search(
        r"\b(?:by|before)\s+(?:the\s+)?(" + _MONTH_ALT + r"\.?\s+\d{1,2})\b(?:\s+(?:result deadline|readout|review))?", s
    )
    if m and re.search(r"report|settle|result|readout|deadline|window|arms", s, re.I):
        dates = parse_dates(m.group(1), as_of)
        if dates:
            c.result_deadline = dates[0]
            c.result_deadline_raw = m.group(1)
            handled = True
    m = re.search(r"(" + _MONTH_ALT + r"\.?\s+\d{1,2})\s+(result deadline|readout)", s)
    if m:
        dates = parse_dates(m.group(1), as_of)
        if dates:
            c.result_deadline = dates[0]
            c.result_deadline_raw = m.group(1)
            handled = True
    m = re.search(r"\breview (?:is|closes) on (" + _MONTH_ALT + r"\.?\s+\d{1,2})", s)
    if m:
        dates = parse_dates(m.group(1), as_of)
        if dates:
            c.review_date = dates[0]
            handled = True
    return handled


def _h_worst_case(s: str, c: RequestConstraints, ctx: dict) -> bool:
    audit = ctx["audit"]
    handled = False
    m = re.search(
        r"fixed (\d+)-checkout cohort: (\d+) have been adjudicated and (\w+) are unresolved", s, re.I
    )
    if m:
        audit["cohort_size"] = int(m.group(1))
        audit["adjudicated"] = int(m.group(2))
        audit["unresolved"] = _word_to_int(m.group(3))
        handled = True
    if re.search(r"each unresolved checkout can add at most one misroute and that the denominator stays (\d+)", s, re.I):
        audit["max_events_per_unresolved"] = 1
        audit["denominator_fixed"] = True
        handled = True
    m = re.search(r"records (\d+) misroutes? among the (\d+) adjudicated", s, re.I)
    if m:
        audit["observed_events_adjudicated"] = int(m.group(1))
        handled = True
    m = re.search(r"worst-case rate to be at or below the (\d+(?:\.\d+)?)% limit", s, re.I)
    if m:
        audit["limit_pct"] = float(m.group(1))
        audit["require_worst_case_within_limit"] = True
        handled = True
    if re.search(r"assume no new reports after the request cutoff", s, re.I):
        audit["assume_no_new_reports"] = True
        handled = True
    if re.search(r"report the best- and worst-case rates", s, re.I):
        c.worst_case_requested = True
        handled = True
    if re.search(r"find the latest routing audit", s, re.I):
        handled = True
    return handled


def _word_to_int(w: str) -> int | None:
    words = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    return int(w) if w.isdigit() else words.get(w.lower())


def _h_audited_rate(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.search(r"audited rate must be at least (\d+(?:\.\d+)?)%", s, re.I)
    if m:
        c.audited_rate_floor_pct = float(m.group(1))
        return True
    if re.match(r"Divide audited\b", s):
        c.audited_rate_definition = s
        return True
    if re.match(r"(?:The audit (?:combines|includes)|It excludes|This booking audit includes)\b", s):
        c.audited_rate_definition = (c.audited_rate_definition + " " if c.audited_rate_definition else "") + s
        return True
    return False


def _h_audit_rules(s: str, c: RequestConstraints, ctx: dict) -> bool:
    handled = False
    if re.search(r"use its latest published snapshot even if reconciliation is pending", s, re.I):
        c.use_latest_published_audit_snapshot = True
        handled = True
    if re.search(r"if the latest audit is pending, defer that ad", s, re.I):
        c.defer_ad_with_pending_audit = True
        handled = True
    if re.search(r"require zero live-mode misroutes|require a clean live-mode audit", s, re.I):
        c.zero_tolerance_checks.append(s)
        handled = True
    if re.search(r"latest signed [\w-]+ reconciliation available at the cutoff replaces earlier signed snapshots", s, re.I):
        c.latest_signed_snapshot_supersedes = True
        handled = True
    if re.search(r"dashboard export marked operational can help explain demand", s, re.I):
        c.dashboard_is_explanatory_only = True
        handled = True
    if re.search(r"first-attempt floor and the zero-misroute requirement apply separately", s, re.I):
        c.checks_apply_separately = True
        handled = True
    if re.search(r"corrected retry can count as an eventual qualifying checkout but cannot pass", s, re.I):
        handled = True
    if re.search(r"spend only if both safety checks pass", s, re.I):
        c.checks_apply_separately = True
        handled = True
    if re.search(r"signed off on a minimum share of relevant companies", s, re.I):
        handled = True
    if re.search(r"leave the (?:budget|money) open if neither", s, re.I):
        c.leave_budget_open_if_none_qualify = True
    if handled:
        c.audit_rules.append(s)
    return handled


def _h_placement_requirement(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.match(r"Placement approval requires the shipped creative to use (.+?)\.?$", s)
    if m:
        c.required_creative = m.group(1)
        return True
    return False


def _h_draft_test(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.search(r"draft creative question is [‘'“\"](.+?)[’'”\"]\s*$", s)
    if m:
        c.draft_test_question = m.group(1)
        return True
    if re.search(r"the test is awaiting approval", s, re.I):
        c.draft_test_status = "awaiting_approval"
        return True
    return False


def _h_budget_statement(s: str, c: RequestConstraints, ctx: dict) -> bool:
    patterns = [
        r"(?:next|last) " + _MONEY,
        r"(?:has|have) " + _MONEY + r" left",
        r"split " + _MONEY + r" across",
        r"with " + _MONEY + r" available",
        _MONEY + r" (?:available|on hand)",
        r"(?:place|commit) today.s " + _MONEY,
        r"the " + _MONEY + r" (?:on hand|available)",
        r"Divide the " + _MONEY,
        r"Then split the " + _MONEY,
        r"the existing " + _MONEY,
        r"how much of the " + _MONEY,
        r"for the " + _MONEY + r" decision",
        r"from the " + _MONEY + r" available",
        r"has " + _MONEY + r" to commit",
    ]
    for p in patterns:
        m = re.search(p, s, re.I)
        if m and c.stated_budget_usd is None:
            c.stated_budget_usd = float(m.group(1).replace(",", ""))
            return True
        if m:
            return True
    return False


def _h_restated_limit(s: str, c: RequestConstraints, ctx: dict) -> bool:
    m = re.search(r"when the client is optimizing for (.+?) and caps the (.+?) at (\d+(?:\.\d+)?)%", s, re.I)
    if m:
        c.restated_outcome_phrase = m.group(1)
        c.restated_secondary_limit_pct = float(m.group(3))
        c.restated_secondary_operator = "<="
        return True
    m = re.search(r"client needs (.+?) and wants a plan before the booking deadline", s, re.I)
    if m:
        c.restated_outcome_phrase = m.group(1)
        return True
    m = re.search(r"(?:to support|actually use for|spend for|delivery for|credits a single creative edit for the improvement in|disappointing launch for) (.+?)(?: before the next operating cutoff|, and how would you| \?|\?)", s, re.I)
    if m and c.restated_outcome_phrase is None:
        c.restated_outcome_phrase = m.group(1).strip()
    return False  # informative only; sentence still classified by other handlers


def _h_fixed_options(s: str, c: RequestConstraints, ctx: dict) -> bool:
    """Inline 'Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders ...' options."""
    m = re.match(r"(?P<label>[A-Z][\w\- ]+?): spend (?P<body>.+)$", s)
    if m:
        comps = []
        comp_re = re.compile(
            r"\$(\d+(?:\.\d+)?) on (?:(" + _MARKET_ALT + r") )?(ad_\d+)(?: in (" + _MARKET_ALT + r"))?"
            r" for (\d+)(?: qualifying orders?)?(?: from (\d+) installs)?(?: with (\d+) expected uninstalls?)?"
        )
        for cm in comp_re.finditer(m.group("body")):
            comps.append(
                {
                    "ad_id": cm.group(3),
                    "market": cm.group(2) or cm.group(4),
                    "spend_usd": float(cm.group(1)),
                    "qualifying_outcomes": int(cm.group(5)),
                    "installs": int(cm.group(6)) if cm.group(6) else None,
                    "expected_secondary_events": int(cm.group(7)) if cm.group(7) else None,
                }
            )
        if comps:
            c.block_options.append(
                {
                    "label": m.group("label"),
                    "components": comps,
                    "total_usd": sum(x["spend_usd"] for x in comps),
                    "indivisible": True,
                }
            )
            return True
        return False
    m = re.match(r"The bundle projects (\d+) uninstalls? from (\d+) (.+?) installs and (\d+) from (\d+) (.+?) installs", s)
    if m:
        ctx["bundle_projection"] = [
            (m.group(3), int(m.group(1)), int(m.group(2))),
            (m.group(6), int(m.group(4)), int(m.group(5))),
        ]
        return True
    if re.match(r"The signed media plan offers (\w+) fixed booking options", s):
        return True
    if re.search(r"buy each option at most once", s, re.I):
        c.max_blocks = None
        ctx["each_option_once"] = True
        return True
    m = re.search(r"The bundle overlaps both standalone buys", s)
    if m:
        ctx["bundle_overlaps"] = True
        return True
    if re.search(r"booking options and projected counts are fixed and cannot be prorated", s, re.I):
        c.blocks_indivisible = True
        return True
    m = re.search(r"Apply the (\d+(?:\.\d+)?)% secondary limit to the rollout using its combined projected", s)
    if m:
        c.rollout_secondary_limit_pct = float(m.group(1))
        return True
    if re.search(r"signed plan uses the account-wide (\d+(?:\.\d+)?)% rate for rollout approval", s):
        return True
    m = re.search(r"There is also a (\d+(?:\.\d+)?)% (?:\w+ )?cap in every funded market", s)
    if m:
        c.per_market_secondary_cap_pct = float(m.group(1))
        return True
    if re.search(r"use the sqlite scope and current ad caps|state the planned counts and which option", s, re.I):
        return True
    return False


_CREATIVE_CONSTRAINT_RE = re.compile(
    r"\b(keep the (?:general )?(?:pdf|copy|\w+ and cta|current cta)|preserve the|must run in full|"
    r"no (?:other asset|alternate artwork)|display only|inside the (?:clearance|approved)|"
    r"keep the currently approved cue|approved (?:language|sku))",
    re.I,
)


def _h_creative_constraint(s: str, c: RequestConstraints, ctx: dict) -> bool:
    if _CREATIVE_CONSTRAINT_RE.search(s):
        c.creative_constraints.append(s)
        return True
    return False


def _h_closed_market(s: str, c: RequestConstraints, ctx: dict) -> bool:
    handled = False
    for m in re.finditer(r"\b(" + _MARKET_ALT + r") is closed\b", s):
        c.closed_markets.append(m.group(1))
        handled = True
    for m in re.finditer(r"(?:is out of|has run out of|ran out of) (" + _MARKET_ALT + r") (?:delivery|pickup|appointment)? ?slots", s):
        c.closed_markets.append(m.group(1))
        handled = True
    for m in re.finditer(r"\b(" + _MARKET_ALT + r")\b[^.?!]{0,40}\b(?:has|have) stopped taking (?:appointments|bookings)", s):
        c.closed_markets.append(m.group(1))
        handled = True
    return handled


_HANDLERS: list[Callable[[str, RequestConstraints, dict], bool]] = [
    _h_account_note,
    _h_min_outcomes,
    _h_reference_delivery,
    _h_peer,
    _h_shared_cap,
    _h_value_terms,
    _h_block_rules,
    _h_fixed_options,
    _h_worst_case,
    _h_audited_rate,
    _h_audit_rules,
    _h_placement_requirement,
    _h_draft_test,
    _h_deadline,
    _h_priced_test,
    _h_closed_market,
    _h_restated_limit,
    _h_budget_statement,
    _h_creative_constraint,
    _h_outcome_definition,
]

# a sentence that has none of these cannot be "constraint-looking"
_CONSTRAINT_TRIGGER = re.compile(
    r"(?<!per )\$\s?\d|\b\d+(?:\.\d+)?\s?%|\bat (?:least|most)\b|\bno more than\b|\bonly if\b|\bsetup fee\b|\bper arm\b|"
    r"\brequire\b|\bspend only if\b|\bminimum (?:share|of|spend)\b|"
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b|\d{4}-\d{2}-\d{2}|\bat or (?:below|above)\b|"
    r"\bis closed\b|\bstopped taking\b|\bout of (?:[\w ]+ )?slots\b|\bno spend room\b|\bzero cap\b",
    re.I,
)


# --------------------------------------------------------------------------
# archetype classification
# --------------------------------------------------------------------------

def _any(text: str, *patterns: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


# (archetype_id, predicate(text)) -- order is the output order.  Predicates are
# regexes over the whole lower-cased question; keep them narrow.
_ARCHETYPE_RULES: list[tuple[str, Callable[[str], bool]]] = [
    ("peer_benchmark_report", lambda t: _any(t, r"past campaign report looks stronger", r"usable benchmark")),
    (
        "peer_creative_idea",
        lambda t: _any(
            t, r"set an engagement target", r"idea from the peer creative", r"peer creative", r"peer performance",
            r"\bborrow(?:ing)?\b.*\b(?:angle|detail|idea)", r"worth borrowing",
        ),
    ),
    ("breakdown_dimension", lambda t: _any(t, r"which breakdown matters")),
    ("min_confirmed_outcomes", lambda t: _any(t, r"at least \d+ confirmed outcomes")),
    ("next_creative_under_cap", lambda t: _any(t, r"which creative earns the next \$")),
    (
        "fixed_block_booking",
        lambda t: _any(
            t, r"complete block", r"no partial blocks", r"cannot be prorated", r"\bone (?:\w+ ){0,3}block\b",
            r"\bsigned block", r"\boffered .{0,20}blocks?\b", r"which signed block", r"full-budget alternatives",
            r"fixed booking options", r"\bblock expected to support\b", r"\bactivation block\b",
            r"\bwhich signed booking\b", r"\bboth approved booking\b", r"\bsigned reservations\b",
        ),
    ),
    ("fixed_option_bundle", lambda t: _any(t, r"two-market bundle", r"fixed booking options")),
    ("full_budget_net_value_reservation", lambda t: _any(t, r"full-budget alternatives")),
    (
        "value_terms_in_question",
        lambda t: _any(t, r"signed contribution terms published and effective on", r"contribution per qualifying unit"),
    ),
    ("completed_ab_followup_test", lambda t: _any(t, r"report both completed arms")),
    ("creative_edit_credit_claim", lambda t: _any(t, r"credits a single creative edit")),
    (
        "priced_test",
        lambda t: _any(
            t, r"of media (?:per|for each) arm", r"per-arm minimum", r"setup fee", r"price the (?:london |\w+ )?(?:video )?(?:experiment|test)",
            r"to price the test", r"signed (?:production note|test inventory|quote)", r"approved slot quotes",
            r"current signed quote", r"larger sample if both fit", r"largest feasible slot",
        ),
    ),
    ("rollout_then_test_slot", lambda t: _any(t, r"assess a separate test slot", r"fund the approved rollout placements")),
    (
        "test_deadline_check",
        lambda t: _any(
            t, r"(?:report|settle|result|readout)[^.?!]{0,40}\b(?:by|before) (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
            r"\bby (?:the )?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d+ (?:readout|review)",
            r"result by that review", r"result deadline",
            r"whether the budget and any stated review date support it",
        ),
    ),
    ("shared_cap_with_history", lambda t: _any(t, r"\bshared cap\b")),
    ("account_note_available_room", lambda t: _any(t, r"account note: use the available room")),
    ("conditional_followup_test", lambda t: _any(t, r"only if the current cohort has a settled count of zero")),
    ("placement_approval_creative", lambda t: _any(t, r"placement approval requires")),
    ("draft_test_pending_approval", lambda t: _any(t, r"draft creative question", r"test is awaiting approval")),
    ("funnel_vs_final_disagreement", lambda t: _any(t, r"and the final result disagree")),
    ("additional_spend_headroom", lambda t: _any(t, r"which additional spend can we actually use")),
    ("market_split", lambda t: _any(t, r"how should we split \$\d+ across the two approved markets")),
    (
        "signed_reconciliation_supersedes",
        lambda t: _any(t, r"latest signed [\w-]+ reconciliation available at the cutoff replaces"),
    ),
    ("audited_rate_floor", lambda t: _any(t, r"audited rate must be at least")),
    (
        "language_comparison",
        lambda t: _any(t, r"\b(?:english|spanish)\b.{0,40}\barms?\b", r"\btelugu version\b", r"\btranslation\b", r"\bspanish (?:delivery|variant)\b"),
    ),
    (
        "dual_safety_check",
        lambda t: _any(t, r"require zero live-mode misroutes", r"clean live-mode audit", r"both safety checks"),
    ),
    ("worst_case_audit", lambda t: _any(t, r"worst-case", r"unresolved")),
    ("apply_proposed_edit", lambda t: _any(t, r"review the a/b report", r"apply the proposed creative edit")),
    (
        "metric_leader_check",
        lambda t: _any(
            t, r"volume leader", r"apparent winner", r"most installs", r"install leaders", r"highest verified-publish count",
            r"most confirmed two-channel", r"largest number of", r"most eligible fulfilled units", r"historic area b delivery looks stronger",
            r"high number of scheduled announcements", r"overseas signup report", r"install chart",
            r"gross orders", r"zero misroutes for one cohort", r"counts individual phone activity", r"form-submission story",
            r"raw booking volume", r"most (?:eligible )?fulfilled", r"order starts came in", r"treatment looks better on the dashboard",
            r"strong fold8 challenger", r"reported caption lift", r"cheaper .{0,30}but",
        ),
    ),
    (
        "stress_test_one_more_event",
        lambda t: _any(
            t, r"one additional return", r"second substitution", r"one of the currently verified projects failed",
            r"one credited order were reversed", r"most additional misroutes", r"enough room for a substitution error",
            r"would be treated as .{0,20} rejection", r"largest number of [\w ]{0,30}that .{0,40}could tolerate", r"could tolerate",
        ),
    ),
    (
        "creative_asset_eligibility",
        lambda t: _any(
            t, r"signed (?:placement|render|production|creative|storefront|safety|artwork)", r"placement note", r"placement approval",
            r"current (?:sign-off|handoff|brief)", r"\bclearance\b", r"inventory (?:note|requirement)", r"approval records?",
            r"production (?:note|rule|sign-off|clearance)", r"sign-off", r"signed .{0,30}conditions", r"latest (?:inventory|handoff)",
            r"active handoff", r"current handoff", r"trafficking note", r"account clearance", r"approved context", r"live brief",
            r"served (?:cut|playback)", r"what actually ran", r"what played", r"actual (?:art|image|footage|product image|shoe|copy|clips|creative)",
            r"\bthumbnails\b", r"inventory-approved", r"hard stop", r"portion viewers saw", r"delivered (?:opening|cuts|safety)",
            r"the clip itself", r"live production",
        ),
    ),
    (
        "video_segment_analysis",
        lambda t: _any(
            t, r"timestamp", r"first seconds", r"opening shot", r"playback", r"video segment", r"footage", r"booth cut",
            r"without sound", r"\bclip itself\b", r"delivered (?:cuts|opening)", r"delivered starbucks cuts",
        ),
    ),
    (
        "pending_evidence_revisit",
        lambda t: _any(
            t, r"\bpending\b", r"unfinished", r"will arrive tomorrow", r"revisit", r"unresolved", r"still coming in",
            r"if its rate cleared", r"if that variant cleared",
        ),
    ),
    (
        "capacity_blocked_market",
        lambda t: _any(
            t, r"\bis closed\b", r"out of .{0,30}slots", r"run out of", r"stopped taking", r"has already assigned", r"\bcap binds\b",
            r"room (?:if|where)", r"top-up", r"fills the best", r"stock note limits", r"inventory reservation", r"reopen",
            r"remaining .{0,20}delivery that can actually take the balance", r"leave room where",
        ),
    ),
    (
        "evidence_reconciliation",
        lambda t: _any(
            t, r"\breconcil", r"\bdashboard\b", r"assignment audit", r"source audit", r"eligibility audit", r"signed seven-day",
            r"reconstruct", r"recover the observed", r"copied .{0,20}requests", r"city name alone", r"wrong answer", r"newer result than", r"latest signed [\w-]+ reconciliation",
        ),
    ),
    (
        "experiment_readout",
        lambda t: _any(
            t, r"completed (?:comparison|test|trial)", r"finished test", r"completed a/b", r"\bexperiment\b", r"assigned-arm",
            r"the experiment", r"historical test", r"what the (?:existing )?comparison supports", r"what the readout supports",
            r"finished a/b", r"explain the (?:result|historical)", r"completed arms", r"a/b result", r"\btrial\b", r"existing experiment",
            r"proposed creative (?:edit|change|comparison)", r"two delivery blocks", r"comparison actually establish",
            r"what ran, what the trial measured", r"explain the completed",
        ),
    ),
    (
        "secondary_headroom_report",
        lambda t: _any(t, r"percentage-point (?:gap|cushion)", r"how close .{0,60} (?:ceiling|floor|limit)", r"points of room"),
    ),
    (
        "spend_order_ranking",
        lambda t: _any(
            t, r"order in which", r"spending order", r"which booking to call first", r"book the .{0,20} first",
            r"reserve .{0,30}\border\b", r"fully booked up to", r"fund the supported .{0,30}first",
            r"reserve the supported rollout .{0,40}first", r"first book the current",
        ),
    ),
    (
        "creative_brief_request",
        lambda t: _any(
            t, r"survive a refresh", r"carry over to a refresh", r"tell the designer", r"brief for one new", r"what should the ad say",
            r"what exactly should we keep visible", r"must be displayed", r"what the caption and button need to retain",
            r"what (?:to|should) (?:preserve|stay|remain|be retained)", r"what should remain in the artwork", r"keep in a shorter version",
            r"exact cue belongs", r"what should stay", r"what visual element", r"on-screen wording must be retained",
            r"which cards should survive", r"what to preserve", r"what should a .{0,30}see in the image", r"write a testable sentence",
            r"which detail is worth borrowing",
        ),
    ),
]


_OWN_READOUT_FAMILIES = {
    "completed_ab_followup_test", "apply_proposed_edit", "draft_test_pending_approval",
    "creative_edit_credit_claim", "rollout_then_test_slot",
}


def classify_archetypes(question: str) -> list[str]:
    """Stable snake_case archetype ids for ``question`` (never empty)."""
    t = " ".join(question.split())
    t_rules = t.replace("cite the specific timestamp, image detail, or line of copy", "")
    out = [aid for aid, pred in _ARCHETYPE_RULES if pred(t_rules)]
    if "experiment_readout" in out and set(out) & _OWN_READOUT_FAMILIES:
        out.remove("experiment_readout")
    if not out:
        out = ["general_allocation"]
    return out


# --------------------------------------------------------------------------
# flags
# --------------------------------------------------------------------------

def _set_flags(q: str, c: RequestConstraints) -> None:
    t = q.lower()
    c.peer_benchmark = bool(
        c.reference_delivery_id or c.peer_brand or "peer_benchmark_report" in c.archetypes or "peer_creative_idea" in c.archetypes
    )
    c.asks_for_breakdown = "which breakdown" in t
    c.worst_case = "worst-case" in t or "worst case" in t
    c.asks_for_language_comparison = "language_comparison" in c.archetypes
    c.asks_to_cite_creative_detail = bool(re.search(r"cite the specific timestamp, image detail, or line of copy", t))
    t_no_generic = re.sub(r"cite the specific timestamp, image detail, or line of copy", "", t)
    c.asks_for_timestamp = bool(
        re.search(r"timestamp|give its timestamp|opening shot.{0,40}timestamp", t_no_generic)
    )
    c.asks_for_test = bool(
        re.search(
            r"\ba/b test\b|\btest (?:slot|inventory)|\b(?:propose|recommend|design|draft|sketch|specify|suggest|give|write|assess|test)\b[^.?!]{0,60}\b(?:test|comparison|experiment|rerun|edit)\b"
            r"|how would you test|follow-up|clean (?:next )?(?:test|comparison)|next test|should (?:a )?(?:test|comparison)|recommend a comparison"
            r"|can the team run a meaningful|(?:test|experiment) (?:by|before)|what a/b test|propose .{0,30}test|useful comparison|rerun|test would|a test that",
            t,
        )
    )
    c.asks_for_creative_brief = "creative_brief_request" in c.archetypes
    c.asks_for_forecast = bool(
        re.search(r"\bproject(?:ed|s|ion)?\b|\bforecast|\bexpected (?!result|output)|if (?:its|that) .{0,20}cleared|\bwould beat\b", t)
    ) or "fixed_block_booking" in c.archetypes and bool(c.projection_rule)
    c.asks_for_counts = bool(
        re.search(
            r"which reported counts|planned counts|reviewed (?:rejection |no-show )?counts|household count|how many (?!dollars)|"
            r"counts? (?:behind|support)|reported counts|counts behind|count of|identify a concrete example|"
            r"observed (?:net )?(?:difference|contribution)|per \$100|per dollar|per 100 playbacks|share of",
            t,
        )
    )
    c.asks_for_stress_test = "stress_test_one_more_event" in c.archetypes
    c.asks_for_spend_order = "spend_order_ranking" in c.archetypes
    c.asks_for_market_split = "market_split" in c.archetypes or bool(
        re.search(r"split the \$\d+|across the two approved markets|by market", t)
    )
    c.asks_about_pending_evidence = "pending_evidence_revisit" in c.archetypes
    c.worst_case_requested = c.worst_case_requested or c.worst_case


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------

def extract_constraints(
    question: str,
    request: Mapping[str, Any] | None = None,
    *,
    llm_fallback: Callable[[str, list[str]], Mapping[str, Any]] | None = None,
) -> RequestConstraints:
    """Extract structured constraints from ``question``.

    ``request`` (optional) is the structured CSV row; only ``as_of`` is used,
    to resolve year-less dates such as ``Dec 15``.

    ``llm_fallback`` is a hook that is **not called when ``None``**.  It will be
    wired after the LLM provider is chosen; see the module docstring for the
    contract (only fills fields listed in ``unparsed``, cached by question hash).
    """
    q = " ".join(question.split())
    c = RequestConstraints()
    c.question_hash = hashlib.sha1(q.encode("utf-8")).hexdigest()[:16]
    c.archetypes = classify_archetypes(q)

    as_of = _as_of_date(request)
    ctx: dict[str, Any] = {"as_of": as_of, "audit": {}}

    # references
    c.named_ads = _uniq(re.findall(r"\bad_\d+\b", q))
    c.named_deliveries = _uniq(re.findall(r"\bdelivery_\d+\b", q))
    c.named_scopes = _uniq(re.findall(r"\bscope_\d+\b", q))
    # peer brand names are not markets; markets are matched from the gazetteer only
    c.named_markets = _find_markets(q)
    c.named_languages = _uniq(_LANG_RE.findall(q))

    unparsed: list[str] = []
    for s in split_sentences(q):
        consumed = False
        for h in _HANDLERS:
            if h(s, c, ctx):
                consumed = True
        if not consumed and _CONSTRAINT_TRIGGER.search(s):
            unparsed.append(s)

    # post-processing -----------------------------------------------------
    c.closed_markets = _uniq(c.closed_markets)
    if ctx["audit"]:
        c.worst_case_audit = ctx["audit"]
    if c.shared_cap_history:
        _resolve_shared_cap(c, as_of)
    if "bundle_projection" in ctx:
        for label_market, events, installs in ctx["bundle_projection"]:
            for opt in c.block_options:
                if len(opt.get("components", [])) > 1:
                    for comp in opt["components"]:
                        if comp["market"] == label_market:
                            comp["installs"] = installs
                            comp["expected_secondary_events"] = events
    if ctx.get("bundle_overlaps"):
        c.option_overlap = [o["label"] for o in c.block_options if len(o.get("components", [])) > 1]
    if c.test_arms is None and re.search(r"two-arm|both arms", q, re.I):
        c.test_arms = 2
    if c.review_date and re.search(r"result by that review", q, re.I) and c.result_deadline is None:
        c.result_deadline = c.review_date
        c.result_deadline_raw = "that review"
    _set_flags(q, c)
    c.unparsed = unparsed

    if llm_fallback is not None and c.unparsed:  # pragma: no cover - hook, wired later
        cached = _LLM_CACHE.get(c.question_hash)
        if cached is None:
            cached = _LLM_CACHE[c.question_hash] = dict(llm_fallback(q, list(c.unparsed)))
        c.llm_extras = dict(cached)
    return c


def _resolve_shared_cap(c: RequestConstraints, as_of: date | None) -> None:
    """Cap in force = latest history entry effective on/before ``as_of`` (all entries if no as_of)."""
    hist = sorted(c.shared_cap_history, key=lambda h: h["effective_on"])
    eligible = [h for h in hist if as_of is None or date.fromisoformat(h["effective_on"]) <= as_of]
    for h in hist:
        h["status"] = "superseded"
    if eligible:
        cur = eligible[-1]
        cur["status"] = "in_force"
        c.shared_cap_usd = cur["cap_usd"]
        c.shared_cap_effective_on = cur["effective_on"]
    for h in hist:
        if h["status"] == "superseded" and as_of is not None and date.fromisoformat(h["effective_on"]) > as_of:
            h["status"] = "future"
    c.shared_cap_history = hist
