"""Extract explicit, numerical rollout terms from a client's request."""

import re


MONEY = r"\d+(?:,\d{3})*(?:\.\d+)?"


def booking_terms(request):
    text = request["question"]
    minimum = re.search(r"at least\s+(\d+)\s+confirmed outcomes", text, re.I)
    scope = re.search(r"shared cap covers ([^.]+?) together", text, re.I)
    published = re.findall(r"shared cap published and effective on\s+(\d{4}-\d\d-\d\d)"
                           rf"\s+(?:was|is)\s+\$({MONEY})", text, re.I)
    visible = [(date, value.replace(",", "")) for date, value in published
               if date <= request["as_of"]]
    fixed = re.search(rf"one more\s+\$({MONEY})\s+block", text, re.I)
    if re.search(r"no partial blocks|one complete block at its signed amount", text, re.I):
        mode = "signed_block"
    elif "full-budget alternatives" in text.casefold():
        mode = "full_budget"
    elif fixed:
        mode = "quoted_block"
    else:
        mode = "divisible"
    return {
        "mode": mode,
        "fixed_price_usd": float(fixed[1].replace(",", "")) if fixed else None,
        "min_confirmed_outcomes": int(minimum[1]) if minimum else 0,
        "zero_live_misroutes_required": bool(re.search(
            r"require\s+(?:zero|0)\s+live[- ]mode misroutes", text, re.I)),
        "shared_ad_ids": re.findall(r"\bad_\w+\b", scope[1]) if scope else [],
        "shared_cap_usd": float(max(visible)[1]) if visible else None,
        "shared_cap_date": max(visible)[0] if visible else None,
    }
