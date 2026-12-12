"""Bounded, traceable calculations to answer follow-up questions in a media brief."""

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from math import floor


def latest(rows, key):
    by_key = {}
    for row in rows:
        k = key(row)
        if k not in by_key or row["reported_on"] > by_key[k]["reported_on"]:
            by_key[k] = row
    return list(by_key.values())


def _pct(n, d):
    return 100 * n / d if n is not None and d else None


def _label(name):
    return name.replace("_", " ")


class Findings:
    def __init__(self):
        self.notes = []
        self.refs = {}
        self.extras = defaultdict(dict)
        self.trace = []

    def add(self, kind, message, sources):
        unique = list(dict.fromkeys(s for s in sources if s))
        self.notes.append(message)
        self.trace.append({"calculation": kind, "result": message, "source_ids": unique})
        for source in unique:
            self.refs.setdefault(source, message)

    def result(self):
        return {
            "rationale": self.notes,
            "evidence_refs": [{"source_id": key, "detail": value} for key, value in self.refs.items()],
            "metric_extras": dict(self.extras),
            "trace": self.trace,
        }


def reporting_window(report):
    description = report.get("measurement_definition") or ""
    match = re.search(r"(\d{4}-\d{2}-\d{2}) through (\d{4}-\d{2}-\d{2})", description)
    if not match:
        return None, "unreported window"
    start, end = map(date.fromisoformat, match.groups())
    return (end - start).days + 1, f"{start.isoformat()} to {end.isoformat()}"


def engagement_readout(delivery, rows):
    """Keep sessions, impressions, and the definition of each numerator paired."""
    relevant = {r["event"]: r for r in latest(rows, lambda r: r["event"])}
    for event, denominator_event in (
        ("outbound_click", None),
        ("engagement_interaction", None),
        ("landing_engaged_session", "landing_page_session"),
    ):
        if event not in relevant:
            continue
        numerator = relevant[event]
        den_row = relevant.get(denominator_event)
        denominator = den_row["count"] if den_row else (None if denominator_event else delivery["impressions"])
        ids = [numerator["report_id"], den_row["report_id"] if den_row else delivery["delivery_id"]]
        if numerator["count"] is None or not denominator:
            continue
        days, window = reporting_window(numerator)
        descriptions = [r.get("measurement_definition") or "" for r in [numerator, den_row] if r]
        partial = any("partial" in s.lower() or "incomplete" in s.lower() for s in descriptions)
        return dict(
            event=event,
            denominator_event=denominator_event or "impressions",
            numerator=numerator["count"],
            denominator=denominator,
            days=days,
            window=window,
            rate=_pct(numerator["count"], denominator),
            partial=partial,
            sources=ids,
        )
    return None


def benchmark(evidence, funded, out):
    req = evidence["request"]
    q = req["question"]
    dids = re.findall(r"\bdelivery_\d+\b", q)
    is_benchmark = any(w in q.lower() for w in ("benchmark", "reference extract", "engagement target"))
    if not is_benchmark:
        return
    maps = {}
    for table, key in (("deliveries", "delivery_id"), ("ads", "ad_id"), ("scopes", "scope_id")):
        maps[table] = {r[key]: r for r in evidence[table] + evidence.get("peer_" + table, [])}
    reports = defaultdict(list)
    for r in evidence["outcome_reports"] + evidence.get("peer_outcome_reports", []):
        if r["reported_on"] <= req["as_of"]:
            reports[r["delivery_id"]].append(r)
    if not dids:
        # Unnamed peer slides can refer to several historical flights; select the closest
        # observed flight of a peer brand explicitly mentioned in the question.
        candidates = [
            d
            for d in evidence.get("peer_deliveries", [])
            if maps["ads"][d["ad_id"]]["brand"].casefold() in q.casefold()
        ]
        if candidates:
            dids = [max(candidates, key=lambda d: d["delivery_date"])["delivery_id"]]
    for did in dict.fromkeys(dids):
        ref = maps["deliveries"].get(did)
        if not ref:
            out.add(
                "benchmark", f"The requested reference {did} was unavailable at the cutoff.", [req["case_id"]]
            )
            continue
        rs = maps["scopes"][ref["scope_id"]]
        ra = maps["ads"][ref["ad_id"]]
        dims = ["country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band"]
        options = [
            d
            for d in evidence["deliveries"]
            if d["delivery_id"] != did
            and maps["scopes"][d["scope_id"]]["eligible"]
            and maps["ads"][d["ad_id"]]["ad_source"] == "campaign"
        ]
        if not options:
            continue

        def similarity(d):
            s = maps["scopes"][d["scope_id"]]
            return (
                sum(s[k] == rs[k] for k in dims),
                d["ad_id"] == ref["ad_id"],
                (d["scope_id"], d["ad_id"]) in funded,
            )

        current = max(options, key=similarity)
        curr_id = current["delivery_id"]
        cs = maps["scopes"][current["scope_id"]]
        diffs = [k for k in dims if cs[k] != rs[k]]
        ref_read = engagement_readout(ref, reports[did])
        cur_read = engagement_readout(current, reports[curr_id])
        ids = [did, curr_id, ref["scope_id"], current["scope_id"], ref["ad_id"]]
        named = re.search(r"can we use (.+?) to set an engagement target", q, re.I)
        if named and named[1].strip().casefold() != ra["brand"].casefold():
            out.add(
                "reference_identity",
                f"The request names {named[1]}, but {did} belongs to {ra['brand']}; "
                "the cited extract cannot establish that named brand's performance.",
                [did, ra["ad_id"], req["case_id"]],
            )
        if not ref_read or not cur_read:
            peer_outcomes = [r for r in reports[did] if r["stage"] == "outcome"]
            ids += [r["report_id"] for r in peer_outcomes]
            detail = f" The reference records {_label(peer_outcomes[0]['event'])}." if peer_outcomes else ""
            out.add(
                "benchmark",
                f"{ra['brand']} {did} ran on {ref['delivery_date']}, versus {curr_id} "
                f"on {current['delivery_date']}.{detail} Matching numerator, denominator and reporting "
                "window for an engagement target are unverified; use client outcomes to allocate.",
                ids,
            )
            continue
        ids += ref_read["sources"] + cur_read["sources"]

        def ratio(r):
            return (
                f"{r['numerator']}/{r['denominator']} = {r['rate']:.2f}% "
                f"({_label(r['event'])} per {_label(r['denominator_event'])}, {r['window']})"
            )

        mismatch = []
        if (ref_read["event"], ref_read["denominator_event"]) != (
            cur_read["event"],
            cur_read["denominator_event"],
        ):
            mismatch.append("different event or denominator definitions")
        if diffs:
            mismatch.append("different " + ", ".join(diffs))
        if ref_read["partial"] or cur_read["partial"]:
            mismatch.append("incomplete reporting")
        if not ref_read["days"] or ref_read["days"] != cur_read["days"]:
            mismatch.append("unmatched window lengths")
        if mismatch:
            conclusion = "A direct engagement benchmark is unsupported because of " + ", ".join(mismatch) + "."
        else:
            conclusion = (
                "The scope, event basis and window lengths match, so this gives a descriptive engagement "
                "benchmark. The historical rate is not a forecast of qualifying outcomes."
            )
        out.add(
            "benchmark",
            f"{ra['brand']} {did} recorded {ratio(ref_read)}; {curr_id} recorded "
            f"{ratio(cur_read)}. {conclusion}",
            ids,
        )
        measured = [r for r in reports[did] if r["stage"] == "outcome"]
        if measured:
            row = latest(measured, lambda r: r["event"])[0]
            if row["event"] != req["success_event"]:
                out.add(
                    "benchmark_outcome",
                    f"The reference event is {_label(row['event'])}; the client "
                    f"requires {_label(req['success_event'])}. Their costs per outcome are not interchangeable.",
                    [row["report_id"], req["case_id"]],
                )


def request_insights(evidence, metrics, allocation):
    req = evidence["request"]
    q = req["question"].lower()
    out = Findings()
    scopes = {s["scope_id"]: s for s in evidence["scopes"]}
    all_reports = {r["report_id"]: r for r in evidence["outcome_reports"] + evidence["secondary_reports"]}
    funded = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in allocation["allocations"]
    }
    rows = []
    for m in metrics:
        did = m["delivery_id"]
        s = scopes[m["scope"]["scope_id"]]
        aid = m["ad_variant_id"]
        selected = [all_reports[i] for i in m.get("report_ids", []) if i in all_reports]
        g = next((r for r in selected if r.get("metric") == req["secondary_metric"]), {})
        num = m.get("secondary_numerator", g.get("numerator"))
        den = m.get("secondary_denominator", g.get("denominator"))
        count, spend = m["qualifying_outcomes"], m["spend_usd"]
        rows.append(
            dict(
                m=m,
                did=did,
                ad=aid,
                scope=s,
                tag=f"{aid} in {s['region'] or s['country']}",
                count=count,
                spend=spend,
                cpa=spend / count if count else None,
                funded=(s["scope_id"], aid) in funded,
                num=num,
                den=den,
                reviewed=g,
                ids=[did, s["scope_id"]] + m.get("report_ids", []),
            )
        )
    booked = [r for r in rows if r["funded"]]
    eligible = [r for r in rows if r["scope"]["eligible"]]
    limit = float(req["secondary_limit_pct"])
    op = req["secondary_operator"]

    def test(rate):
        return rate <= limit if op == "<=" else rate >= limit

    benchmark(evidence, funded, out)
    report_followups(evidence, rows, booked, out)
    allocation_followups(evidence, rows, booked, allocation, out)
    if "creative earns" in q or "final result disagree" in q:
        for chosen in booked:
            other = [
                r
                for r in rows
                if r["scope"]["scope_id"] == chosen["scope"]["scope_id"]
                and r["ad"] != chosen["ad"]
                and r["cpa"] is not None
            ]
            if other and chosen["cpa"] is not None:
                rival = min(other, key=lambda r: r["cpa"])
                check = rival["m"]["secondary"]
                state = (
                    "cleared the secondary limit"
                    if check["meets_limit"] is True
                    else "breached the secondary limit"
                    if check["meets_limit"] is False
                    else f"had a {check['status']} secondary review"
                )
                out.add(
                    "alternative_cost",
                    f"In {chosen['scope']['region']}, the booking's "
                    f"{chosen['count']} qualifying outcomes on ${chosen['spend']:g} cost "
                    f"${chosen['cpa']:.2f} each. {rival['ad']} cost ${rival['cpa']:.2f} and {state}.",
                    chosen["ids"] + rival["ids"],
                )
    if any(x in q for x in ("per $100", "per dollar of observed", "per dollar of spend")):
        for r in booked:
            if r["count"] is None or not r["spend"]:
                continue
            if req["objective"] == "net_value":
                net = r["m"]["primary"]["value"]
                if net is None:
                    continue
                value = net / r["spend"]
                text = f"${net:g} historical net contribution / ${r['spend']:g} spend = ${value:.2f} per dollar"
                field = "net_contribution_per_ad_dollar"
            else:
                value = 100 * r["count"] / r["spend"]
                text = f"{r['count']} qualifying outcomes / ${r['spend']:g} = {value:.2f} per $100"
                field = "qualifying_outcomes_per_100_usd"
            out.extras[r["did"]][field] = round(value, 4)
            out.add("historical_efficiency", f"{r['tag']}: {text}.", r["ids"])
    if "combined historical" in q or "one cost-per-" in q or "across their reviewed cohorts" in q:
        if (
            booked
            and all(r["count"] is not None for r in booked)
            and len({r["scope"]["scope_id"] for r in booked}) == len(booked)
        ):
            spend = sum(r["spend"] for r in booked)
            count = sum(r["count"] for r in booked)
            ids = [i for r in booked for i in r["ids"]]
            text = f"The booked scopes recorded {count} qualifying outcomes on ${spend:g} historical spend"
            if count:
                text += f", or ${spend / count:.2f} per outcome"
            if all(r["den"] and r["num"] is not None for r in booked):
                n, d = sum(r["num"] for r in booked), sum(r["den"] for r in booked)
                text += (
                    f". Across those reviews {_label(req['secondary_metric'])} was {n}/{d} ({100 * n / d:.2f}%)"
                )
            out.add("pooled_funded_scopes", text + ".", ids)
    if "one credited order were reversed" in q:
        for r in booked:
            unit = r["m"].get("unit_contribution_usd")
            net = r["m"]["primary"].get("value")
            if unit is not None and net is not None:
                out.add(
                    "retained_value_sensitivity",
                    f"{r['tag']} had ${net:g} observed net. One reversal at "
                    f"${unit:g} per retained order reduces it to ${net - unit:g}.",
                    r["ids"] + [req["case_id"]],
                )
    if any(x in q for x in ("one additional", "a second substitution", "currently verified projects failed")):
        for r in booked:
            if r["num"] is None or not r["den"]:
                continue
            new = r["num"] + (1 if op == "<=" else -1)
            if not 0 <= new <= r["den"]:
                continue
            rate = 100 * new / r["den"]
            out.add(
                "fixed_cohort_stress",
                f"For {r['tag']}, changing one review gives {new}/{r['den']} "
                f"= {rate:.2f}%, which {'passes' if test(rate) else 'fails'} {op} {limit:g}%.",
                r["ids"],
            )
    if "largest number" in q and "tolerate" in q:
        for sid in sorted({r["scope"]["scope_id"] for r in eligible if r["scope"]["max_spend_usd"] != 0}):
            cohort = [
                r for r in eligible if r["scope"]["scope_id"] == sid and r["count"] is not None and r["den"]
            ]
            if not cohort:
                continue
            r = max(cohort, key=lambda row: row["count"])
            max_bad = floor(Decimal(str(limit)) * r["den"] / 100)
            out.add(
                "permitted_count",
                f"{r['tag']} has {r['count']} qualifying outcomes. At most "
                f"{max_bad} adverse event(s) among {r['den']} reviews would meet the {limit:g}% cap; "
                f"{r['num']} were observed.",
                r["ids"],
            )
    if "attendance rates" in q:
        for r in booked:
            if r["num"] is not None and r["den"]:
                n, d = r["den"] - r["num"], r["den"]
                out.add(
                    "reviewed_attendance",
                    f"{r['tag']}: {n}/{d} reviewed bookings attended ({100 * n / d:.2f}%).",
                    r["ids"],
                )
    if "percentage-point cushion" in q or "how close" in q:
        for r in booked:
            if r["num"] is not None and r["den"]:
                rate = 100 * r["num"] / r["den"]
                margin = limit - rate if op == "<=" else rate - limit
                out.add(
                    "guardrail_margin",
                    f"{r['tag']} is {margin:.2f} percentage points inside the {limit:g}% limit at {rate:.2f}%.",
                    r["ids"],
                )
    if "breakdown" in q:
        targets = booked or [r for r in eligible if r["count"] is not None]
        for r in targets:
            others = [s for s in scopes.values() if not s["eligible"] and s["region"] == r["scope"]["region"]]
            if not others:
                others = [s for s in scopes.values() if not s["eligible"]]
            if not others:
                continue
            s = min(others, key=lambda s: sum(s[k] != r["scope"][k] for k in _DIMENSIONS))
            differences = [
                f"{k}: {r['scope'][k]} (eligible) versus {s[k]} (ineligible)"
                for k in _DIMENSIONS
                if r["scope"][k] != s[k]
            ]
            context = ", ".join(differences) or "eligibility differs despite common delivery attributes"
            efficiency = (
                f" {r['count']} qualifying outcomes on ${r['spend']:g} cost ${r['cpa']:.2f} each."
                if r["cpa"] is not None
                else ""
            )
            alternatives = [
                x
                for x in eligible
                if x["did"] != r["did"]
                and x["cpa"] is not None
                and x["scope"]["scope_id"] == r["scope"]["scope_id"]
            ]
            rival = min(alternatives, key=lambda x: x["cpa"], default=None)
            sources = r["ids"] + [s["scope_id"]]
            if rival:
                efficiency += f" {rival['ad']} in that scope cost ${rival['cpa']:.2f} per qualifying outcome."
                sources += rival["ids"]
            out.add(
                "scope_breakdown",
                f"{r['tag']} was served in {r['scope']['scope_id']}; "
                f"the split against {s['scope_id']} is {context}.{efficiency}",
                sources,
            )
    for r in eligible:
        sec = r["m"]["secondary"]
        if sec.get("worst_case_pct") is not None:
            out.add(
                "unresolved_range",
                f"{r['tag']} spans {sec['best_case_pct']:g}% to {sec['worst_case_pct']:g}% "
                f"at the fixed denominator. At most {sec['max_additional_events']} additional adverse events "
                f"can be tolerated. The worst case {'passes' if sec['meets_limit'] else 'fails'} the {limit:g}% ceiling; "
                "final adjudication or a revised audit can change this authorization.",
                r["ids"] + [req["case_id"]],
            )
    return out.result()


_DIMENSIONS = ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band")


def report_followups(evidence, rows, booked, out):
    req = evidence["request"]
    q = req["question"].lower()
    source_by_id = {r["report_id"]: r for r in evidence["outcome_reports"]}
    lookup = {r["did"]: r for r in rows}
    by_scope = defaultdict(list)
    for r in rows:
        by_scope[r["scope"]["scope_id"]].append(r)
    funnels = defaultdict(list)
    current = latest(
        (r for r in evidence["outcome_reports"] if r["stage"] == "funnel" and r["reported_on"] <= req["as_of"]),
        lambda r: (r["delivery_id"], r["event"]),
    )
    for f in current:
        if f["event"] == "planning_deck_credited_outcomes":
            r = lookup.get(f["delivery_id"])
            if r:
                names = re.findall(r"\bad_\d+\b", f.get("measurement_definition") or "")
                credited = " and ".join(dict.fromkeys(names)) or "the planned variant"
                out.add(
                    "served_creative",
                    f"The planning deck credits {credited} on {r['did']}; the delivery "
                    f"record identifies {r['ad']} and the qualifying report gives {r['count']} outcomes. "
                    "Use the served ad when assigning the results.",
                    r["ids"] + [f["report_id"]],
                )
            continue
        if (
            f["event"]
            not in (
                "outbound_click",
                "engagement_interaction",
                "landing_page_session",
                "landing_engaged_session",
            )
            and f["count"] is not None
        ):
            funnels[f["delivery_id"]].append(f)
    want_funnel = any(
        x in q
        for x in (
            "final result disagree",
            "form-submission",
            "form submission",
            "most installs",
            "share of that ad's observed order starts",
            "install chart",
            "gross orders",
            "order starts that reached",
        )
    )
    if want_funnel:
        for sid, group in by_scope.items():
            if not group[0]["scope"]["eligible"]:
                continue
            candidates = []
            for r in group:
                for f in funnels[r["did"]]:
                    if "installs" in q and "install" not in f["event"]:
                        continue
                    candidates.append((r, f))
            if not candidates:
                continue
            r, f = max(candidates, key=lambda pair: pair[1]["count"])
            if "order starts" in q or "form-submission" in q or "install chart" in q:
                choices = [(a, b) for a, b in candidates if a["funded"]]
            else:
                choices = [(r, f)]
            for row, stage in choices:
                val = row["count"]
                rate = _pct(val, stage["count"])
                stage_name = _label(stage["event"])
                state = "unconfirmed" if val is None else str(val)
                sentence = (
                    f"{row['tag']} had {stage['count']} {stage_name} events and {state} qualifying outcomes"
                )
                if rate is not None:
                    sentence += f" ({rate:.2f}% of the earlier count)"
                if row["cpa"] is not None:
                    sentence += f", at ${row['cpa']:.2f} per qualifying outcome"
                out.add("funnel", sentence + ".", row["ids"] + [stage["report_id"]])
    if any(
        t in q
        for t in (
            "volume leader",
            "most confirmed",
            "apparent winner on fulfilled volume",
            "most eligible fulfilled units",
            "highest verified-publish",
            "historic area",
            "city name alone",
            "historical household",
            "archive and",
        )
    ):
        # Report a volume leader including non-bookable records when the question is about an archive.
        historical = any(
            t in q for t in ("archive", "historic area", "city name alone", "highest verified-publish")
        )
        candidates = [r for r in rows if r["count"] is not None and (historical or r["scope"]["eligible"])]
        if historical and "highest" not in q:
            active_markets = {
                r["scope"]["region"]
                for r in rows
                if r["scope"]["eligible"] and r["scope"]["max_spend_usd"] != 0
            }
            archived = [
                r for r in candidates if not r["scope"]["eligible"] and r["scope"]["region"] in active_markets
            ]
            if archived:
                candidates = archived
        if not historical:
            named = [r for r in candidates if (r["scope"].get("region") or "--").lower() in q]
            if named:
                candidates = named
        if candidates:
            r = max(candidates, key=lambda x: x["count"])
            msg = f"{r['did']} ({r['tag']}) produced {r['count']} qualifying outcomes"
            if not r["scope"]["eligible"]:
                msg += f" in the ineligible audience “{r['scope']['audience']}”"
            if r["num"] is not None and r["den"]:
                rate = 100 * r["num"] / r["den"]
                margin = rate - float(req["secondary_limit_pct"])
                msg += f", with {r['num']}/{r['den']} ({rate:.2f}%) reviewed"
                if "gap" in q:
                    msg += (
                        f", {abs(margin):.2f} percentage points {'above' if margin >= 0 else 'below'} the limit"
                    )
            out.add("volume_leader", msg + ".", r["ids"])
    if "zero misroutes" in q or "example of each reporting state" in q:
        for state, row in (
            ("measured zero", next((r for r in rows if r["num"] == 0 and r["den"]), None)),
            ("unknown", next((r for r in rows if r["num"] is None), None)),
        ):
            if row:
                out.add(
                    "observed_vs_missing",
                    f"{row['tag']} records {state} in {row['did']}: "
                    + (
                        f"0/{row['den']} measured."
                        if state == "measured zero"
                        else f"the latest guardrail is {row['m']['secondary']['status']}."
                    ),
                    row["ids"],
                )
    if "signed" in q and ("reconciliation" in q or "reconcile the finalized" in q):
        for r in [x for x in rows if x["scope"]["eligible"]]:
            selected = [source_by_id[i] for i in r["ids"] if i in source_by_id]
            primary = next((o for o in selected if o["stage"] == "outcome"), None)
            if not primary:
                continue
            others = [
                o
                for o in evidence["outcome_reports"]
                if o["delivery_id"] == r["did"]
                and o["stage"] == "outcome"
                and o["event"] == primary["event"]
                and o["report_id"] != primary["report_id"]
                and o["reported_on"] <= req["as_of"]
            ]
            descriptions = []
            ids = [r["did"], primary["report_id"]]
            for other in sorted(others, key=lambda item: item["reported_on"]):
                definition = (other["measurement_definition"] or "").casefold()
                status = (
                    "superseded signed count"
                    if "signed" in definition
                    else ("operational count" if "operational" in definition else "alternative report")
                )
                descriptions.append(f"{status} {other['count']} ({other['report_id']}, {other['reported_on']})")
                ids.append(other["report_id"])
            detail = f"{r['tag']} uses {primary['count']} qualifying outcomes from {primary['report_id']} on {primary['reported_on']}"
            if r["cpa"] is not None:
                detail += f", at ${r['cpa']:.2f} per outcome"
            if descriptions:
                detail += ". Excluded from this count: " + "; ".join(descriptions)
            out.add("snapshot_reconciliation", detail + ".", ids)
    if "settled count of zero" in q:
        named = set(re.findall(r"\bad_\d+\b", q))
        for r in rows:
            if r["ad"] not in named or not r["scope"]["eligible"]:
                continue
            state = r["count"]
            if state is None:
                msg = "The qualifying count is unresolved; the settled-zero condition for a test is unproven."
            elif state == 0:
                msg = "The qualifying report confirms zero; the client's condition for a follow-up test holds."
            else:
                msg = (
                    f"The qualifying count is {state}; the client's zero-outcome condition for a test is unmet."
                )
            out.add("conditional_test", f"{r['tag']}: {msg}", r["ids"] + [req["case_id"]])
    if any(
        w in q
        for w in (
            "if that variant",
            "could revisit",
            "worth revisiting",
            "pending candidate",
            "pending variant",
            "what blocks",
            "before the booking deadline",
        )
    ):
        eligible = [r for r in rows if r["scope"]["eligible"]]
        for r in eligible:
            sec = r["m"]["secondary"]
            if sec["status"] not in ("pending", "unavailable", "partial_window") and r["count"] is not None:
                continue
            due = r["reviewed"].get("settles_on")
            if not due:
                due = next(
                    (
                        source_by_id[i]["settles_on"]
                        for i in r["ids"]
                        if i in source_by_id and source_by_id[i].get("settles_on")
                    ),
                    None,
                )
            competitor = next(
                (
                    b
                    for b in booked
                    if b["scope"]["scope_id"] == r["scope"]["scope_id"]
                    and b["ad"] != r["ad"]
                    and b["cpa"] is not None
                ),
                None,
            )
            msg = f"{r['tag']} requires settled results clearing {req['secondary_operator']} {float(req['secondary_limit_pct']):g}%"
            if due:
                msg += f". The scheduled release {due} is {'after' if due > req['decision_deadline'] else 'by'} the {req['decision_deadline']} deadline"
            if competitor and r["cpa"] is not None:
                relation = (
                    "cheaper than"
                    if r["cpa"] < competitor["cpa"]
                    else "equal to"
                    if r["cpa"] == competitor["cpa"]
                    else "more expensive than"
                )
                msg += f". If cleared, its ${r['cpa']:.2f} per outcome is {relation} {competitor['ad']} at ${competitor['cpa']:.2f}"
            out.add("pending_counterfactual", msg + ".", r["ids"] + (competitor["ids"] if competitor else []))
    if "threshold" in q or "at least" in q:
        minimum = re.search(r"at least (\d+) confirmed outcomes", q)
        if minimum:
            threshold = int(minimum[1])
            for r in rows:
                if r["scope"]["eligible"]:
                    count = r["count"]
                    condition = (
                        "has not settled"
                        if count is None
                        else f"{count} {'reaches' if count >= threshold else 'is below'} the {threshold}-outcome threshold"
                    )
                    out.add(
                        "minimum_count",
                        f"For {r['tag']}, the qualifying count {condition}.",
                        r["ids"] + [req["case_id"]],
                    )


def allocation_followups(evidence, rows, booked, allocation, out):
    req = evidence["request"]
    q = req["question"].lower()
    scopes = {s["scope_id"]: s for s in evidence["scopes"]}
    for d in allocation["decisions"]:
        if scopes[d["scope_id"]]["eligible"]:
            for separate in d.get("additional_checks", []):
                m = next((r for r in rows if r["did"] == separate["delivery_id"]), None)
                if m is None:
                    continue
                num, den = separate["numerator"], separate["denominator"]
                observed = f"{num}/{den}" if num is not None and den else "unconfirmed"
                review = m["m"]["secondary"]
                rates = f"{review['value']:g}%" if review["value"] is not None else review["status"]
                out.add(
                    "separate_guardrail",
                    f"{m['tag']}: the first-attempt review is {rates} "
                    f"against {review['operator']} {review['limit']:g}%; the distinct live-mode audit "
                    f"records {observed} misroutes and {'clears' if separate['meets_limit'] else 'does not clear'} "
                    "the zero-misroute requirement.",
                    m["ids"] + [separate["report_id"]],
                )
                out.extras[m["did"]]["additional_guardrails"] = [separate]
        if "projected_qualifying_outcomes" not in d:
            continue
        nm = next((m for m in rows if m["did"] in d["delivery_ids"]), None)
        if nm is None:
            continue
        count = d["projected_qualifying_outcomes"]
        price = d["booking_price_usd"]
        msg = f"The complete ${price:g} reservation for {nm['tag']} projects {count} whole qualifying outcomes"
        if len(d["delivery_ids"]) == 1 and nm["count"] is not None and nm["spend"]:
            msg += f" (floor of ${price:g} × {nm['count']} / ${nm['spend']:g})"
            out.extras[nm["did"]]["forecast"] = {
                "status": "projected",
                "booking_price_usd": price,
                "qualifying_outcomes": count,
            }
        if d.get("projected_net_value_usd") is not None:
            net = d["projected_net_value_usd"]
            msg += f" and ${net:g} net after unit incentives and media"
            if nm["did"] in out.extras:
                out.extras[nm["did"]]["forecast"]["net_value_usd"] = net
        out.add("whole_booking_projection", msg + ".", d["source_ids"] + [req["case_id"]])
    if not any(
        x in q
        for x in (
            "could still expand",
            "another dollar",
            "reopen",
            "additional spend",
            "hard stop",
            "run out",
            "zero spend",
            "has stopped",
            "out of chicago",
            "historic area",
            "area a inventory",
            "out of los angeles",
            "balance",
            "separate exclusion",
        )
    ):
        return
    byscope = defaultdict(float)
    for a in allocation["allocations"]:
        byscope[a["scope"]["scope_id"]] += a["allocation_usd"]
    limits = {}
    versions = defaultdict(list)
    for limit_row in evidence["ad_limits"]:
        key = (limit_row["scope_id"], limit_row["ad_id"])
        date_key = (limit_row["effective_on"], limit_row["reported_on"])
        if max(date_key) <= req["as_of"]:
            versions[key].append(limit_row)
        if max(date_key) <= req["as_of"] and (key not in limits or date_key > limits[key][0]):
            limits[key] = (date_key, limit_row)
    for s in scopes.values():
        if s["eligible"] and s["max_spend_usd"] == 0:
            out.add(
                "zero_scope_cap", f"{s['region']} {s['scope_id']} has a zero spending cap.", [s["scope_id"]]
            )
    for r in rows:
        sid = r["scope"]["scope_id"]
        key = (sid, r["ad"])
        pair = limits.get(key)
        limit_row = pair[1] if pair else None
        if not r["scope"]["eligible"]:
            continue
        if limit_row and "additional spend" in q and len(versions[key]) > 1:
            old = sorted(versions[key], key=lambda item: (item["effective_on"], item["reported_on"]))[-2]

            def space(item):
                clauses = []
                if item["max_spend_usd"] is not None:
                    clauses.append(f"${item['max_spend_usd']:g} clearance")
                if item["remaining_capacity"] is not None:
                    clauses.append(f"{item['remaining_capacity']} units of capacity")
                return " and ".join(clauses)

            out.add(
                "cap_revision",
                f"For {r['tag']}, the {limit_row['effective_on']} approval sets {space(limit_row)}, "
                f"superseding {space(old)} effective {old['effective_on']}.",
                [old["limit_id"], limit_row["limit_id"], sid],
            )
        if limit_row and (limit_row["max_spend_usd"] == 0 or limit_row["remaining_capacity"] == 0):
            cp = f" Historical cost was ${r['cpa']:.2f} per qualifying outcome." if r["cpa"] is not None else ""
            note = f"{r['tag']} has no current booking room under {limit_row['limit_id']}."
            if "reopen" in q and r["m"]["secondary"]["meets_limit"] is True:
                note += f" Reopening that placement could absorb up to the ${allocation['unallocated_budget_usd']:g} residual, subject to the new cap."
            out.add("operational_cap", note + cp, r["ids"] + [limit_row["limit_id"]])
        if r["funded"] and ("another dollar" in q or "could still expand" in q):
            booked_amount = next(
                a["allocation_usd"]
                for a in allocation["allocations"]
                if (a["scope"]["scope_id"], a["ad_variant_id"]) == key
            )
            room = []
            if r["scope"]["max_spend_usd"] is not None:
                room.append(r["scope"]["max_spend_usd"] - byscope[sid])
            if limit_row and limit_row["max_spend_usd"] is not None:
                room.append(limit_row["max_spend_usd"] - booked_amount)
            if limit_row and limit_row["remaining_capacity"] is not None and r["cpa"] is not None:
                room.append(limit_row["remaining_capacity"] * r["cpa"] - booked_amount)
            if room:
                out.add(
                    "marginal_room",
                    f"With extra budget, {r['tag']} has ${max(0, min(room)):.2f} of "
                    "remaining scope/ad capacity at historical efficiency.",
                    r["ids"] + ([limit_row["limit_id"]] if limit_row else []),
                )
