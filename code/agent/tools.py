"""Tools the model can call. Each tool is scoped to one case and hides records after as_of."""
from __future__ import annotations

import json
import re

from . import data, media, rules

ID_RE = re.compile(r"\b(?:delivery|ad|scope|ab-test|ad-limit|outcome-report|secondary-report|video-segment)_\d+\b")


class CaseTools:
    def __init__(self, case_id: str):
        self.case_id = case_id
        self.req = data.get_request(case_id)
        self.as_of = self.req["as_of"]
        self.scopes = data.case_scopes(case_id)
        self.scope_ids = [s["scope_id"] for s in self.scopes]

    # ------------------------------------------------------------------ helpers
    def _visible(self, row: dict) -> bool:
        return row.get("reported_on") is None or row["reported_on"] <= self.as_of

    def _delivery_view(self, d: dict) -> dict:
        sc = data.scope(d["scope_id"]) or {}
        a = data.ad(d["ad_id"]) or {}
        orep = data.outcome_reports(d["delivery_id"], self.as_of)
        srep = data.secondary_reports(d["delivery_id"], self.as_of)
        ab = data.ab_rows_for_deliveries([d["delivery_id"]], self.as_of)
        segs = data.video_segments(d["delivery_id"], self.as_of)
        out = {k: d[k] for k in ("delivery_id", "scope_id", "ad_id", "delivery_date", "impressions", "clicks",
                                 "interactions", "video_starts", "spend_usd")}
        out.update(ad_source=a.get("ad_source"), brand=a.get("brand"),
                   scope_in_case=d["scope_id"] in self.scope_ids, scope_eligible=sc.get("eligible"),
                   scope_region=sc.get("region"), scope_case_id=sc.get("case_id"),
                   outcome_reports=[{k: r[k] for k in ("report_id", "stage", "event", "count", "reported_on",
                                                       "settles_on", "measurement_definition")} for r in orep],
                   secondary_reports=[{k: r[k] for k in ("report_id", "metric", "numerator", "denominator",
                                                         "window_days", "reported_on", "settles_on")} for r in srep])
        if ab:
            out["ab_tests"] = sorted({(r["comparison_id"], r["arm_id"]) for r in ab if r["delivery_id"] == d["delivery_id"]})
        if segs:
            out["video_segment_count"] = len(segs)
        return out

    # ------------------------------------------------------------------ tools
    def get_case_evidence(self) -> dict:
        req = dict(self.req)
        dels = data.deliveries_for_scopes(self.scope_ids)
        referenced = []
        for rid in sorted(set(ID_RE.findall(req["question"]))):
            if rid.startswith("delivery_") and rid not in {d["delivery_id"] for d in dels}:
                d = data.delivery(rid)
                if d:
                    referenced.append(self._delivery_view(d))
        limits = data.ad_limits_for_scopes(self.scope_ids, self.as_of)
        ads = data.ads_for_campaign(req["campaign_id"])
        used_ads = {d["ad_id"] for d in dels} | {d["ad_id"] for d in referenced}
        return {
            "request": req,
            "rules": ("Only records with reported_on <= as_of are shown. A report with a null count or numerator "
                      "and a settles_on date is pending. Limits with effective_on > as_of are published but not in "
                      "force yet."),
            "campaign_brief": data.get_brief(req["campaign_id"]),
            "scopes": self.scopes,
            "deliveries": [self._delivery_view(d) for d in dels],
            "referenced_deliveries_outside_case_scopes": referenced,
            "ad_limits": [dict(l, in_effect=l["effective_on"] <= self.as_of) for l in limits],
            "ads": [{"ad_id": a["ad_id"], "ad_source": a["ad_source"], "brand": a["brand"], "cta": a["cta"],
                     "ad_copy": a["ad_copy"], "media_paths": data.media_paths(a),
                     "delivered_in_this_case": a["ad_id"] in used_ads} for a in ads],
        }

    def get_record(self, source_id: str) -> dict:
        hit = data.record_lookup(source_id)
        if not hit:
            return {"error": f"no record {source_id}"}
        kind, row = hit
        if not self._visible(row):
            return {"error": f"{source_id} is not published by as_of {self.as_of}"}
        if kind == "ab_test":
            return self.get_ab_test(source_id)
        if kind == "delivery":
            return self._delivery_view(row)
        if kind == "case" and source_id != self.case_id:
            return {"error": "other cases are out of scope"}
        return {"kind": kind, "record": row}

    def get_ab_test(self, comparison_id: str) -> dict:
        arms_rows = data.ab_test(comparison_id, self.as_of)
        if not arms_rows:
            return {"error": f"{comparison_id} not found or not published by as_of"}
        arms = {}
        for r in arms_rows:
            arms.setdefault(r["arm_id"], []).append(r)
        out = {"comparison_id": comparison_id, "reported_on": arms_rows[0]["reported_on"], "arms": []}
        for arm_id, rs in sorted(arms.items()):
            dels = [data.delivery(r["delivery_id"]) for r in rs]
            arm = {"arm_id": arm_id, "delivery_ids": [r["delivery_id"] for r in rs],
                   "ad_ids": sorted({d["ad_id"] for d in dels}), "scope_ids": sorted({d["scope_id"] for d in dels}),
                   "assignment_method": [r["assignment_method"] for r in rs],
                   "changed_element": rs[0]["changed_element"], "held_fixed": rs[0]["held_fixed"]}
            per = []
            for d in dels:
                m = rules.metric_row(self.req, {}, [d])
                per.append(_metric_view(m))
            arm["per_delivery"] = per
            if len(dels) > 1:
                arm["pooled_all_deliveries"] = _metric_view(rules.metric_row(self.req, {}, dels))
            out["arms"].append(arm)
        return out

    def get_video_segments(self, delivery_id: str) -> dict:
        d = data.delivery(delivery_id)
        if not d:
            return {"error": f"no delivery {delivery_id}"}
        a = data.ad(d["ad_id"]) or {}
        segs = data.video_segments(delivery_id, self.as_of)
        out = []
        for s in segs:
            n0, n1, c = s["playbacks_at_start"], s["playbacks_at_end"], s["cta_clicks"]
            out.append({**s, "window": f"{media.fmt_ts(s['segment_start_ms'])}–{media.fmt_ts(s['segment_end_ms'])}",
                        "retention_pct": round(n1 / n0 * 100, 2) if n0 else None,
                        "cta_clicks_per_100_playbacks_at_start": round(c / n0 * 100, 2) if (n0 and c is not None) else None,
                        "cta_clicks_per_100_playbacks_at_end": round(c / n1 * 100, 2) if (n1 and c is not None) else None})
        return {"delivery_id": delivery_id, "ad_id": d["ad_id"], "media_paths": data.media_paths(a),
                "note": "Timestamps are measured from the start of the linked original video. If the first segment "
                        "does not start at 0, the delivery played only that window of the video.",
                "segments": out}

    def view_media(self, path: str, times_ms: list[int] | None = None):
        """Returns (info, [(label, b64jpeg)])."""
        p = path.strip()
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            info, b64 = media.image_b64(p)
            return info, [(p, b64)]
        info = media.video_info(p)
        times = [int(t) for t in (times_ms or media.default_times(info["duration_ms"]))][:8]
        times = [min(max(t, 0), max(info["duration_ms"] - 50, 0)) for t in times]
        frames = [(f"{p} @ {media.fmt_ts(t)} ({t} ms)", media.video_frame_b64(p, t)) for t in times]
        info["frames_ms"] = times
        return info, frames

    def compute_plan(self, params: dict | None = None) -> dict:
        plan = rules.compute_plan(self.case_id, params or {})
        return compact_plan(plan)


def _metric_view(m: dict) -> dict:
    return {"ad_id": m["ad_id"], "scope_id": m["scope_id"], "delivery_ids": m["delivery_ids"],
            "spend_usd": m["spend"], "qualifying_outcomes": m["count"], "primary_value": m["pval"],
            "primary_status": m["pstatus"], "secondary_value_pct": m["sval"], "secondary_numerator": m["snum"],
            "secondary_denominator": m["sden"], "secondary_status": m["sstatus"], "meets_limit": m["meets"],
            "outcome_report_ids": m["outcome_report_ids"], "secondary_report_ids": m["secondary_report_ids"],
            "pending_until": m["pending_until"]}


def compact_plan(plan: dict) -> dict:
    return {k: plan[k] for k in ("allocations", "unallocated_budget_usd", "ranking", "projections",
                                 "test_assessment", "scope_caps", "warnings", "params")} | {
        "decision_metrics": plan["decision_metrics"]}


TOOL_SPECS = [
    {"name": "get_case_evidence",
     "description": "Everything visible for this case at its as_of cutoff: the request and question, the campaign "
                    "brief, all case scopes (eligible and not), every delivery in those scopes with its visible "
                    "outcome and secondary reports, published ad limits, the campaign and peer ad catalog, and any "
                    "delivery the question names. Call this first.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "get_ab_test",
     "description": "A completed A/B comparison: arms, deliveries, assignment notes, what changed, what was held "
                    "fixed, and per-arm metrics computed for this request's success event and secondary metric "
                    "(also pooled when an arm spans several deliveries).",
     "inputSchema": {"type": "object", "properties": {"comparison_id": {"type": "string"}},
                     "required": ["comparison_id"], "additionalProperties": False}},
    {"name": "get_video_segments",
     "description": "Playback and CTA engagement by timestamp window for one delivery's video.",
     "inputSchema": {"type": "object", "properties": {"delivery_id": {"type": "string"}},
                     "required": ["delivery_id"], "additionalProperties": False}},
    {"name": "view_media",
     "description": "Look at a creative from the ad catalog (media path such as media/brand/file.jpg). Images are "
                    "returned as-is. Videos return duration, audio loudness (audibly_silent) and frames at the "
                    "given millisecond timestamps (default: 6 evenly spaced frames; at most 8).",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string"},
         "times_ms": {"type": "array", "items": {"type": "integer"}, "maxItems": 8}},
         "required": ["path"], "additionalProperties": False}},
    {"name": "get_record",
     "description": "Look up any record by ID (scope_, delivery_, ad_, ad-limit_, outcome-report_, "
                    "secondary-report_, ab-test_, video-segment_). Hidden if published after as_of.",
     "inputSchema": {"type": "object", "properties": {"source_id": {"type": "string"}},
                     "required": ["source_id"], "additionalProperties": False}},
    {"name": "compute_plan",
     "description": "Deterministic allocation engine. Computes per-delivery metrics, eligibility, ranking, the "
                    "greedy allocation under scope caps, ad limits and budget, unallocated budget, block or "
                    "reservation projections, and proposed-test cost/fit/deadline. Pass only the parameters the "
                    "question or records require; {} gives the default plan.",
     "inputSchema": {"type": "object", "properties": {"params": {"$ref": "#/$defs/params"}},
                     "additionalProperties": False, "$defs": {}}},
]


def plan_params_schema() -> dict:
    lim = {"type": "object", "properties": {
        "metric": {"type": "string"}, "operator": {"type": "string", "enum": ["<=", ">=", "<", ">", "=="]},
        "limit": {"type": "number"}}, "required": ["metric", "operator", "limit"]}
    return {
        "type": "object",
        "description": "Case-specific inputs for the plan engine. Omit anything the request does not require.",
        "properties": {
            "scope_ids": {"type": "array", "items": {"type": "string"},
                          "description": "Restrict funding to these eligible scopes (default: all eligible)."},
            "exclude_ads": {"type": "array", "items": {"type": "object", "properties": {
                "ad_id": {"type": "string"}, "scope_id": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["ad_id", "reason"]},
                "description": "Ads that must not be funded (e.g. creative fails a signed placement requirement). "
                               "Omit scope_id to exclude the ad everywhere."},
            "exclude_report_ids": {"type": "array", "items": {"type": "string"},
                                   "description": "Outcome/secondary reports the request says not to use "
                                                  "(e.g. operational dashboard exports); the latest remaining "
                                                  "visible report is used instead."},
            "min_outcomes": {"type": "integer",
                             "description": "Minimum confirmed qualifying outcomes required before funding an option."},
            "value_per_outcome": {"type": "object", "additionalProperties": {"type": "number"},
                                  "description": "Contribution per qualifying outcome by ad_id for net_value, "
                                                 "when stated in the question or a signed record."},
            "incentive_per_outcome": {"type": "number"},
            "extra_constraints": {"type": "array", "items": lim,
                                  "description": "Other secondary metrics that must also pass (percent limits)."},
            "secondary_overrides": {"type": "array", "items": {"type": "object", "properties": {
                "ad_id": {"type": "string"}, "scope_id": {"type": "string"},
                "numerator": {"type": "integer"}, "denominator": {"type": "integer"},
                "basis": {"type": "string"}},
                "required": ["ad_id", "scope_id", "numerator", "denominator", "basis"]},
                "description": "Only when the request itself defines how to bound a pending secondary metric and "
                               "tells you to decide on that bound (e.g. worst case with unresolved items counted "
                               "as failures). Give the bounded numerator/denominator and the basis."},
            "shared_caps": {"type": "array", "items": {"type": "object", "properties": {
                "ad_ids": {"type": "array", "items": {"type": "string"}}, "cap_usd": {"type": "number"},
                "scope_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["ad_ids", "cap_usd"]}},
            "ad_cap_overrides": {"type": "array", "items": {"type": "object", "properties": {
                "ad_id": {"type": "string"}, "scope_id": {"type": "string"}, "cap_usd": {"type": "number"}},
                "required": ["ad_id", "scope_id", "cap_usd"]},
                "description": "Only for per-ad caps stated in the question text (published limits are applied automatically)."},
            "scope_cap_overrides": {"type": "array", "items": {"type": "object", "properties": {
                "scope_id": {"type": "string"}, "cap_usd": {"type": "number"}}, "required": ["scope_id", "cap_usd"]}},
            "pool": {"type": "array", "items": {"type": "object", "properties": {
                "delivery_ids": {"type": "array", "items": {"type": "string"}}, "label": {"type": "string"}},
                "required": ["delivery_ids"]},
                "description": "Pool several deliveries of one ad in one scope when the evidence supports it."},
            "mode": {"type": "string", "enum": ["greedy", "single_block", "reservation"],
                     "description": "greedy (default); single_block = book at most one indivisible block and "
                                    "project floor(price x outcomes / spend); reservation = full-budget alternatives "
                                    "judged on projected net value, booked only if positive."},
            "blocks": {"type": "array", "items": {"type": "object", "properties": {
                "ad_id": {"type": "string"}, "scope_id": {"type": "string"}, "price_usd": {"type": "number"},
                "value_per_outcome": {"type": "number"}, "source_id": {"type": "string"}},
                "required": ["ad_id", "scope_id", "price_usd"]}},
            "test": {"type": "object", "description": "Proposed A/B test pricing and timing when the request gives them.",
                     "properties": {
                         "arms": {"type": "integer"}, "per_arm_media_usd": {"type": "number"},
                         "one_time_fee_usd": {"type": "number"}, "required_per_arm": {"type": "integer"},
                         "available_per_arm": {"type": "integer"}, "assigned_per_arm_per_day": {"type": "number"},
                         "delivery_days": {"type": "integer"}, "review_days": {"type": "integer"},
                         "start_date": {"type": "string"}, "result_deadline": {"type": "string"}},
                     "required": ["per_arm_media_usd"]},
        },
    }


def tool_specs() -> list[dict]:
    specs = json.loads(json.dumps(TOOL_SPECS))
    for s in specs:
        if s["name"] == "compute_plan":
            s["inputSchema"] = {"type": "object", "properties": {"params": plan_params_schema()},
                                "additionalProperties": False}
    return specs
