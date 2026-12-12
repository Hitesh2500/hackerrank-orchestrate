"""Structured view of the extra rules carried by a request's ``question`` text.

Everything here is *derived from the question string only* (plus ``as_of`` to
resolve year-less dates).  A field is ``None`` / empty when the question does
not state it **or** when the extractor was not confident; fragments that look
like constraints but were not parsed are collected in ``unparsed``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class RequestConstraints:
    # ---- classification ------------------------------------------------
    archetypes: list[str] = field(default_factory=list)  # stable snake_case ids
    question_hash: str = ""  # sha1(question)[:16]; key for the LLM-fallback cache

    # ---- references named in the text -----------------------------------
    named_ads: list[str] = field(default_factory=list)  # "ad_46"
    named_deliveries: list[str] = field(default_factory=list)  # "delivery_1963"
    named_scopes: list[str] = field(default_factory=list)  # literal "scope_NN" ids
    named_markets: list[str] = field(default_factory=list)  # countries/regions/cities
    closed_markets: list[str] = field(default_factory=list)  # "Boston is closed", "out of Chicago slots"
    named_languages: list[str] = field(default_factory=list)  # English/Spanish/Telugu
    reference_delivery_id: str | None = None  # "Use delivery_N as the reference extract"
    peer_brand: str | None = None  # "Can we use <Brand> to set an engagement target"

    # ---- money stated in the question -----------------------------------
    stated_budget_usd: float | None = None  # "next $145", "last $160", "$120 left", "split $160"
    min_confirmed_outcomes: int | None = None  # "Require at least N confirmed outcomes"

    shared_cap_usd: float | None = None  # cap in force at as_of (latest effective <= as_of)
    shared_cap_ads: list[str] = field(default_factory=list)
    shared_cap_scope: str | None = None  # only when a scope_id is stated
    shared_cap_market: str | None = None  # only when a single market is stated in the cap sentence
    shared_cap_effective_on: str | None = None  # ISO date of the cap in force
    shared_cap_history: list[dict[str, Any]] = field(default_factory=list)  # [{effective_on, cap_usd, status}]

    block_options: list[dict[str, Any]] = field(default_factory=list)  # fixed options / blocks
    blocks_indivisible: bool = False  # "No partial blocks", "cannot be prorated", full-budget alternatives
    max_blocks: int | None = None  # "Book at most one complete block" -> 1
    projection_rule: str | None = None  # "floor(block_price / hist_spend * hist_outcomes)"
    reservations_full_budget: bool = False  # "The reservations are full-budget alternatives"
    leave_unallocated_if_nonpositive: bool = False  # "leave the budget unallocated if neither ... positive net value"
    net_value_rule: str | None = None  # contribution - incentive per outcome, minus reservation price
    eligibility_by_settled_secondary: bool = False  # "Use the settled historical secondary rate to check eligibility"
    fund_up_to_caps: bool = False  # "fund the rollout ... up to their applicable caps" (caps live in data)
    option_overlap: list[str] = field(default_factory=list)  # options that overlap others (bundle)
    rollout_secondary_limit_pct: float | None = None  # combined projected-rate limit on a plan
    per_market_secondary_cap_pct: float | None = None  # "There is also a 12% uninstall cap in every funded market"

    # ---- priced test ----------------------------------------------------
    per_arm_media_usd: float | None = None
    setup_fee_usd: float | None = None  # one-time fee(s)
    test_arms: int | None = None  # 2 when "per arm"/"two-arm" language is used
    recipients_per_arm: int | None = None  # not seen in current data
    daily_capacity: int | None = None  # not seen in current data
    review_days: int | None = None  # not seen in current data
    result_deadline: str | None = None  # ISO date by which a test result must settle
    result_deadline_raw: str | None = None
    review_date: str | None = None  # ISO date of a stated review/readout
    price_from_signed_quote: bool = False  # price/fees live in data ("signed quote", "approved slot quotes")

    # ---- value terms stated in the question -----------------------------
    value_terms: dict[str, float] = field(default_factory=dict)  # ad_id -> USD per qualifying outcome
    value_terms_effective_on: str | None = None  # ISO date, "published and effective on"
    value_terms_include_returns_and_credits: bool = False  # "already reflect returns and offer credits"

    # ---- audits / worst case --------------------------------------------
    audited_rate_floor_pct: float | None = None  # "The audited rate must be at least 88%"
    audited_rate_definition: str | None = None  # "Divide audited X by all audited Y ..."
    audit_rules: list[str] = field(default_factory=list)  # verbatim audit-handling sentences
    use_latest_published_audit_snapshot: bool = False  # "Use its latest published snapshot even if reconciliation is pending"
    defer_ad_with_pending_audit: bool = False  # "If the latest audit is pending, defer that ad ..."
    zero_tolerance_checks: list[str] = field(default_factory=list)  # "Require zero live-mode misroutes ..." (separate from the secondary limit)
    checks_apply_separately: bool = False  # "The first-attempt floor and the zero-misroute requirement apply separately"
    leave_budget_open_if_none_qualify: bool = False  # "... or leave the budget open if neither qualifies"
    latest_signed_snapshot_supersedes: bool = False  # "latest signed ... reconciliation available at the cutoff replaces earlier signed snapshots"
    dashboard_is_explanatory_only: bool = False  # "A dashboard export marked operational can help explain demand."
    worst_case: bool = False
    worst_case_audit: dict[str, Any] | None = None  # cohort/adjudicated/unresolved/observed events/limit

    # ---- creative / test hooks ------------------------------------------
    required_creative: str | None = None  # "Placement approval requires the shipped creative to use X"
    draft_test_question: str | None = None  # "The draft creative question is '...'"
    draft_test_status: str | None = None  # "awaiting_approval"
    conditional_followup: dict[str, Any] | None = None  # {"ad_id", "only_if": "settled_count_zero"}
    use_available_room: bool = False  # "Use the available room in each approved market ..."
    creative_constraints: list[str] = field(default_factory=list)  # verbatim "keep/preserve/no other asset" sentences

    # ---- restated definitions -------------------------------------------
    outcome_definition: str | None = None  # verbatim outcome-definition sentence(s)
    restated_outcome_phrase: str | None = None  # "optimizing for <phrase>" / "needs <phrase>"
    restated_secondary_limit_pct: float | None = None  # "caps the ... rate at 8%"
    restated_secondary_operator: str | None = None  # "<=" / ">="

    # ---- what the answer must contain -----------------------------------
    asks_for_test: bool = False
    asks_for_creative_brief: bool = False
    asks_for_counts: bool = False
    asks_for_timestamp: bool = False
    asks_for_forecast: bool = False
    asks_for_language_comparison: bool = False
    asks_for_breakdown: bool = False
    asks_to_cite_creative_detail: bool = False  # "cite the specific timestamp, image detail, or line of copy"
    asks_for_stress_test: bool = False  # "if one more return/substitution/failure ..."
    asks_for_spend_order: bool = False  # "order in which to reserve", ranking of bookings
    asks_for_market_split: bool = False
    asks_about_pending_evidence: bool = False  # pending/unfinished report that may change the answer
    peer_benchmark: bool = False
    worst_case_requested: bool = False

    # ---- free text ------------------------------------------------------
    notes: list[str] = field(default_factory=list)  # "Account note: ..." verbatim
    unparsed: list[str] = field(default_factory=list)  # constraint-looking fragments not parsed
    llm_extras: dict[str, Any] = field(default_factory=dict)  # filled only by the llm_fallback hook

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
