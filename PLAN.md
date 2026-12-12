# PLAN — Are the Campaigns Working? (HackerRank Orchestrate, Dec 2026)

Status: plan only. Nothing below is built yet. Waiting for approval.

## 0. Setup state (verified 2026-12-12)

- The checkout is `ayush00git/hackerrank-orchestrate-december26` on branch `claude/practical-cori-2x0wvp`. HEAD `44cc3a7` is identical to upstream `interviewstreet/hackerrank-orchestrate-december26`.
- The starter files `code/main.py`, `code/evaluation/main.py`, `evaluation.md` and `usage_report.md` are all empty.
- Tooling present: Python 3.13, pandas, pydantic, pillow, ffmpeg/ffprobe.
- The `anthropic` SDK is not installed. `api.anthropic.com` is reachable from here; `api.openai.com` is blocked.
- `log.txt` has been created with the session-start entry (AGENTS.md format).
- `log.txt` and the submission zips are excluded locally through `.git/info/exclude`, which is not committed.

## 1. Task in one paragraph

There are 500 scored requests in `dataset/marketing_requests.csv`. For each one we write a row of `output.csv` at the repo root with these columns:

`case_id, allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale`

Each plan may only use evidence with `reported_on <= as_of`, eligible scopes, and caps and limits in force. It optimizes the stated objective and respects the secondary limit.

Deliverables:
- `output.csv`
- `code.zip`, containing the agent, the evaluator, traces, `evaluation/evaluation.md` (one verdict per case) and `evaluation/usage_report.md`
- `chat_transcript.zip`, containing `log.txt` and `agent-trace.zip`

## 2. Verified data rules

A prototype rule script reproduces all 37 worked samples exactly: allocations 37/37, unallocated budget 37/37, and decision_metrics rows 270/270 on every field.

| # | Rule |
|---|---|
| R1 | A report counts only if `reported_on <= as_of`. The latest visible report per (delivery, event or metric) wins. A NULL count or numerator with `settles_on` set means `pending`. |
| R2 | Use the case's scopes with `eligible=1` only; drop `eligible=0` from both allocations and decision metrics. A cap of 0 still appears in decision metrics but gets $0. |
| R3 | An ad is fundable only if the primary is confirmed and the secondary is confirmed with `meets_limit=true`. The comparison is inclusive, for both `<=` and `>=`. |
| R4 | Ranking:<br>• `cost_per_outcome`: spend/outcomes, ascending.<br>• `net_value`: net value = outcomes×(value − incentive) − spend; rank by net value/spend, descending.<br>• `max_confirmed_outcomes`: outcomes, descending. |
| R5 | Run one greedy pass over all fundable (ad, scope) pairs in rank order. Each pair gets min(scope cap left, ad limit, budget left). A scope can fund a second ad. An ad is never funded where it has no delivery. Unallocated = budget − sum of allocations, as an integer. |
| R6 | An ad limit applies when `reported_on <= as_of` and `effective_on <= as_of`; the latest such limit wins, and `max_spend_usd` is the cap. |
| R7 | Decision metrics have one row per delivery in an eligible scope. They carry `spend_usd` and `qualifying_outcomes`, with values rounded to 2dp. |

## 3. What the samples do NOT cover (scored set only)

None of the 37 samples matches any of the 20 question templates in the scored set. The counts below are exact.

- **171 pairs of identical requests** (342 rows) have the same question text but different evidence. Never reuse an answer by question text.
- **Questions that change the rules:**
  - 40 have a minimum-outcomes threshold ("require at least N confirmed").
  - 18 have shared caps across two ads.
  - 10 are no-partial / one-block bookings (`max_confirmed_outcomes` plus a projection).
  - 10 are net-value reservations with `incentive_cost_usd`.
  - 6 give per-unit contribution terms in the question text.
  - 10 use an audited-rate floor (`>=`).
- **Report restatements:**
  - 84 cases have more than one visible outcome report.
  - `measurement_definition` marks signed reviews, reconciliations, dashboard placeholders, operational exports and partial days.
  - 41 cases have a pending or unavailable primary.
- **Text-only terms:** block quotes, reservation terms, signed test quotes, setup fees and sample sizes exist only in `ad_limits.reason`. 142 cases have limits that are not yet visible or not yet in effect.
- **Tests:**
  - 96 cases have a completed A/B test; all tests have 2 arms. In 14 tests an arm spans several deliveries, with roster or returns reconciliation notes to read before pooling.
  - 20 need test cost math: 14 give the price per arm in the question, and 6 give arm prices, fees and slot dates in `ad_limits.reason`, so they also need `fits_deadline`.
  - 26 cases have video-segment data, and in 24 deliveries the segments are windows into the master video.
- **Creative and peer inspection:** 19 peer-benchmark cases and 14 creative-compliance cases.
- **No sample analog at all (64 cases):**
  - shared caps (18)
  - one-block bookings (10)
  - net-value reservations (10)
  - audited-rate floors (10)
  - multi-delivery experiment audits (12)
  - booking options (2)
  - translation tests (2)

  The rules for these come from the question text alone, so they stay **unverified** until hand-checked.

## 4. Design

The LLM interprets the request and writes the text. Code does every number and every constraint.

```text
code/
  main.py              # python3 code/main.py  -> ../output.csv (all 500); --cases, --sample flags
  agent/data.py        # read-only SQLite access, as_of filtering, ID lookup
  agent/rules.py       # R1–R7 + parameterized extensions (min_outcomes, shared caps, blocks,
                       # report exclusions, unit terms, incentive, test cost/fit/deadline math)
  agent/tools.py       # tools the model calls: brief, scopes, deliveries, reports, limits,
                       # ab_test, video_segments, ad, view_media, compute_plan(params)
  agent/media.py       # image load; ffmpeg frames at segment bounds; carousel = newline paths;
                       # ffmpeg volumedetect for sound vs silent (no speech model)
  agent/llm.py         # Anthropic tool loop, usage logging, per-case JSONL trace
  agent/validate.py    # output contract + budget/eligibility/cap/limit/as_of checks
  agent/prompts/       # system prompt
  evaluation/main.py   # evaluator -> evaluation/evaluation.md, evaluation/usage_report.md
  traces/              # scored agent traces (go in code.zip)
  README.md, requirements.txt
```

Each case runs through these steps:

1. Code builds an evidence pack (only records visible at `as_of`, with their IDs) and a baseline plan from R1–R7.
2. The model reads the question and the pack and inspects creatives when the question needs it. It then calls `compute_plan` with explicit parameters, such as `min_outcomes=9`, excluding an operational export, or test prices.
3. The model returns structured output: creative recommendations, comparisons, evidence detail text and rationale. Amounts, metrics and test math come from code.
4. A validator runs; one repair turn is allowed on failure.
5. The writer outputs compact single-line JSON, UTF-8 with LF line endings.

## 5. Steps (each has a pass check)

| Step | Work | Pass check |
|---|---|---|
| S1 | `data.py` + `rules.py` (R1–R7), offline, no LLM | 37/37 allocations, 37/37 unallocated, 270/270 decision-metric rows vs `sample_output.csv` |
| S2 | Rule extensions for section 3, tested against hand-worked scored cases (1–2 per archetype, including E/Q/R/T/Z) | The hand-worked answers match the code |
| S3 | Tools + media (images, video frames, carousels, text-only ads) | Every `media_path` resolves; frames are extracted at segment timestamps |
| S4 | LLM loop + validator + writer; run on the 37 samples | Numeric fields match the samples; text fields reviewed by hand |
| S5 | Pilot on about 25 scored cases (every archetype) | 0 validator failures; tokens and cost per case measured |
| S6 | Full 500-case run → `output.csv` | Exact header, 500 rows, every `case_id` matched, JSON arrays, LF line endings |
| S7 | Evaluator: deterministic re-checks plus an LLM judge on reasoning; usage report | `evaluation.md` has 500 verdicts; `usage_report.md` lists models, calls, tokens and cost for the S6 run |
| S8 | Package `code.zip` and `chat_transcript.zip` per SUBMISSION.md | Unzip in a clean directory, rerun the README command, archive listing checked |

The deterministic checks in S7 cover:
- the cited records exist and have `reported_on <= as_of`;
- scopes are eligible; caps and limits are respected;
- the budget reconciles;
- metrics recompute from the cited records;
- the secondary limit is respected;
- test cost and fit are recomputed.

## 6. Decisions needed from you

1. **API key.** Anthropic is the only allowed LLM host. Please provide a key through the environment's credential prompt; it will not be written to any file. I will not use any key already in this container without your say-so.
2. **Model.** My recommendation:
   - Agent: `claude-opus-5-5` at $4/$20 per MTok.
   - Evaluator judge: `claude-sonnet-5-5` at $2/$10 per MTok.
   - A rough estimate, assuming about 20K input and 3K output tokens per case, is $50–80 for the full Opus run. This is unverified; the S5 pilot measures it.
3. **Commits.** I will commit `code/` and `PLAN.md` to `claude/practical-cori-2x0wvp`. `output.csv`, `log.txt` and the zips stay untracked (AGENTS.md).

## 7. Known limits

- **No audio input to the model.** No request asks about spoken words or music.
  - The audio-related cases (237, 614) ask for a cut that works without sound or for mute autoplay, and are judged from what is visible in the first seconds.
  - The "dialogue teaser" slot (cases 246, 379) is defined by a visual shot.
  - A loudness check covers sound vs silent: ffmpeg measures the Cadbury `ad_23` cut at −91 dB (silent) and `ad_21` at −15 dB.
  - Speech is not transcribed (no offline model, and the Claude API takes no audio).
- **Output is not fully reproducible.** Sampling settings can't be set on current models, so text varies between runs. Numbers come from code and are deterministic, and the model's per-case outputs are cached for reruns.
- **The scoring rubric is not published.** Field conventions copy the sample (`spend_usd`, `qualifying_outcomes`, statuses, `source_id` prefixes).
