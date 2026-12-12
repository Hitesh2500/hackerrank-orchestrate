# Campaign budget agent — HackerRank Orchestrate, December 2026

The agent reads one marketing request at a time, retrieves only the evidence published by the request's `as_of`
cutoff, inspects creatives and completed A/B comparisons when the question depends on them, and returns a plan in
the `output.csv` contract. A deterministic engine computes every number. The model, Claude (Opus 5.5) through the
Claude Code CLI, decides which request terms apply and writes the creative recommendations, comparisons,
citations and rationale.

## Setup

Requirements:

- Python 3.10+ with Pillow (`pip install -r requirements.txt`)
- `ffmpeg` and `ffprobe` on `PATH`, for video frames and loudness
- Claude Code CLI (`claude`), signed in (`claude` then `/login`) or with `ANTHROPIC_API_KEY` set. The agent runs it
  headless as `claude -p`. Set `CLAUDE_BIN` if it is not on `PATH`.

Run from the repository root, with the kickoff `dataset/` folder in place. The folder can be moved and pointed to
with `CAMPAIGN_DATASET_DIR`.

## Reproduce

```bash
python3 code/main.py                      # 500 scored requests -> output.csv at the repository root
python3 code/evaluation/main.py           # evaluation/evaluation.md and evaluation/usage_report.md
```

Useful variants:

```bash
python3 code/agent/selfcheck.py           # engine only: reproduces all 37 worked samples (37/37, 270/270 rows)
python3 code/main.py --sample             # agent on the 37 samples -> code/runs/sample/output.csv
python3 code/main.py --cases case_43,case_82 --run-name pilot
python3 code/main.py --offline            # engine only, no model calls, empty text fields
```

Options:

- `--workers N`: parallel cases (default 4)
- `--model`: default `claude-opus-5-5`
- `--effort`: default `medium`
- `--fresh`: ignore cached results

Each case's model result is cached in `code/runs/<run>/cases/`, so an interrupted run resumes where it stopped. The
CSV is rebuilt from the cache every time.

## How it works

```text
code/main.py              orchestration, retries, CSV writer
code/agent/data.py        read-only SQLite access; every time-stamped query filters reported_on <= as_of
code/agent/rules.py       plan engine (metrics, eligibility, ranking, allocation, projections, test feasibility)
code/agent/tools.py       tools exposed to the model, scoped to one case
code/agent/mcp_server.py  minimal MCP stdio server for those tools
code/agent/media.py       images, video frames at timestamps (ffmpeg), audio loudness
code/agent/llm.py         headless Claude run: MCP config, JSON-schema output, trace capture
code/agent/assemble.py    recompute the plan from the model's parameters, validate IDs, build the CSV row
code/agent/prompts/system.md   the agent's system prompt
code/evaluation/main.py   evaluator and usage report
code/traces/              agent trace per scored case (stream-json; image bytes omitted)
```

### Steps per case

1. The model calls `get_case_evidence`. This returns:
   - the request and question, and the campaign brief;
   - the case's scopes, eligible or not;
   - every delivery in them, with its outcome and secondary reports visible at `as_of`;
   - published ad limits, with whether each is in force;
   - the campaign and peer ad catalog;
   - any delivery the question names.

   Records published after `as_of` are never shown.
2. The model calls `compute_plan({})` to see the default plan, then re-runs it with only the parameters the request
   requires:
   - a minimum outcome count, shared caps, or one-block / reservation rules;
   - per-ad contribution terms, extra rate gates, or report and ad exclusions;
   - test pricing and timing.
3. When the question involves a completed test, a creative, a timestamp, a placement requirement or a peer ad, the
   model calls `get_ab_test`, `get_video_segments` and `view_media`. `view_media` returns frames at chosen
   timestamps, plus loudness.
4. The model returns JSON (enforced with `--json-schema`). `assemble.py` then:
   - re-runs the engine with the model's final parameters, so allocations, unallocated budget, decision metrics and
     test cost, fit and deadline always come from code;
   - drops citations that do not exist or were published after the cutoff;
   - adds citations for every report behind the metrics.

### Engine rules

Verified against all 37 samples: exact allocations, unallocated budget and every decision-metric field.

- A report counts only if `reported_on <= as_of`; the latest visible report per delivery and event wins. A null count
  or numerator with `settles_on` means pending.
- Only `eligible = 1` scopes are used. The scope `max_spend_usd` is the cap; null means no scope cap.
- An ad is fundable in a scope only if its primary is confirmed and its secondary is confirmed and within the limit
  (inclusive).
- Ranking: `cost_per_outcome` ascending; `net_value` by net value per dollar of observed spend; and
  `max_confirmed_outcomes` by count.
- One greedy pass gives each pair min(scope cap left, ad limit in force, budget left). The latest published ad limit
  with `effective_on <= as_of` applies.
- Decision metrics have one row per delivery in an eligible scope.

## How the agent uses comparisons

`get_ab_test` returns each arm's deliveries, assignment notes, what changed and what was held fixed. It also returns
per-arm spend, outcomes, primary and secondary values for this request, pooled when an arm spans several deliveries.

- The prompt gives an element credit only when the comparison isolates it. When arms differ in several ways, the
  result compares whole ads, and a proposed test isolates the element.
- Contaminated or ineligible deliveries are called out rather than pooled.
- Proposed tests state the arms, what varies, what is held fixed and the switch rule. When the request gives prices,
  the engine adds the cost, the balance after rollout, the budget fit and (with dates) the result date and deadline
  fit.

## How the evaluator reviews decisions

`code/evaluation/main.py` checks each case in three groups, then asks an LLM judge (Claude Sonnet 5.5) whether the
plan answers the question and whether its claims follow from the evidence.

- **Evidence**
  - The trace shows the case evidence was retrieved.
  - Every cited ID exists and was published by the cutoff.
  - The A/B test, video segments and creative were retrieved when the question depends on them.
- **Reasoning**
  - Every decision-metric row is recomputed independently from the raw reports.
  - Analyzed comparisons match the recorded comparison and arms.
  - Proposed tests are complete.
  - Test cost and fit are recomputed.
- **Decision**
  - The budget reconciles.
  - Funds go only to eligible scopes, within caps and in-force limits.
  - Funded ads have a confirmed primary and a passing settled secondary.
  - The ranking is consistent.
  - The question's quantitative terms are applied.

On the 37 samples, all checks pass. Negative controls each fail as expected: an ineligible scope, an over-limit
amount, a failing secondary, a wrong metric, a citation after the cutoff, wrong arms, and an unreconciled budget.

## Results of the submitted run

- `output.csv`: 500 rows, exact header, every scored `case_id` once, compact single-line JSON, UTF-8 with LF line
  endings, no model failures, no contract errors.
- `evaluation/evaluation.md`:
  - 340 PASS, 155 PASS WITH NOTES, 5 FAIL.
  - All deterministic checks pass in all 500 cases; the 5 FAILs and the notes come from the LLM judge.
  - Most notes say a proposed test gives no budget or timing when the request did not price a test.
- `evaluation/usage_report.md`: 500 Opus 5.5 sessions, 2,596 model calls, about 20.0M tokens, estimated $48.00
  ($0.096 per request); the judge cost an estimated $19.24 more.
- One correction after evaluation:
  - The judge found that case_642 ignored a worst-case audit bound defined in its request.
  - The engine gained `secondary_overrides`, and both cases whose requests define such a bound (case_642, case_643)
    were re-run through `code/main.py`.
  - Their superseded results and traces are kept in `code/runs/scored/superseded/`; every other row comes from the
    first full run.

## Cost and nondeterminism

- Usage comes from the CLI's per-session `modelUsage` and `total_cost_usd`; see `evaluation/usage_report.md`.
- The CLI does not expose sampling settings, so the text fields and the model's parameter choices can vary between
  runs. Numbers are deterministic given the parameters. The cached per-case results make the submitted CSV
  rebuildable exactly: delete `code/runs/scored/` to re-query the model.
- Audio is not transcribed. No request depends on spoken content; silent and audible cuts are told apart with
  ffmpeg loudness.
