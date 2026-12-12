# Token usage and cost — run `scored`

Source: the `modelUsage`, `num_turns` and `total_cost_usd` fields that the Claude Code CLI reports for every headless session (`claude -p --output-format stream-json`), saved per case in `code/runs/scored/cases/`. Costs are the CLI's list-price estimates in USD.

## Agent run that produced output.csv

- Provider: Anthropic (Claude, called through the Claude Code CLI in headless mode)
- Requests in the run: 500
- Agent sessions (including retries): 500
- Model calls (assistant turns): 2596

| Model | Input (uncached) | Cache write | Cache read | Total input | Output | Total tokens | Est. cost USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| claude-opus-5-5 | 3,090 | 3,628,209 | 15,594,167 | 19,225,466 | 791,950 | 20,017,416 | 48.00 |
| **All models** | 3,090 | 3,628,209 | 15,594,167 | 19,225,466 | 791,950 | 20,017,416 | 48.00 |

- Total tokens: 20,017,416 (input 19,225,466, output 791,950)
- Average tokens per request: 40,035 (input 38,451, output 1,584)
- Estimated total cost: $48.00
- Estimated cost per request: $0.0960
- Model calls per request: 5.2

## Superseded sessions (not in output.csv)

After the evaluator found a decision error in a case whose request defines a worst-case bound for a pending audit, the solution gained the `secondary_overrides` parameter and every case with such a bound (case_642, case_643) was re-run through `code/main.py`. The table above counts the sessions whose results are in output.csv. The superseded sessions used:

- Sessions: 2; model calls: 11; input tokens 74,125; output tokens 3,917; estimated cost $0.21
- All agent sessions including superseded: 502 sessions, 2607 model calls, 20,095,458 tokens, estimated $48.20

## Evaluator (separate from the submission run)

The LLM judge in `code/evaluation/main.py` made 1384 model calls for 500 cases.

| Model | Input tokens | Output tokens | Est. cost USD |
|---|---:|---:|---:|
| claude-sonnet-5-5 | 6,324,717 | 589,883 | 19.24 |
