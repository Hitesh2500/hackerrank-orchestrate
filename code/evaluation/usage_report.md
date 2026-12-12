# Full-run token usage and cost

Run: the local planner invocation that generated `output.csv` from `dataset/marketing_requests.csv`.

| Provider | Model / method | Calls | Input tokens | Output tokens | Estimated cost |
|---|---|---:|---:|---:|---:|
| Local Python runtime | Campaign-pooled Gamma-Poisson posterior + Jeffreys-prior Beta-Binomial safety model | 500 | 0 | 0 | $0.00 |
| Hosted LLM/API | None | 0 | 0 | 0 | $0.00 |
| **Total** |  | **500 local inferences; 0 hosted calls** | **0** | **0** | **$0.00** |

- Requests in run: **500**
- Total tokens: **0** (the run does not tokenize prompts or call a language model)
- Average tokens per request: **0**
- Estimated total cost: **$0.00**
- Estimated cost per request: **$0.00**

Local posterior sampling uses fixed per-case seeds so scores and output are reproducible. Token counts are zero because no hosted model provider was used; local CPU time is not billed by a model API.
