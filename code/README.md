# Evidence-based campaign planner

The solution is a local Python 3 agent and evaluator for the supplied challenge data. It requires only the Python standard library. If Pillow is already present, it additionally records image dimensions and sampled color statistics; the planner does not install packages or require a hosted model, credentials, or network access.

## Run

From the repository root, using the same Python environment:

```powershell
python code\main.py
python code\evaluation\main.py
python -m unittest discover -s code -p "test_*.py"
```

`code/main.py` exposes `EvidenceStore` and `CampaignAgent.plan(request)` for callers that want to use the planner as a Python API. The CLI reads all scored requests and their case scopes, campaign briefs, creative catalog entries and local assets, delivery reports, outcome and secondary reports, spend limits, completed tests, and video-segment reports. It writes the scored `output.csv` at the repository root and one trace record per request to `code/traces/scored_agent_traces.jsonl`.

## Decision method

Every report is filtered to the request's `as_of` date. The planner selects the latest available outcome snapshot per delivery/event, so a newer signed reconciliation replaces an earlier cumulative snapshot; reports published or settled after the cutoff remain pending. Only the exact qualifying event is treated as an outcome, and only eligible client campaign placements can receive an allocation. Current signed spend caps and indivisible booking quotes supersede provisional, superseded, or future terms.

For regular rollouts, a campaign-pooled Gamma-Poisson posterior estimates qualifying outcomes per dollar and uses its lower 15th percentile as a conservative score. A Jeffreys-prior Beta-Binomial posterior estimates the probability that a measured secondary rate meets its limit. Per-market creative selection and budget distribution use those evidence-based scores, and any spend without settled primary evidence plus a passing secondary check remains unallocated. If a request explicitly asks for a worst-case secondary projection, that projection is labeled and evaluated against the stated limit rather than presented as settled performance. Placement-required creative elements are enforced before allocation.

For signed complete-block requests, the planner evaluates the current eligible quote, applies request-specific minimum outcome and no-partial-block rules, and projects outcomes from the matching historical delivery when requested. Net-value bookings use signed contribution terms less incentives and booking cost; a block is not funded when its projected net value is nonpositive. Completed A/B arms are reconstructed from their assigned delivery IDs. Arm-level outcome and secondary counts are recomputed from settled reports; claims are limited by the recorded assignment design and actual delivery dimensions. Proposed tests isolate one element, honor conditional eligibility gates, and report explicit cost/timing feasibility when the supplied quote provides those terms. Requested peer/reference deliveries are checked for qualifying-event and audience comparability; engagement and creative may inform a test idea but are not substituted for client outcomes.

The local media assets are read and fingerprinted. Images are described only by measurable file/image metadata; the agent does not infer unobserved objects or scenes. Video segment engagement is cited as engagement evidence, not as a substitute for qualifying outcomes.

## Evaluator and reproducibility

Run `python code\evaluation\main.py` after producing the CSV. The evaluator writes one verdict per scored case to `code/evaluation/evaluation.md`. It validates the exact output header and case coverage, JSON array shapes, source-ID resolution, campaign and placement eligibility, budget and spend caps, allocation-to-metric support, every secondary-limit check, placement-required creative, proposed-test design and available cost/deadline feasibility, and trace consistency. `code/evaluation/usage_report.md` reports the actual full-run model usage. No hosted LLM was used: token counts and model API costs are zero; local posterior calculations are deterministic for the same inputs.

No separate dependency manifest is needed because the required runtime uses only the Python standard library.
