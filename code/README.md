# Marketing budget agent

The agent converts each client request into a budget allocation across ad variants and eligible placements. It retrieves the campaign brief and the dated delivery, outcome and guardrail records. It can inspect the supplied ad, examine an A/B test, price a future test and leave money unallocated. The practice and scored requests use the same planner.

## Run

Use Python 3.9 or later from the repository root, with the supplied dataset at `dataset/`. The Python code uses the standard library. On macOS the optional Swift and Apple NaturalLanguage runtime provides local English word embeddings. Other systems automatically use the lexical evidence ranker. To select the lexical path explicitly, set `ORCHESTRATE_EMBEDDINGS=off`. A change of ranker can change the supporting textual citations.

```sh
python3 code/main.py --sample
python3 code/main.py
```

The first command generates the practice CSV, traces, worked-answer comparison and reports under `sample-results/`. The second generates `output.csv`, a trace for every request under `code/evaluation/traces/`, an evaluation verdict per case, and the usage report. To explore one request, run `python3 code/main.py --sample case_01 --output worked-plan.csv --trace worked-trace.json`. For a batch with custom destinations, supply both `--output` and `--results-dir`.

## How a decision is made

1. **Retrieve the client's evidence.** `case_evidence.py` joins the requested case, scopes, deliveries and source records, filters by the decision cutoff and retrieves external benchmark records separately. `evidence_search.py` ranks available qualitative evidence using a combination of specific query terms and semantic similarity to the request. The selected text and source IDs appear in the trace and supporting citations.
2. **Measure the right outcome.** `delivery_metrics.py` and `metric_terms.py` calculate cost per qualifying outcome, confirmed outcome count, or net value. They preserve missing values and distinguish pending snapshots, observed zeroes and documented fixed-cohort bounds. Secondary limits are tested on unrounded values. A dated per-unit contribution can supersede general campaign economics.
3. **Establish which ads can run.** `creative.py` and `media_tools.py` connect copy, calls to action, the local image or video and the relevant playback window to the booking conditions. When the signed policy restricts the creative, the planner consults the clearance result before assigning dollars.
4. **Allocate and compare.** `allocation.py` and `booking_terms.py` apply eligibility, dated limits, shared or individual caps, operational capacity and booking sizes. They rank divisible inventory by the relevant return per dollar and compare whole bookings at their signed prices. `comparisons.py` uses actual assigned arms and delivery IDs; filtered, overlapping or unmatched evidence limits what an experiment can establish.
5. **Explain the plan and propose tests.** `insights.py` calculates request-specific figures such as a break-even threshold, a pooled cost, historical benchmark, return-rate cushion or projected block value. `test_designs.py` describes a controlled change, what stays fixed and the switching rule. When supplied, the price includes both arms and fixed charges; eligibility, delivery and reporting time affect feasibility. A proposed test is separate from the rollout balance.
6. **Evaluate the generated plan.** `evaluation/assess.py` checks source visibility, metrics, guardrails, spending, experiments, media evidence and trace consistency. Practice references are opened only after predictions have been written. A reference match on a numeric field has a stronger interpretation than a passing structural check on a creative recommendation.

## Media and model use

`media_observations.json` contains neutral descriptions of supplied artwork, sampled video windows and selected OCR text. The development assistants recorded these observations from the actual media. Each cached observation is addressed by local asset SHA-256 and, where applicable, playback range. It contains no allocation or expected case output. A novel asset or missing observation can trigger a local English OCR fallback. Install FFmpeg or mpv and Tesseract with English data for that path (on macOS, `brew install ffmpeg tesseract`). Custom executable locations are supported with `FFMPEG_BINARY`, `MPV_BINARY` and `TESSERACT_BINARY`. An unsupported visual condition can leave spend on hold.

Core arithmetic is deterministic. A trained local word-embedding model ranks text when available; cached pixel observations and local OCR support media interpretation. No hosted LLM or API key is required. Free-form intent detection, visual matching and copy suggestions combine domain rules and retrieval. Unfamiliar phrasing or visual conditions can require human judgement. Three sampled frames cannot describe every instant of an arbitrary video. Reported cost covers the final local inference run, separately from development-time coding and media review.

## Recheck the saved outputs

```sh
python3 code/evaluation/check_delivery_metrics.py
python3 code/evaluation/check_allocation.py
python3 code/evaluation/main.py --sample sample-results/output.csv sample-results/traces
python3 code/evaluation/main.py output.csv code/evaluation/traces
```

The independent batch check reopens the supplied inputs and each saved trace. It exits with a nonzero status for a failed case. REVIEW is a distinct verdict for evidence that could be verified only partly. A PASS records the conditions the local checker verified. HackerRank's private scored answers are unavailable.
