# HackerRank Orchestrate · Project overview

**Which ad should we fund, where should it run, and how much of the remaining budget can we justify?** The agent answers that question for each marketing buyer. Each plan identifies the evidence available on the decision date, checks the client’s limits and explains any money left unspent.

## Steps 1–4 · One worked decision

1. **Retrieve the evidence.** Start with one request. Look up the client’s brief, the audiences and placements available, the ads actually served, and the reports published by the cutoff.
2. **Calculate the metrics.** In the Starbucks practice case, divide spend by first fulfilled orders. Separately, divide seven-day uninstalls by reviewed installs. Keep a pending count unknown.
3. **Allocate the budget.** Seattle video cost $6 per fulfilled order and had a 3.33% uninstall rate. It received its $110 cap. Boston text received its $55 cap at $9 per order and 4% uninstalls. Boston video was cheaper than text but exceeded the 10% uninstall ceiling. Seattle text’s review was due after booking closed. That left **$15 of the $180 unspent**.
4. **Explain and verify.** The agent reconstructed the Boston video-versus-text experiment. In Seattle it proposed moving the “Order ahead in the app” shot at 3–4 seconds to the opening. A future test would measure fulfilled orders and uninstalls. The recommendation cites the actual video segment. [Worked plan](worked-plan.csv) · [Worked trace](worked-trace.json)

## Steps 5–8 · From one example to 500 decisions

| Step | What the project now does |
|---|---|
| **5. Generalise the maths** | Handles cost per qualifying outcome, total confirmed outcomes and net contribution. It applies each client’s secondary metric, spending caps, booking prices and capacity. |
| **6. Answer different briefs** | Compares experiment arms, inspects ads, distinguishes incomplete results from measured zeroes, and checks the cost and timing of proposed tests. Local word embeddings help find relevant evidence. Stored media observations are matched to the supplied asset by its file hash and, for video, its playback window. |
| **7. Validate on the worked examples** | All **37 of 37** allocations and unspent balances matched the published examples. All **270 of 270** reference pairs of primary and secondary metrics matched. [Practice comparison](sample-results/practice-comparison.json) |
| **8. Generate and evaluate the scored run** | The final CSV contains **500 plans across 30 campaigns**, including **96 completed comparison analyses** and **189 proposed tests**. Each case has a saved trace and passed the local evaluator. The run used local models and cached media observations, with **$0 in model API charges**. [Output CSV](output.csv) · [Evaluation](code/evaluation/evaluation.md) · [Usage report](code/evaluation/usage_report.md) |

The local checks cover evidence dates, calculations, spending limits, experiment records and consistency with the saved trace. HackerRank’s private answers for the scored cases are unavailable. Creative suggestions still require judgement, particularly when a brief uses unfamiliar wording or a video changes between inspected frames.

**Step 9 remains open.** It covers packaging the code and development transcript, checking reproducibility from a clean folder, and reviewing the three files for upload. [Run instructions](code/README.md) · [Submission requirements](SUBMISSION.md)
