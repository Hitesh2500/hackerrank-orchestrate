# Token usage and estimated model cost

Split: scored. Requests: 500. Output SHA-256: `dc5bb6ae931c5979e67c67e41d72d96938db7f5f1b5e1235e9ff2e708720410c`.

| Provider and model | Calls or operations in this run | Metered input tokens | Metered output tokens | Estimated API cost |
|---|---:|---:|---:|---:|
| Local evidence retrieval (Apple NaturalLanguage English word embeddings, revision 1 (300 dimensions), no qualitative records) | 499 embedding scoring batches; 1845 uncached vocabulary lookups | 0 | 0 | $0.00 |
| Local Tesseract English OCR | 0 OCR invocations | 0 | 0 | $0.00 |
| Verified cached OCR text from video frames | 0 frame lookups | 0 | 0 | $0.00 |
| Content-addressed media observation catalogue | 380 verified lookups | 0 | 0 | $0.00 |
| Hosted text or vision generation | 0 | 0 | 0 | $0.00 |

**Total metered tokens: 0. Average per request: 0. Estimated total API cost: $0.00. Cost per request: $0.00.**

The word-embedding model consumes words and returns vectors, and OCR consumes pixels. Neither service bills language-model tokens. The counts above separate scoring calls, word lookups, OCR and cached observations. Development-time coding and visual annotation are outside this inference run. Device time, electricity and development subscriptions are outside the API-cost estimate.

Local media reads for hash verification: 72. The agent accepts a precomputed observation only when the supplied local asset hash matches. No generated answer rows are cached.
