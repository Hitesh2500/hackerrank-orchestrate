# Token usage and estimated model cost

Split: practice. Requests: 37. Output SHA-256: `fe74a8e6f052b5d7b1f61ab3dfbaa2697a174e94ed2433b9b1e829d19ca014d4`.

| Provider and model | Calls or operations in this run | Metered input tokens | Metered output tokens | Estimated API cost |
|---|---:|---:|---:|---:|
| Local evidence retrieval (Apple NaturalLanguage English word embeddings, revision 1 (300 dimensions), no qualitative records) | 34 embedding scoring batches; 914 uncached vocabulary lookups | 0 | 0 | $0.00 |
| Local Tesseract English OCR | 0 OCR invocations | 0 | 0 | $0.00 |
| Verified cached OCR text from video frames | 2 frame lookups | 0 | 0 | $0.00 |
| Content-addressed media observation catalogue | 6 verified lookups | 0 | 0 | $0.00 |
| Hosted text or vision generation | 0 | 0 | 0 | $0.00 |

**Total metered tokens: 0. Average per request: 0. Estimated total API cost: $0.00. Cost per request: $0.00.**

The word-embedding model consumes words and returns vectors, and OCR consumes pixels. Neither service bills language-model tokens. The counts above separate scoring calls, word lookups, OCR and cached observations. Development-time coding and visual annotation are outside this inference run. Device time, electricity and development subscriptions are outside the API-cost estimate.

Local media reads for hash verification: 5. The agent accepts a precomputed observation only when the supplied local asset hash matches. No generated answer rows are cached.
