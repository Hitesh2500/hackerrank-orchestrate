# Model usage and cost report

Full-run requests: 500.

| Provider | Model | Calls | Input tokens | Output tokens | Total tokens | API cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| None (deterministic local-only implementation) | None | 0 | 0 | 0 | 0 | $0.00 |

Average tokens per request: 0 / 500 = 0. No model invocation occurred, so the measured external model-token usage and API cost are zero (not estimates).

The run is deterministic for fixed input files and Python/SQLite behavior. Twelve supplied still-image assets have narrowly scoped, locally reviewed observations used only to check matching signed placement requirements; this is not runtime image recognition and does not generalize to other assets. Video frames are not semantically interpreted; available segment counts/timestamps are engagement metadata only. No multimodal inference or external API was called, and there is no model nondeterminism or external API configuration.
