# Token Usage and Cost Report

- **Requests Processed**: 500
- **Model Provider**: `deterministic-local`
- **Primary Model**: `evidence-optimizer-v2`
- **Total Model Calls**: 0
- **Total Input Tokens**: 0
- **Total Output Tokens**: 0
- **Total Tokens**: 0
- **Average Tokens per Request**: 0.00
- **Estimated Total Cost (USD)**: $0.0000
- **Estimated Cost per Request (USD)**: $0.0000

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| `deterministic-local` | `evidence-optimizer-v2` | 0 | 0 | 0 | 0 | $0.0000 |

> Notes: Multimodal media assets are indexed once in `code/media_index.json` (caching), and deterministic SQLite evidence retrieval + constrained optimization (`evidence-optimizer-v2`) completes all requests with zero external LLM token overhead unless `--live-llm` is enabled.
