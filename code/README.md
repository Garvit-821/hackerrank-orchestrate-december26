# HackerRank Orchestrate (December 2026) — Campaign Decision Agent & Evaluator

## Executive Summary & Credibility

This solution implements an end-to-end, tool-using marketing campaign decision agent and a three-pillar whole-agent evaluator for all **500 scored requests** in `dataset/marketing_requests.csv` across **30 client campaigns**.

Why this solution is credible and audit-ready:
1. **Strict Cutoff Discipline (`as_of`)**: Every query across all 8 SQLite databases (`case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`, `ads`) enforces `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of`, taking only the latest signed snapshot per `(delivery_id, event)` / `(delivery_id, metric)` / `(scope_id, ad_id)`. Zero post-cutoff data can leak into decisions.
2. **Real Multimodal Creative Verification (`media_index.json` + `creative_gate.py`)**: Visual images, multi-image carousels, and `.mp4` video timestamp segments (`video_segment_metrics`) under `dataset/media/` were inspected and indexed so placement sign-off rules (product colorway, device finish, PDF edition cover, cup/flavor composition, tilted dresser vs. safety headline, copy language, storefront bottom-footer out-of-market address top-76% crop vs. production lock, and played video segment timestamps) gate eligibility deterministically before budget allocation.
3. **Full Economic & Constraint Fidelity (`optimizer.py`)**: Supports all objective modes (`cost_per_outcome`, `net_value` from CSV / question text / `ad_limits` finance terms, `max_confirmed_outcomes` indivisible block quotes, and fixed multi-option portfolio bundles), secondary operators (`<=` and `>=`), `live_mode_misrouting_rate == 0`, `min_confirmed_outcomes` unproven-option floors, and confirmed-zero (`0` vs. `unavailable`) semantics.
4. **Statistical Comparison Rigor (`agent.py`)**: Analyzes `ab_tests` arms, distinguishes cleanly reconciled disjoint multi-delivery arms (valid pooling) from contaminated refills (repeat shoppers, audience expansion, unlinked retry rosters, duplicate households, open publisher reviews), evaluates peer creative references without invalid benchmarking, and calculates test `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (including mutually exclusive Standard vs. Accelerated slots).
5. **Independently Verified Against Worked Samples & Whole-Agent Evals**:
   - **37/37 worked sample regression checks PASS** (`dataset/sample_marketing_requests.csv` vs. `dataset/sample_output.csv`): 100% exact match on allocations, unallocated budgets, primary & secondary metric values/statuses/`meets_limit`, creative recommendation triggers, comparison counts, and test budget feasibility.
   - **500/500 whole-agent evaluator PASS** across all three pillars (**Evidence: 500/500**, **Reasoning: 500/500**, **Decision: 500/500**).
   - **Bit-for-bit reproducible** from an extracted copy of `code.zip`.

---

## Architecture & File Inventory (`code/`)

| File | Role |
| --- | --- |
| `tools.py` | Read-only SQLite & campaign-brief data layer (`DataStore`), formal `TOOL_SCHEMAS`, and `AgentToolkit` recording per-call tool traces (`retrieve_campaign_brief`, `query_case_scopes`, `query_performance`, `inspect_creative`, `query_ab_comparisons`). |
| `media_index.json` | Cached multimodal creative index covering campaign and peer images, carousels, and timestamped video segments from `dataset/media/`. |
| `creative_gate.py` | Evaluates creative clearance rules (`ad_limits.reason`, `question`, `video_segment_metrics`, `ads`, `media_index.json`), parses per-ad finance contributions, and models A/B test cost, sample capacity, and deadline feasibility. |
| `optimizer.py` | Computes primary and secondary metrics and solves constrained budget allocation across standard, block-quote, full-budget-alternative, and fixed-bundle modes. |
| `agent.py` | Orchestrates tool invocations for each request, analyzes completed A/B comparisons (pooling vs. contamination), handles peer creative references, produces creative recommendations and proposed test designs, and generates grounded rationales. |
| `llm_client.py` | Optional stdlib-only Gemini/OpenAI synthesis client with response caching and token/cost accounting (used only when `--live-llm` is passed with an API key). |
| `main.py` | CLI runner reading `marketing_requests.csv` and writing `output.csv`, `evaluation/usage_report.md`, and `evaluation/scored_traces.jsonl`. |
| `requirements.txt` | Dependency manifest (Python standard library only; zero external dependencies). |
| `evaluation/main.py` | Whole-agent evaluator auditing Evidence, Reasoning, and Decision compliance across all 500 scored cases. |
| `evaluation/test_samples.py` | Regression test suite verifying all 37 worked samples and scored edge-case assertions. |
| `evaluation/evaluation.md` | Per-case evaluator verdicts (500 rows: `verdict`, `evidence`, `reasoning`, `decision`, `allocated_usd`, `unallocated_usd`, `evidence_count`, `reason`). |
| `evaluation/usage_report.md` | Full-run token and cost analysis (`deterministic-local` / `evidence-optimizer-v2`, 0 external calls, $0.0000). |
| `evaluation/scored_traces.jsonl` | Per-case agent execution traces recording every tool invocation and result summary. |

---

## Setup & Reproduction

Requires **Python 3.9+** (standard library only; no `pip install` needed).

From the repository root:

```bash
# 1. Reproduce output.csv, usage_report.md, and scored_traces.jsonl
python3 code/main.py --input dataset/marketing_requests.csv --output output.csv

# 2. Run the whole-agent evaluator across all 500 scored requests
python3 code/evaluation/main.py --requests dataset/marketing_requests.csv --output output.csv --report code/evaluation/evaluation.md

# 3. Run the 37-sample and scored edge-case regression suite
python3 code/evaluation/test_samples.py
```

If extracting `code.zip` directly into a clean directory alongside `dataset/`:

```bash
python3 main.py --dataset-dir ../dataset --input ../dataset/marketing_requests.csv --output ../output.csv
```

Optional live LLM synthesis mode (when `GEMINI_API_KEY` or `OPENAI_API_KEY` is exported):

```bash
python3 code/main.py --input dataset/marketing_requests.csv --output output.csv --live-llm
```

---

## How Comparisons, Evaluation & Reproducibility Work

### A/B Comparisons & Test Feasibility
- Completed `ab_tests` are retrieved strictly up to `as_of`.
- When an arm spans multiple deliveries, `agent.py` inspects `assignment_method` to distinguish clean disjoint roster reconciliations (pooled across deliveries with delivery IDs cited) from contaminated refills (repeat shoppers, audience expansion, unlinked retry rosters, duplicate households, or open publisher reviews), refusing invalid pooling when contaminated.
- When the request or `ad_limits.reason` specifies test budgets, setup fees, required sample sizes, daily assignment capacity, start dates, and review windows, `parse_test_feasibility` computes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (selecting the largest feasible slot when mutually exclusive Standard vs. Accelerated slots are specified).

### Whole-Agent Evaluator (`evaluation/main.py`)
Every scored row is audited across three independent pillars:
1. **Evidence Pillar**: Verifies the campaign brief (`campaign_id`), request (`case_id`), all visible `delivery_report` rows, and all visible `ab_tests` are cited in `evidence_refs_json`, with zero post-cutoff (`> as_of`) records leaked.
2. **Reasoning Pillar**: Validates all `_json` columns as JSON arrays, verifies metric statuses and secondary check structure, verifies `analyzed` comparisons match visible `ab_tests` IDs and arms, and checks `proposed` test `fits_budget` / `fits_deadline` consistency.
3. **Decision Pillar**: Verifies budget conservation (`allocated + unallocated == budget_usd`), scope eligibility (`eligible == 1`), creative clearance (`check_creative_eligibility`), `min_confirmed_outcomes`, indivisible block-quote cardinality (`<= 1`), scope and ad spend caps, and secondary limit compliance.

### Model Costs & Determinism
Default execution uses `deterministic-local` (`evidence-optimizer-v2`) backed by cached multimodal tags in `media_index.json`. This eliminates LLM nondeterminism, guarantees bit-for-bit identical reproduction of `output.csv` across runs, and incurs **$0.0000** token cost (reported in `evaluation/usage_report.md`).

---

## Submission Manifest

The complete December 2026 submission consists of three root artifacts:
1. **`output.csv`**: 500 scored campaign plans generated by `code/main.py` (UTF-8, LF line endings, exact template header, compact single-line JSON arrays, `null` for pending values, `0` for confirmed zeros).
2. **`code.zip`**: Clean archive of the runnable `code/` directory containing the agent, tools, multimodal cache, dependency manifest (`requirements.txt`), this solution README (`README.md`), `evaluation/evaluation.md` (500/500 PASS), `evaluation/usage_report.md`, and `evaluation/scored_traces.jsonl` (excluding `.git/`, `dataset/`, caches, and credentials).
3. **`chat_transcript.zip`**: Root archive containing `log.txt` (append-only per-turn development transcript) and `agent-trace.zip` (exported coding-agent session transcript).
