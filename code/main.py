import argparse
import concurrent.futures
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import CampaignAgent
from llm_client import LLMClient
from tools import DataStore


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _process_request(
    req: Dict[str, Any],
    dataset_dir: str,
    llm: LLMClient,
    decision_metrics_scope: str,
) -> Dict[str, Any]:
    store = DataStore(dataset_dir)
    try:
        agent = CampaignAgent(store, llm=llm, decision_metrics_scope=decision_metrics_scope)
        return agent.run_case(req)
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Campaign Decision Agent on marketing requests.")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to dataset directory")
    parser.add_argument("--input", default="dataset/marketing_requests.csv", help="Input requests CSV")
    parser.add_argument("--output", default="output.csv", help="Output CSV path")
    parser.add_argument(
        "--usage-report",
        default="code/evaluation/usage_report.md",
        help="Path to write token usage and cost report",
    )
    parser.add_argument(
        "--trace-out",
        default="code/evaluation/scored_traces.jsonl",
        help="Path to write per-case agent execution traces",
    )
    parser.add_argument(
        "--decision-metrics-scope",
        choices=["all", "eligible-only"],
        default="all",
        help="Include all case scopes or only eligible scopes in decision_metrics_json",
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of worker threads for concurrent execution")
    parser.add_argument("--live-llm", action="store_true", help="Enable live LLM synthesis if API key is set")
    parser.add_argument("--cache-file", default="code/llm_cache.json", help="Path to LLM response cache")
    args = parser.parse_args()

    llm = LLMClient(cache_path=args.cache_file, live_llm=args.live_llm)

    with open(args.input, "r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    outputs: List[Dict[str, Any]]
    if args.workers > 1:
        outputs = [None] * len(requests)  # type: ignore
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut_to_idx = {
                pool.submit(_process_request, req, args.dataset_dir, llm, args.decision_metrics_scope): idx
                for idx, req in enumerate(requests)
            }
            for fut in concurrent.futures.as_completed(fut_to_idx):
                outputs[fut_to_idx[fut]] = fut.result()
    else:
        store = DataStore(args.dataset_dir)
        agent = CampaignAgent(store, llm=llm, decision_metrics_scope=args.decision_metrics_scope)
        outputs = [agent.run_case(req) for req in requests]
        store.close()

    llm.save_cache()

    results = []
    trace_path = Path(args.trace_out)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as tf:
        for req, out in zip(requests, outputs):
            res = out["row"]
            results.append(res)
            trace_rec = {
                "case_id": req["case_id"],
                "campaign_id": req["campaign_id"],
                "as_of": req["as_of"],
                "objective": req["objective"],
                "tool_calls": out["tool_trace"],
                "allocations": json.loads(res["allocations_json"]),
                "unallocated_budget_usd": res["unallocated_budget_usd"],
                "evidence_ref_count": len(json.loads(res["evidence_refs_json"])),
                "comparison_count": len(json.loads(res["comparisons_json"])),
                "creative_rec_count": len(json.loads(res["creative_recommendations_json"])),
            }
            tf.write(json.dumps(trace_rec, separators=(",", ":")) + "\n")

    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    n_req = len(requests)
    usage = llm.usage_summary()
    total_tokens = usage["total_tokens"]
    avg_tokens = (total_tokens / n_req) if n_req else 0.0
    total_cost = usage["estimated_cost_usd"]
    avg_cost = (total_cost / n_req) if n_req else 0.0

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests Processed**: {n_req}",
        f"- **Model Provider**: `{usage['provider']}`",
        f"- **Primary Model**: `{usage['model']}`",
        f"- **Total Model Calls**: {usage['total_calls']}",
        f"- **Total Input Tokens**: {usage['total_input_tokens']}",
        f"- **Total Output Tokens**: {usage['total_output_tokens']}",
        f"- **Total Tokens**: {total_tokens}",
        f"- **Average Tokens per Request**: {avg_tokens:.2f}",
        f"- **Estimated Total Cost (USD)**: ${total_cost:.4f}",
        f"- **Estimated Cost per Request (USD)**: ${avg_cost:.4f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    if usage["calls_by_model"]:
        for m, stats in usage["calls_by_model"].items():
            pin, pout = LLMClient.PRICING_PER_1M.get(m, (0.0, 0.0))
            mcost = (stats["input_tokens"] / 1_000_000.0) * pin + (stats["output_tokens"] / 1_000_000.0) * pout
            mtot = stats["input_tokens"] + stats["output_tokens"]
            lines.append(
                f"| `{stats['provider']}` | `{m}` | {stats['calls']} | {stats['input_tokens']} | {stats['output_tokens']} | {mtot} | ${mcost:.4f} |"
            )
    else:
        lines.append(
            f"| `{usage['provider']}` | `{usage['model']}` | 0 | 0 | 0 | 0 | $0.0000 |"
        )
    lines.extend([
        "",
        "> Notes: Multimodal media assets are indexed once in `code/media_index.json` (caching), and deterministic SQLite evidence retrieval + constrained optimization (`evidence-optimizer-v2`) completes all requests with zero external LLM token overhead unless `--live-llm` is enabled.",
        "",
    ])

    usage_path = Path(args.usage_report)
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Processed {n_req} requests -> {args.output}")
    print(f"Wrote usage report -> {args.usage_report}")


if __name__ == "__main__":
    main()
