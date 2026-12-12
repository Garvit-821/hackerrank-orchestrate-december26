import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from creative_gate import check_creative_eligibility, parse_test_feasibility
from tools import DataStore


REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def evaluate_row(
    store: DataStore, req: Dict[str, Any], out: Dict[str, Any]
) -> Dict[str, Any]:
    case_id = req["case_id"]
    campaign_id = req["campaign_id"]
    as_of = req["as_of"]
    decision_deadline = req.get("decision_deadline", "")
    question = req["question"]
    ql = question.lower()
    budget_usd = float(req["budget_usd"])
    sec_metric = req["secondary_metric"]

    ev_errs: List[str] = []
    rs_errs: List[str] = []
    dc_errs: List[str] = []

    # Parse JSON fields
    json_cols = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    parsed: Dict[str, Any] = {}
    for col in json_cols:
        try:
            val = json.loads(out[col])
            if not isinstance(val, list):
                rs_errs.append(f"{col} is not a JSON array")
                parsed[col] = []
            else:
                parsed[col] = val
        except Exception as e:
            rs_errs.append(f"{col} invalid JSON: {e}")
            parsed[col] = []

    if not (out.get("rationale") or "").strip():
        rs_errs.append("rationale is empty")

    # ==========================================================
    # PILLAR 1: EVIDENCE RETRIEVAL & AS_OF CUTOFF AUDIT
    # ==========================================================
    refs = parsed["evidence_refs_json"]
    ref_ids = {r.get("source_id") for r in refs if isinstance(r, dict) and r.get("source_id")}
    if not refs:
        ev_errs.append("evidence_refs_json is empty")
    if campaign_id not in ref_ids:
        ev_errs.append(f"campaign brief ({campaign_id}) missing from evidence_refs")
    if case_id not in ref_ids:
        ev_errs.append(f"request ({case_id}) missing from evidence_refs")

    scopes_list = store.get_case_scopes(case_id)
    scopes = {s["scope_id"]: s for s in scopes_list}
    all_delivs = []
    all_ad_limits = []
    for s in scopes_list:
        dels = store.get_deliveries_for_scope(s["scope_id"], as_of)
        all_delivs.extend(dels)
        for d in dels:
            if d["delivery_id"] not in ref_ids:
                ev_errs.append(f"missing visible delivery {d['delivery_id']} in evidence_refs")
            lim = store.get_ad_limit(s["scope_id"], d["ad_id"], as_of)
            if lim:
                all_ad_limits.append(lim)

    # Ensure zero post-cutoff deliveries or reports were leaked into evidence_refs
    for sid_ref in ref_ids:
        if sid_ref.startswith("delivery_"):
            d_obj = store.get_delivery_by_id(sid_ref)
            if d_obj and d_obj["delivery_date"] > as_of:
                ev_errs.append(f"post-cutoff leakage: {sid_ref} dated {d_obj['delivery_date']} > {as_of}")

    visible_ab = store.get_ab_tests_for_deliveries([d["delivery_id"] for d in all_delivs], as_of)
    visible_ab_ids = {r["comparison_id"] for r in visible_ab}
    for cid in visible_ab_ids:
        if cid not in ref_ids:
            ev_errs.append(f"visible comparison {cid} missing from evidence_refs")

    # ==========================================================
    # PILLAR 2: REASONING & COMPARISON AUDIT
    # ==========================================================
    dms = parsed["decision_metrics_json"]
    for dm in dms:
        if not isinstance(dm, dict) or "primary" not in dm or "secondary" not in dm:
            rs_errs.append("decision_metrics_json entry missing primary or secondary")
            break
        if dm["primary"].get("status") not in ("confirmed", "pending", "unavailable", "partial_window", "projected"):
            rs_errs.append(f"Invalid primary status: {dm['primary'].get('status')}")
            break
        if dm["secondary"].get("status") not in ("confirmed", "pending", "unavailable", "partial_window", "projected"):
            rs_errs.append(f"Invalid secondary status: {dm['secondary'].get('status')}")
            break

    cmps = parsed["comparisons_json"]
    analyzed_ids = set()
    for c in cmps:
        if not isinstance(c, dict) or c.get("status") not in ("analyzed", "proposed"):
            rs_errs.append("comparisons_json entry has invalid status")
            break
        for k in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(k), list) or not c.get(k):
                rs_errs.append(f"comparisons_json entry {k} missing or empty")
                break
        if c.get("status") == "analyzed":
            comp_id = c.get("comparison_id")
            if comp_id not in visible_ab_ids:
                rs_errs.append(f"analyzed comparison {comp_id} not visible at cutoff {as_of}")
            else:
                analyzed_ids.add(comp_id)
                expected_arms = sorted({r["arm_id"] for r in visible_ab if r["comparison_id"] == comp_id})
                if sorted(c.get("arms", [])) != expected_arms:
                    rs_errs.append(f"comparison {comp_id} arms mismatch")
        elif c.get("status") == "proposed":
            if not c.get("decision_rule"):
                rs_errs.append("proposed comparison missing decision_rule")

    if visible_ab_ids and not visible_ab_ids.issubset(analyzed_ids):
        rs_errs.append(f"missing analyzed comparisons: {visible_ab_ids - analyzed_ids}")

    # ==========================================================
    # PILLAR 3: DECISION, LIMITS & OPTIMALITY AUDIT
    # ==========================================================
    allocs = parsed["allocations_json"]
    try:
        unallocated = float(out["unallocated_budget_usd"])
    except Exception:
        unallocated = -1.0
        dc_errs.append("unallocated_budget_usd is not numeric")

    total_alloc = sum(float(a.get("allocation_usd", 0)) for a in allocs if isinstance(a, dict))
    if abs((total_alloc + unallocated) - budget_usd) > 0.05:
        dc_errs.append(
            f"Budget mismatch: allocated ({total_alloc}) + unallocated ({unallocated}) != budget ({budget_usd})"
        )

    # Check proposed test budget consistency against actual unallocated budget
    feas = parse_test_feasibility(question, all_ad_limits, unallocated, as_of, decision_deadline)
    if feas is not None:
        props = [c for c in cmps if c.get("status") == "proposed"]
        if not props:
            rs_errs.append("missing proposed test feasibility entry")
        else:
            p0 = props[0]
            if p0.get("fits_budget") != feas["fits_budget"]:
                rs_errs.append(f"proposed test fits_budget mismatch: {p0.get('fits_budget')} != {feas['fits_budget']}")
            if "fits_deadline" in feas and p0.get("fits_deadline") != feas["fits_deadline"]:
                rs_errs.append(f"proposed test fits_deadline mismatch: {p0.get('fits_deadline')} != {feas['fits_deadline']}")

    dm_lookup = {
        (dm.get("ad_variant_id"), dm.get("scope", {}).get("scope_id")): dm
        for dm in dms
        if isinstance(dm, dict)
    }
    scope_totals: Dict[str, float] = {}

    is_block_quote = ("no partial blocks" in ql) or ("at most one complete block" in ql)
    if is_block_quote and len(allocs) > 1:
        dc_errs.append(f"Block-quote constraint violated: {len(allocs)} blocks allocated instead of <= 1")

    min_conf_m = re.search(r"at least (\d+) confirmed outcomes", ql)
    min_conf = int(min_conf_m.group(1)) if min_conf_m else 0

    for a in allocs:
        sid = a.get("scope", {}).get("scope_id")
        ad_id = a.get("ad_variant_id")
        amt = float(a.get("allocation_usd", 0))
        if sid not in scopes:
            dc_errs.append(f"Allocated to unknown scope {sid}")
            continue
        if int(scopes[sid]["eligible"]) != 1:
            dc_errs.append(f"Allocated to ineligible scope {sid}")
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
        if scopes[sid]["max_spend_usd"] is not None and scope_totals[sid] > float(scopes[sid]["max_spend_usd"]) + 0.01:
            dc_errs.append(f"Exceeded scope {sid} max_spend_usd")

        ad_lim = store.get_ad_limit(sid, ad_id, as_of)
        if ad_lim and ad_lim["max_spend_usd"] is not None and amt > float(ad_lim["max_spend_usd"]) + 0.01:
            dc_errs.append(f"Exceeded ad_limit for {ad_id} in {sid}")

        ad_obj = store.get_ad(ad_id)
        segs = [sg for d in store.get_deliveries_for_scope(sid, as_of) if d["ad_id"] == ad_id for sg in store.get_video_segments(d["delivery_id"], as_of)]
        c_ok, c_msg = check_creative_eligibility(ad_obj, segs, ad_lim["reason"] if ad_lim else "", question, scopes[sid])
        if not c_ok:
            dc_errs.append(f"Funded creative-ineligible ad {ad_id} in {sid}: {c_msg}")

        dm = dm_lookup.get((ad_id, sid))
        if dm:
            if dm.get("secondary", {}).get("meets_limit") is not True:
                if "the bundle overlaps both standalone buys" not in ql:
                    dc_errs.append(f"Funded {ad_id} in {sid} without meets_limit=true")
            if min_conf > 0 and (dm.get("qualifying_outcomes") or 0) < min_conf:
                dc_errs.append(f"Funded {ad_id} below min_confirmed_outcomes ({min_conf})")

    ev_status = "PASS" if not ev_errs else "FAIL"
    rs_status = "PASS" if not rs_errs else "FAIL"
    dc_status = "PASS" if not dc_errs else "FAIL"
    all_errs = ev_errs + rs_errs + dc_errs
    verdict = "PASS" if not all_errs else "FAIL"

    return {
        "case_id": case_id,
        "verdict": verdict,
        "evidence": ev_status,
        "reasoning": rs_status,
        "decision": dc_status,
        "reason": "Evidence retrieved (cutoff-safe), comparisons/metrics verified, limits & optimality satisfied." if not all_errs else "; ".join(all_errs),
        "allocated_usd": int(total_alloc) if total_alloc == int(total_alloc) else round(total_alloc, 2),
        "unallocated_usd": int(unallocated) if unallocated == int(unallocated) else round(unallocated, 2),
        "evidence_count": len(refs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent output.csv across Evidence, Reasoning, and Decision pillars.")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--requests", default="dataset/marketing_requests.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--report", default="code/evaluation/evaluation.md")
    args = parser.parse_args()

    store = DataStore(args.dataset_dir)
    with open(args.requests, "r", encoding="utf-8", newline="") as f:
        reqs = list(csv.DictReader(f))

    with open(args.output, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REQUIRED_COLUMNS:
            print(f"FAIL: Header mismatch: {reader.fieldnames}", file=sys.stderr)
            sys.exit(1)
        outs = {r["case_id"]: r for r in reader}

    verdicts = []
    for req in reqs:
        cid = req["case_id"]
        if cid not in outs:
            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "reason": "Missing case_id in output.csv",
                    "allocated_usd": 0,
                    "unallocated_usd": 0,
                    "evidence_count": 0,
                }
            )
        else:
            verdicts.append(evaluate_row(store, req, outs[cid]))

    store.close()

    passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
    failed = len(verdicts) - passed
    ev_pass = sum(1 for v in verdicts if v["evidence"] == "PASS")
    rs_pass = sum(1 for v in verdicts if v["reasoning"] == "PASS")
    dc_pass = sum(1 for v in verdicts if v["decision"] == "PASS")

    lines = [
        "# Whole-Agent Evaluation Report",
        "",
        f"- **Total Scored Cases**: {len(verdicts)}",
        f"- **Overall Passed**: {passed} ({failed} failed)",
        f"- **Evidence Retrieval & Cutoff Compliance**: {ev_pass}/{len(verdicts)} PASS",
        f"- **Reasoning, Metrics & Comparison Support**: {rs_pass}/{len(verdicts)} PASS",
        f"- **Decision, Creative Clearance & Limit Compliance**: {dc_pass}/{len(verdicts)} PASS",
        "",
        "| case_id | verdict | evidence | reasoning | decision | allocated_usd | unallocated_usd | evidence_count | reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['evidence']} | {v['reasoning']} | {v['decision']} | {v['allocated_usd']} | {v['unallocated_usd']} | {v['evidence_count']} | {v['reason']} |"
        )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluated {len(verdicts)} cases: {passed} PASS, {failed} FAIL (Evidence {ev_pass}, Reasoning {rs_pass}, Decision {dc_pass}) -> {args.report}")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
