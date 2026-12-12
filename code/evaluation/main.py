import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from creative_gate import check_creative_eligibility, parse_per_ad_contributions, parse_test_feasibility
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
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])
    csv_ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    inc_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

    ev_errs: List[str] = []
    rs_errs: List[str] = []
    dc_errs: List[str] = []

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
    ad_limits_map: Dict[tuple, Dict[str, Any]] = {}
    ad_limits_by_ad: Dict[str, Dict[str, Any]] = {}
    for s in scopes_list:
        dels = store.get_deliveries_for_scope(s["scope_id"], as_of)
        all_delivs.extend(dels)
        for d in dels:
            if d["delivery_id"] not in ref_ids:
                ev_errs.append(f"missing visible delivery {d['delivery_id']} in evidence_refs")
            lim = store.get_ad_limit(s["scope_id"], d["ad_id"], as_of)
            if lim:
                all_ad_limits.append(lim)
                ad_limits_map[(s["scope_id"], d["ad_id"])] = lim
                ad_limits_by_ad[d["ad_id"]] = lim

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
    # PILLAR 2: REASONING, METRIC RECOMPUTATION & COMPARISON AUDIT
    # ==========================================================
    per_ad_contribs = parse_per_ad_contributions(question, ad_limits_by_ad)
    is_block_quote = ("no partial blocks" in ql) or ("at most one complete block" in ql)
    is_full_budget_alt = ("full-budget alternatives" in ql) or (
        objective == "net_value" and "project whole qualifying outcomes" in ql
    )
    is_fixed_bundle = "the bundle overlaps both standalone buys" in ql

    # Recompute exact metrics per (ad_id, scope_id) from SQLite up to as_of
    expected_metrics: Dict[tuple, Dict[str, Any]] = {}
    for s in scopes_list:
        sid = s["scope_id"]
        dels = store.get_deliveries_for_scope(sid, as_of)
        by_ad: Dict[str, List[Dict[str, Any]]] = {}
        for d in dels:
            by_ad.setdefault(d["ad_id"], []).append(d)
        for aid, ad_dels in by_ad.items():
            tot_spend = sum(float(d["spend_usd"]) for d in ad_dels)
            tot_out = 0
            has_o = False
            sec_n = 0
            sec_d = 0
            has_s = False
            for d in ad_dels:
                o_reps = store.get_outcome_reports(d["delivery_id"], success_event, as_of)
                if o_reps and o_reps[0]["count"] is not None:
                    tot_out += int(o_reps[0]["count"])
                    has_o = True
                s_reps = store.get_secondary_reports(d["delivery_id"], sec_metric, as_of)
                if s_reps and s_reps[0]["numerator"] is not None and s_reps[0]["denominator"] is not None:
                    sec_n += int(s_reps[0]["numerator"])
                    sec_d += int(s_reps[0]["denominator"])
                    has_s = True
            exp_sec = round((sec_n / sec_d) * 100.0, 2) if (has_s and sec_d > 0) else None
            exp_prim = None
            if has_o and not (is_block_quote or is_full_budget_alt):
                ov = per_ad_contribs.get(aid, csv_ov if csv_ov is not None else 0.0)
                if objective == "cost_per_outcome" and tot_out > 0:
                    exp_prim = round(tot_spend / tot_out, 2)
                elif objective == "net_value":
                    exp_prim = round(tot_out * (ov - inc_cost) - tot_spend, 2)
                elif objective == "max_confirmed_outcomes":
                    exp_prim = tot_out
            expected_metrics[(aid, sid)] = {
                "primary": exp_prim,
                "secondary": exp_sec,
                "outcomes": tot_out if has_o else None,
            }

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
        key = (dm.get("ad_variant_id"), dm.get("scope", {}).get("scope_id"))
        exp = expected_metrics.get(key)
        if exp:
            if dm["primary"].get("status") == "confirmed" and exp["primary"] is not None:
                pv = dm["primary"].get("value")
                if pv is None or abs(float(pv) - float(exp["primary"])) > 0.01:
                    rs_errs.append(f"Primary metric drift for {key}: got {pv}, expected {exp['primary']}")
            if dm["secondary"].get("status") == "confirmed" and exp["secondary"] is not None:
                sv = dm["secondary"].get("value")
                if sv is None or abs(float(sv) - float(exp["secondary"])) > 0.01:
                    rs_errs.append(f"Secondary metric drift for {key}: got {sv}, expected {exp['secondary']}")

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
    alloc_by_pair: Dict[tuple, float] = {}

    if is_block_quote and len(allocs) > 1:
        dc_errs.append(f"Block-quote constraint violated: {len(allocs)} blocks allocated instead of <= 1")

    min_conf_m = re.search(r"at least (\d+) confirmed outcomes", ql)
    min_conf = int(min_conf_m.group(1)) if min_conf_m else 0

    for a in allocs:
        sid = a.get("scope", {}).get("scope_id")
        ad_id = a.get("ad_variant_id")
        amt = float(a.get("allocation_usd", 0))
        alloc_by_pair[(ad_id, sid)] = alloc_by_pair.get((ad_id, sid), 0.0) + amt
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
            if dm.get("secondary", {}).get("meets_limit") is not True and not is_fixed_bundle:
                dc_errs.append(f"Funded {ad_id} in {sid} without meets_limit=true")
            if min_conf > 0 and (dm.get("qualifying_outcomes") or 0) < min_conf:
                dc_errs.append(f"Funded {ad_id} below min_confirmed_outcomes ({min_conf})")

    # Optimality check for standard allocations: no unused budget when valid candidate still has headroom
    if unallocated > 0.01 and not (is_block_quote or is_full_budget_alt or is_fixed_bundle):
        for (aid, sid), dm in dm_lookup.items():
            sc = scopes.get(sid)
            if not sc or int(sc["eligible"]) != 1:
                continue
            if dm.get("primary", {}).get("status") != "confirmed":
                continue
            if dm.get("secondary", {}).get("meets_limit") is not True:
                continue
            if min_conf > 0 and (dm.get("qualifying_outcomes") or 0) < min_conf:
                continue
            if objective == "net_value" and (dm.get("primary", {}).get("value") or 0) <= 0:
                continue
            if (dm.get("qualifying_outcomes") or 0) <= 0:
                continue
            ad_lim = ad_limits_map.get((sid, aid))
            ad_obj = store.get_ad(aid)
            segs = [sg for d in store.get_deliveries_for_scope(sid, as_of) if d["ad_id"] == aid for sg in store.get_video_segments(d["delivery_id"], as_of)]
            c_ok, _ = check_creative_eligibility(ad_obj, segs, ad_lim["reason"] if ad_lim else "", question, sc)
            if not c_ok:
                continue
            sc_rem = (float(sc["max_spend_usd"]) - scope_totals.get(sid, 0.0)) if sc["max_spend_usd"] is not None else budget_usd
            ad_rem = (float(ad_lim["max_spend_usd"]) - alloc_by_pair.get((aid, sid), 0.0)) if (ad_lim and ad_lim["max_spend_usd"] is not None) else budget_usd
            if min(unallocated, sc_rem, ad_rem) > 0.01:
                dc_errs.append(f"Suboptimal allocation: ${unallocated} unallocated despite spare headroom on valid {aid} in {sid}")
                break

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
        "reason": "Evidence retrieved (cutoff-safe), SQLite metrics & comparisons verified, limits & optimality satisfied." if not all_errs else "; ".join(all_errs),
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
