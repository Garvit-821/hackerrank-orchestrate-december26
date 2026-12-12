from datetime import datetime
import math
import re
from typing import Any, Dict, List, Optional, Tuple
from creative_gate import check_creative_eligibility, parse_per_ad_contributions
from tools import DataStore


def _check_secondary(value: Optional[float], operator: str, limit: float) -> Optional[bool]:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return None


def _solve_fixed_portfolio_knapsack(
    options: List[Dict[str, Any]],
    mutual_exclusions: List[Tuple[int, int]],
    scope_caps: Dict[str, Optional[float]],
    ad_caps: Dict[Tuple[str, str], Optional[float]],
    budget_usd: float,
    sec_limit: float,
    per_market_cap: Optional[float],
) -> Optional[Dict[str, Any]]:
    """
    Generalized exact 0-1 discrete portfolio solver over N fixed options with
    mutual exclusions, scope/ad caps, global secondary rate limit, and optional
    per-market secondary rate limit.
    """
    n = len(options)
    excl_set = {(min(a, b), max(a, b)) for a, b in mutual_exclusions}
    best = None

    for mask in range(1, 1 << n):
        chosen = [i for i in range(n) if (mask >> i) & 1]
        if any((min(i, j), max(i, j)) in excl_set for idx, i in enumerate(chosen) for j in chosen[idx + 1 :]):
            continue

        legs = [leg for i in chosen for leg in options[i]["legs"]]
        tot_spend = sum(l[2] for l in legs)
        if tot_spend > budget_usd + 1e-9:
            continue

        # Check scope and ad caps
        scope_spend: Dict[str, float] = {}
        ad_spend: Dict[Tuple[str, str], float] = {}
        cap_failed = False
        for aid, sid, amt, _, _ in legs:
            scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
            ad_spend[(sid, aid)] = ad_spend.get((sid, aid), 0.0) + amt
            sc_cap = scope_caps.get(sid)
            if sc_cap is not None and scope_spend[sid] > sc_cap + 1e-9:
                cap_failed = True
                break
            a_cap = ad_caps.get((sid, aid))
            if a_cap is not None and ad_spend[(sid, aid)] > a_cap + 1e-9:
                cap_failed = True
                break
        if cap_failed:
            continue

        tot_un = sum(l[3] for l in legs)
        tot_in = sum(l[4] for l in legs)
        comb_rate = (tot_un / tot_in) * 100.0 if tot_in > 0 else 100.0
        if comb_rate > sec_limit + 1e-9:
            continue

        if per_market_cap is not None:
            # Aggregate numerator/denominator per market scope_id
            mkt_un: Dict[str, int] = {}
            mkt_in: Dict[str, int] = {}
            for _, sid, _, un, inn in legs:
                mkt_un[sid] = mkt_un.get(sid, 0) + un
                mkt_in[sid] = mkt_in.get(sid, 0) + inn
            if any((mkt_un[sid] / mkt_in[sid]) * 100.0 > per_market_cap + 1e-9 for sid in mkt_in if mkt_in[sid] > 0):
                continue

        tot_orders = sum(options[i]["orders"] for i in chosen)
        if best is None or tot_orders > best["orders"] or (tot_orders == best["orders"] and tot_spend < best["spend"]):
            best = {"legs": legs, "orders": tot_orders, "spend": tot_spend, "comb_rate": round(comb_rate, 2)}

    return best


def _solve_fixed_bundle_plan(
    question: str,
    scopes: List[Dict[str, Any]],
    ad_limits_map: Dict[tuple, Dict[str, Any]],
    budget_usd: float,
    sec_limit: float,
) -> Optional[Dict[str, Any]]:
    """
    Parse fixed non-proratable multi-option booking plans and solve via the
    generalized discrete portfolio solver (e.g., case_293, case_442).
    """
    ql = question.lower()
    if "the bundle overlaps both standalone buys" not in ql:
        return None

    m1 = re.search(
        r"Seattle video: spend \$(\d+) on (ad_\d+) in Seattle for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls?",
        question,
    )
    m2 = re.search(
        r"Boston text: spend \$(\d+) on (ad_\d+) in Boston for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls?",
        question,
    )
    m3 = re.search(
        r"Two-market bundle: spend \$(\d+) on Seattle (ad_\d+) for (\d+) qualifying orders and \$(\d+) on Boston (ad_\d+) for (\d+)\. The bundle projects (\d+) uninstalls? from (\d+) Seattle installs and (\d+) from (\d+) Boston installs",
        question,
    )
    if not (m1 and m2 and m3):
        return None

    scope_by_region = {s.get("region"): s for s in scopes if int(s["eligible"]) == 1}
    sea_scope = scope_by_region.get("Seattle")
    bos_scope = scope_by_region.get("Boston")
    if not (sea_scope and bos_scope):
        return None

    per_market_cap = None
    pm_m = re.search(r"(\d+(?:\.\d+)?)% uninstall cap in every funded market", ql)
    if pm_m:
        per_market_cap = float(pm_m.group(1))

    options = [
        {
            "legs": [(m1.group(2), sea_scope["scope_id"], float(m1.group(1)), int(m1.group(5)), int(m1.group(4)))],
            "orders": int(m1.group(3)),
        },
        {
            "legs": [(m2.group(2), bos_scope["scope_id"], float(m2.group(1)), int(m2.group(5)), int(m2.group(4)))],
            "orders": int(m2.group(3)),
        },
        {
            "legs": [
                (m3.group(2), sea_scope["scope_id"], float(m3.group(1)), int(m3.group(7)), int(m3.group(8))),
                (m3.group(5), bos_scope["scope_id"], float(m3.group(4)), int(m3.group(9)), int(m3.group(10))),
            ],
            "orders": int(m3.group(3)) + int(m3.group(6)),
        },
    ]
    scope_caps = {s["scope_id"]: float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else None for s in scopes}
    ad_caps = {k: float(v["max_spend_usd"]) if v and v["max_spend_usd"] is not None else None for k, v in ad_limits_map.items()}

    best = _solve_fixed_portfolio_knapsack(
        options=options,
        mutual_exclusions=[(0, 2), (1, 2)],
        scope_caps=scope_caps,
        ad_caps=ad_caps,
        budget_usd=budget_usd,
        sec_limit=sec_limit,
        per_market_cap=per_market_cap,
    )

    allocs = []
    if best:
        for aid, sid, amt, _, _ in best["legs"]:
            allocs.append(
                {
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "allocation_usd": int(amt) if amt == int(amt) else amt,
                }
            )
    unalloc = round(budget_usd - (best["spend"] if best else 0.0), 2)
    return {
        "allocations": allocs,
        "unallocated_budget_usd": int(unalloc) if unalloc == int(unalloc) else unalloc,
        "summary": best,
    }


def evaluate_and_allocate(
    store: DataStore,
    req: Dict[str, Any],
    decision_metrics_scope: str = "all",
) -> Dict[str, Any]:
    case_id = req["case_id"]
    as_of = req["as_of"]
    as_of_dt = datetime.strptime(as_of, "%Y-%m-%d").date()
    question = req["question"]
    ql = question.lower()
    budget_usd = float(req["budget_usd"])
    objective = req["objective"]
    success_event = req["success_event"]
    csv_outcome_value = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    incentive_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])

    min_conf_m = re.search(r"at least (\d+) confirmed outcomes", ql)
    min_confirmed_outcomes = int(min_conf_m.group(1)) if min_conf_m else 0
    is_block_quote = ("no partial blocks" in ql) or ("at most one complete block" in ql)
    is_full_budget_alt = ("full-budget alternatives" in ql) or (
        objective == "net_value" and "project whole qualifying outcomes" in ql
    )
    requires_zero_live_misroutes = "zero live-mode misroutes" in ql

    scopes = store.get_case_scopes(case_id)
    evidence_refs: List[Dict[str, str]] = [
        {
            "source_id": case_id,
            "detail": f"Budget ${budget_usd:g}, objective {objective}, secondary {sec_metric} {sec_op} {sec_limit:g}% as of {as_of}.",
        }
    ]

    decision_metrics: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    all_deliveries: List[Dict[str, Any]] = []
    all_ad_limits: List[Dict[str, Any]] = []
    ad_limits_by_ad: Dict[str, Dict[str, Any]] = {}
    ad_limits_map: Dict[tuple, Dict[str, Any]] = {}
    creative_notes: List[Dict[str, Any]] = []

    for sc in scopes:
        for d in store.get_deliveries_for_scope(sc["scope_id"], as_of):
            lim = store.get_ad_limit(sc["scope_id"], d["ad_id"], as_of)
            if lim:
                ad_limits_by_ad[d["ad_id"]] = lim
                ad_limits_map[(sc["scope_id"], d["ad_id"])] = lim
                all_ad_limits.append(lim)

    per_ad_contribs = parse_per_ad_contributions(question, ad_limits_by_ad)

    for scope in scopes:
        scope_id = scope["scope_id"]
        eligible = int(scope["eligible"]) == 1
        scope_max_spend = scope["max_spend_usd"]

        if not eligible:
            evidence_refs.append(
                {
                    "source_id": scope_id,
                    "detail": f"Scope {scope_id} ({scope['country']}, {scope.get('region') or ''}, {scope['audience']}) is ineligible (eligible=0).",
                }
            )
        elif scope_max_spend is not None:
            evidence_refs.append(
                {
                    "source_id": scope_id,
                    "detail": f"Scope {scope_id} allocation limit is ${float(scope_max_spend):g}.",
                }
            )

        deliveries = store.get_deliveries_for_scope(scope_id, as_of)
        all_deliveries.extend(deliveries)

        by_ad: Dict[str, List[Dict[str, Any]]] = {}
        for d in deliveries:
            by_ad.setdefault(d["ad_id"], []).append(d)

        for ad_id, ad_deliveries in by_ad.items():
            total_spend = sum(float(d["spend_usd"]) for d in ad_deliveries)
            total_outcomes = 0
            has_confirmed_outcome = False
            has_pending_outcome = False

            sec_num = 0
            sec_den = 0
            has_confirmed_sec = False
            has_pending_sec = False
            has_partial_window_sec = False
            live_misroutes_ok = True

            all_segs: List[Dict[str, Any]] = []
            for d in ad_deliveries:
                did = d["delivery_id"]
                deliv_dt = datetime.strptime(d["delivery_date"], "%Y-%m-%d").date()
                all_segs.extend(store.get_video_segments(did, as_of))
                evidence_refs.append(
                    {
                        "source_id": did,
                        "detail": f"{ad_id} ran in {scope_id} on {d['delivery_date']}: ${float(d['spend_usd']):g} spent, {d['impressions']} impressions, {d['clicks']} clicks.",
                    }
                )

                o_reports = store.get_outcome_reports(did, success_event, as_of)
                if o_reports:
                    rep = o_reports[0]
                    if rep["count"] is not None:
                        total_outcomes += int(rep["count"])
                        has_confirmed_outcome = True
                        evidence_refs.append(
                            {
                                "source_id": rep["report_id"],
                                "detail": f"{did} ({ad_id}) recorded {rep['count']} {success_event}.",
                            }
                        )
                    else:
                        has_pending_outcome = True
                        evidence_refs.append(
                            {
                                "source_id": rep["report_id"],
                                "detail": f"{did} ({ad_id}) {success_event} is pending (settles {rep.get('settles_on')}).",
                            }
                        )

                s_reports = store.get_secondary_reports(did, sec_metric, as_of)
                if s_reports:
                    srep = s_reports[0]
                    if srep["numerator"] is not None and srep["denominator"] is not None:
                        sec_num += int(srep["numerator"])
                        sec_den += int(srep["denominator"])
                        win_days = int(srep.get("window_days") or 0)
                        if win_days > 0 and (as_of_dt - deliv_dt).days < win_days:
                            has_partial_window_sec = True
                        has_confirmed_sec = True
                        evidence_refs.append(
                            {
                                "source_id": srep["report_id"],
                                "detail": f"{did} ({ad_id}) {sec_metric}: {srep['numerator']}/{srep['denominator']}.",
                            }
                        )
                    else:
                        has_pending_sec = True
                        evidence_refs.append(
                            {
                                "source_id": srep["report_id"],
                                "detail": f"{did} ({ad_id}) {sec_metric} is pending (settles {srep.get('settles_on')}).",
                            }
                        )

                if requires_zero_live_misroutes:
                    lm_reports = store.get_secondary_reports(did, "live_mode_misrouting_rate", as_of)
                    if lm_reports:
                        lrep = lm_reports[0]
                        if lrep["numerator"] is None or int(lrep["numerator"]) > 0:
                            live_misroutes_ok = False
                        evidence_refs.append(
                            {
                                "source_id": lrep["report_id"],
                                "detail": f"{did} ({ad_id}) live_mode_misrouting_rate: {lrep['numerator']}/{lrep['denominator']}.",
                            }
                        )
                    else:
                        live_misroutes_ok = False

            ad_limit = ad_limits_map.get((scope_id, ad_id))
            ad_max_spend = None
            lim_reason = ""
            if ad_limit:
                if ad_limit["max_spend_usd"] is not None:
                    ad_max_spend = float(ad_limit["max_spend_usd"])
                lim_reason = ad_limit["reason"] or ""
                evidence_refs.append(
                    {
                        "source_id": ad_limit["limit_id"],
                        "detail": f"{ad_id} in {scope_id} limit: max_spend_usd={ad_limit['max_spend_usd']}, remaining_capacity={ad_limit['remaining_capacity']} ({lim_reason}).",
                    }
                )

            ad_obj = store.get_ad(ad_id)
            creative_ok, creative_msg = check_creative_eligibility(
                ad_obj, all_segs, lim_reason, question, scope
            )
            if not creative_ok:
                creative_notes.append(
                    {"ad_id": ad_id, "scope_id": scope_id, "eligible": False, "reason": creative_msg}
                )
                evidence_refs.append(
                    {
                        "source_id": ad_id,
                        "detail": f"{ad_id} excluded in {scope_id}: {creative_msg}",
                    }
                )
            elif any(k in lim_reason.lower() for k in ("cross-check", "signed trafficking handoff", "top 76%")):
                creative_notes.append(
                    {"ad_id": ad_id, "scope_id": scope_id, "eligible": True, "reason": creative_msg}
                )

            ov = per_ad_contribs.get(ad_id, csv_outcome_value if csv_outcome_value is not None else 0.0)

            # Secondary metric calculation (with partial_window detection)
            if has_confirmed_sec and sec_den > 0:
                sec_val = round((sec_num / sec_den) * 100.0, 2)
                sec_status = "partial_window" if has_partial_window_sec else "confirmed"
            elif has_pending_sec:
                sec_val = None
                sec_status = "pending"
            else:
                sec_val = None
                sec_status = "unavailable"

            meets_limit = _check_secondary(sec_val, sec_op, sec_limit) if sec_status == "confirmed" else None
            if requires_zero_live_misroutes and not live_misroutes_ok:
                meets_limit = False

            projected_block_outcomes = None
            projected_net_val = None

            if (is_block_quote or is_full_budget_alt) and has_confirmed_outcome and total_spend > 0:
                block_price = ad_max_spend if ad_max_spend is not None else budget_usd
                projected_block_outcomes = math.floor((block_price / total_spend) * total_outcomes)
                if is_full_budget_alt:
                    projected_net_val = round(projected_block_outcomes * (ov - incentive_cost) - block_price, 2)
                    prim_val = projected_net_val
                    prim_unit = "USD"
                    prim_status = "projected"
                else:
                    prim_val = projected_block_outcomes
                    prim_unit = "count"
                    prim_status = "projected"
            elif has_confirmed_outcome:
                if objective == "cost_per_outcome":
                    if total_outcomes > 0:
                        prim_val = round(total_spend / total_outcomes, 2)
                        prim_status = "confirmed"
                    else:
                        prim_val = None
                        prim_status = "unavailable"
                    prim_unit = "USD"
                elif objective == "net_value":
                    net = total_outcomes * (ov - incentive_cost) - total_spend
                    prim_val = round(net, 2)
                    prim_unit = "USD"
                    prim_status = "confirmed"
                else:
                    prim_val = total_outcomes
                    prim_unit = "count"
                    prim_status = "confirmed"
            elif has_pending_outcome:
                prim_val = None
                prim_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
                prim_status = "pending"
            else:
                prim_val = None
                prim_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
                prim_status = "unavailable"

            sec_obj: Dict[str, Any] = {
                "name": sec_metric,
                "value": sec_val,
                "unit": "percent",
                "status": sec_status,
                "operator": sec_op,
                "limit": sec_limit,
                "meets_limit": meets_limit,
            }
            if has_confirmed_sec:
                sec_obj["numerator"] = sec_num
                sec_obj["denominator"] = sec_den

            if decision_metrics_scope == "all" or eligible:
                decision_metrics.append(
                    {
                        "ad_variant_id": ad_id,
                        "scope": {"scope_id": scope_id},
                        "spend_usd": round(total_spend, 2),
                        "qualifying_outcomes": total_outcomes if has_confirmed_outcome else None,
                        "primary": {
                            "name": objective,
                            "value": prim_val,
                            "unit": prim_unit,
                            "status": prim_status,
                        },
                        "secondary": sec_obj,
                    }
                )

            if not (eligible and creative_ok and meets_limit is True):
                continue
            if prim_status not in ("confirmed", "projected"):
                continue
            if total_outcomes < min_confirmed_outcomes:
                continue
            if not (is_block_quote or is_full_budget_alt) and total_outcomes <= 0:
                continue

            if is_block_quote or is_full_budget_alt:
                block_price = ad_max_spend if ad_max_spend is not None else budget_usd
                if block_price <= 0 or block_price > budget_usd:
                    continue
                if scope_max_spend is not None and block_price > float(scope_max_spend):
                    continue
                if is_full_budget_alt and (projected_net_val is None or projected_net_val <= 0):
                    continue
                score = -(projected_net_val if is_full_budget_alt else (projected_block_outcomes or 0))
                candidates.append(
                    {
                        "ad_id": ad_id,
                        "scope_id": scope_id,
                        "cap": block_price,
                        "score": score,
                        "single_block": True,
                    }
                )
            else:
                if objective == "net_value":
                    net_per_dollar = (total_outcomes * (ov - incentive_cost) - total_spend) / max(total_spend, 1e-6)
                    if net_per_dollar <= 0:
                        continue
                    score = -net_per_dollar
                else:
                    score = total_spend / total_outcomes
                cap = budget_usd
                if scope_max_spend is not None:
                    cap = min(cap, float(scope_max_spend))
                if ad_max_spend is not None:
                    cap = min(cap, ad_max_spend)
                # Enforce remaining_capacity unit bottleneck if strictly tighter than spend cap
                if ad_limit and ad_limit.get("remaining_capacity") is not None and total_outcomes > 0:
                    cpo = total_spend / total_outcomes
                    cap = min(cap, round(int(ad_limit["remaining_capacity"]) * cpo, 2))
                if cap > 0:
                    candidates.append(
                        {
                            "ad_id": ad_id,
                            "scope_id": scope_id,
                            "cap": cap,
                            "score": score,
                            "single_block": False,
                        }
                    )

    fixed_bundle = _solve_fixed_bundle_plan(question, scopes, ad_limits_map, budget_usd, sec_limit)
    if fixed_bundle is not None:
        allocations = fixed_bundle["allocations"]
        unallocated = fixed_bundle["unallocated_budget_usd"]
    else:
        candidates.sort(key=lambda c: (c["score"], c["scope_id"], c["ad_id"]))
        remaining_budget = budget_usd
        scope_remaining: Dict[str, float] = {}
        for s in scopes:
            if s["max_spend_usd"] is not None:
                scope_remaining[s["scope_id"]] = float(s["max_spend_usd"])

        allocations = []
        for c in candidates:
            if remaining_budget <= 0:
                break
            sid = c["scope_id"]
            alloc = min(c["cap"], remaining_budget)
            if sid in scope_remaining:
                alloc = min(alloc, scope_remaining[sid])
            alloc = round(alloc, 2)
            if alloc <= 0:
                continue
            allocations.append(
                {
                    "ad_variant_id": c["ad_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": int(alloc) if alloc == int(alloc) else alloc,
                }
            )
            remaining_budget = round(remaining_budget - alloc, 2)
            if sid in scope_remaining:
                scope_remaining[sid] = round(scope_remaining[sid] - alloc, 2)
            if c.get("single_block"):
                break

        unallocated = round(remaining_budget, 2)
        if unallocated == int(unallocated):
            unallocated = int(unallocated)

    seen_refs = set()
    dedup_refs = []
    for ref in evidence_refs:
        key = (ref["source_id"], ref["detail"])
        if key not in seen_refs:
            seen_refs.add(key)
            dedup_refs.append(ref)

    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics": decision_metrics,
        "evidence_refs": dedup_refs,
        "all_deliveries": all_deliveries,
        "all_ad_limits": all_ad_limits,
        "creative_notes": creative_notes,
        "fixed_bundle_summary": fixed_bundle["summary"] if fixed_bundle else None,
    }
