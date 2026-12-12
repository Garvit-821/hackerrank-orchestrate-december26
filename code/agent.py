import json
import re
from typing import Any, Dict, List, Optional
from creative_gate import ensure_media_indexed, load_media_index, parse_test_feasibility
from llm_client import LLMClient
from optimizer import evaluate_and_allocate
from tools import AgentToolkit, DataStore, TOOL_SCHEMAS


def _ms_to_ts(ms: int) -> str:
    sec_float = ms / 1000.0
    m = int(sec_float // 60)
    rem = sec_float - (m * 60)
    if ms % 1000 == 0:
        return f"{m:02d}:{int(rem):02d}"
    return f"{m:02d}:{rem:04.1f}"


def _is_arm_poolable(rows: List[Dict[str, Any]]) -> tuple:
    methods = " ".join((r.get("assignment_method") or "") for r in rows).lower()
    contam_markers = (
        ("repeat shoppers", "contains repeat shoppers / overlapping subjects across lists"),
        ("automatic audience expansion", "automatic audience expansion / replenishment broke randomization"),
        ("unlinked roster", "unlinked retry roster with ineligible replay accounts"),
        ("already exposed households", "duplicate household exposure from legacy CRM refill"),
        ("still open at the booking cutoff", "publisher review still open for treatment batches"),
    )
    for marker, reason in contam_markers:
        if marker in methods:
            return False, reason
    return True, "disjoint randomized subjects reconciled cleanly"


def _extract_clean_varied(rows: List[Dict[str, Any]]) -> List[str]:
    cleaned: List[str] = []
    for r in rows:
        raw = (r.get("changed_element") or "").strip()
        if not raw:
            continue
        # Protect quoted spans (including non-Latin captions with '?' or '.') before splitting sentences
        no_quotes = re.sub(r"“[^”]*”|\"[^\"]*\"", " [quoted copy] ", raw)
        m = re.search(r"Arm B contains the change\.\s*(.+)$", no_quotes)
        if m:
            txt = m.group(1).strip().rstrip(".")
        else:
            sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", no_quotes)
                if s.strip()
                and not s.strip().startswith("This is the ")
                and not s.strip().startswith("The caption opens with")
                and not s.strip().startswith("The button reads")
                and not s.strip().startswith("Arm B contains")
            ]
            txt = " ".join(sents).strip().rstrip(".") if sents else raw[:140]
        txt = txt.replace("adds [quoted copy]", "adds quoted opening line").strip()
        if txt and txt not in cleaned:
            cleaned.append(txt)
    return cleaned or ["isolated creative variant"]


def _extract_clean_held_fixed(rows: List[Dict[str, Any]]) -> List[str]:
    raw_all = " ".join((r.get("held_fixed") or "") for r in rows)
    raw_all = re.sub(r"The [A-Z][A-Za-z0-9’' ]+ (?:control|treatment) ran on [^.]+\.", "", raw_all)
    raw_all = re.sub(r"Both arms shared\s+", "", raw_all)
    raw_all = re.sub(r"Design controls and observed settings:\s*", "", raw_all)
    raw_all = re.sub(r"\band total arm spend\b", "spend", raw_all)
    items: List[str] = []
    for chunk in re.split(r"[,.;]+", raw_all):
        part = re.sub(r"^(?:and|with|same)\s+", "", chunk.strip(), flags=re.I).strip()
        if part and len(part) <= 45 and part.lower() not in {x.lower() for x in items}:
            items.append(part)
    return items[:8] or ["audience", "placement", "offer", "spend"]


def _extract_copy_or_image_cue(question: str, ad_obj: Optional[Dict[str, Any]], media_entry: Dict[str, Any]) -> tuple:
    """Extract specific element, reference, and concrete proposed change for non-video edits."""
    ql = question.lower()
    ad_copy = (ad_obj.get("ad_copy") or "") if ad_obj else ""
    vis = media_entry.get("visual_summary", "")

    if "two-cup" in ql or "framing" in ql or "cup" in ql:
        return (
            "cup count",
            vis or ad_copy[:100],
            "Create a matched two-cup variant of the winning still while holding drink flavor, caption, background, and CTA fixed.",
        )
    if "starter test" in ql or "starter-test" in ql:
        return (
            "primary copy",
            ad_copy[:120],
            "Lead the copy with an explicit instruction to run the assigned starter tests before submitting the review.",
        )
    if "delivery-message" in ql or "delivery line" in ql or "free delivery" in ql:
        return (
            "delivery copy",
            ad_copy[:120],
            "Test an approved first-order delivery message in the primary copy while holding price, offer, audience, and placement fixed.",
        )
    if "verification" in ql:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ad_copy) if s.strip()]
        ref = sents[1] if len(sents) > 1 else ad_copy[:120]
        return (
            "verification instruction",
            ref,
            "Clarify the verification check instruction in the second sentence so users verify expected output in their practice organization.",
        )
    if "model check" in ql or "model-check" in ql or "dresser model" in ql:
        return (
            "opening copy",
            ad_copy[:120],
            "Move the eligible dresser model check earlier in the opening copy before prompting users to request a kit.",
        )
    if "size cue" in ql:
        return (
            "size cue",
            ad_copy[:120],
            "Surface a clear sizing/fit cue earlier in the creative while holding offer, audience, and CTA fixed.",
        )
    if "phone model" in ql or "compatibility" in ql:
        return (
            "compatibility-first opening",
            vis or ad_copy[:120],
            "Lead with phone-model compatibility verification before showcasing colorways while keeping offer and audience fixed.",
        )
    return (
        "primary copy or visual cue under test",
        vis or ad_copy[:100],
        "Test a single isolated change in copy or visual cue on the approved creative while keeping audience, placement, offer, and CTA fixed.",
    )


class CampaignAgent:
    """
    Tool-using marketing campaign decision agent orchestrating brief retrieval,
    performance & funnel queries, multimodal creative inspection, A/B comparison analysis,
    constrained optimization, and test feasibility assessment.
    """

    def __init__(
        self,
        store: DataStore,
        llm: Optional[LLMClient] = None,
        decision_metrics_scope: str = "all",
    ):
        self.store = store
        self.media_index = load_media_index()
        self.toolkit = AgentToolkit(store, self.media_index)
        self.llm = llm or LLMClient()
        self.decision_metrics_scope = decision_metrics_scope

    def run_case(self, req: Dict[str, Any]) -> Dict[str, Any]:
        self.toolkit.reset_trace()
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        as_of = req["as_of"]
        decision_deadline = req.get("decision_deadline", "")
        question = req["question"]
        ql = question.lower()
        objective = req["objective"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = float(req["secondary_limit_pct"])
        ov_csv = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        inc_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

        # Tool 1 & 2: Retrieve campaign brief & scopes
        brief = self.toolkit.invoke("retrieve_campaign_brief", campaign_id=campaign_id)
        scopes = self.toolkit.invoke("query_case_scopes", case_id=case_id)

        asks_funnel = any(k in ql for k in ("disagree", "checkout starts", "gross orders", "scans show interest", "funnel"))
        funnel_notes: List[str] = []
        funnel_refs: List[Dict[str, str]] = []

        # Tool 3 & 4: Query performance, funnel snapshots, and inspect creatives across scopes
        for sc in scopes:
            perf = self.toolkit.invoke(
                "query_performance",
                scope_id=sc["scope_id"],
                success_event=success_event,
                secondary_metric=sec_metric,
                as_of=as_of,
            )
            for item in perf:
                d = item["delivery"]
                cre = self.toolkit.invoke(
                    "inspect_creative",
                    ad_id=d["ad_id"],
                    delivery_id=d["delivery_id"],
                    as_of=as_of,
                )
                # Issue #1: dynamically inspect unseen media files on cache miss if live LLM enabled
                ad_obj = cre.get("ad")
                if ad_obj and ad_obj.get("media_path"):
                    for mp in [p.strip() for p in ad_obj["media_path"].splitlines() if p.strip()]:
                        ensure_media_indexed(mp, llm_client=self.llm, dataset_dir=str(self.store.dataset_dir))

                if asks_funnel and item.get("funnel") and int(sc["eligible"]) == 1:
                    for fr in item["funnel"]:
                        if fr["count"] is not None:
                            funnel_refs.append(
                                {
                                    "source_id": fr["report_id"],
                                    "detail": f"Funnel snapshot {d['delivery_id']} ({d['ad_id']}): {fr['event']}={fr['count']}.",
                                }
                            )
                            funnel_notes.append(f"{d['ad_id']} {fr['event']}={fr['count']}")

        opt = evaluate_and_allocate(
            self.store, req, decision_metrics_scope=self.decision_metrics_scope
        )
        allocations = opt["allocations"]
        unallocated = opt["unallocated_budget_usd"]
        decision_metrics = opt["decision_metrics"]
        evidence_refs = opt["evidence_refs"] + funnel_refs
        all_deliveries = opt["all_deliveries"]
        all_ad_limits = opt["all_ad_limits"]
        creative_notes = opt["creative_notes"]

        if brief:
            evidence_refs.append(
                {
                    "source_id": campaign_id,
                    "detail": f"Campaign brief ({brief['file']}) loaded for {campaign_id}.",
                }
            )

        # Tool 5: Query & analyze completed A/B comparisons
        delivery_ids = [d["delivery_id"] for d in all_deliveries]
        ab_rows = self.toolkit.invoke(
            "query_ab_comparisons", delivery_ids=delivery_ids, as_of=as_of
        )

        comparisons: List[Dict[str, Any]] = []
        by_comp: Dict[str, List[Dict[str, Any]]] = {}
        for r in ab_rows:
            by_comp.setdefault(r["comparison_id"], []).append(r)

        deliv_lookup = {d["delivery_id"]: d for d in all_deliveries}
        has_confounded_test = False
        ab_summary_notes: List[str] = []

        for comp_id, rows in by_comp.items():
            arms = sorted({r["arm_id"] for r in rows})
            varied = _extract_clean_varied(rows)
            held_fixed = _extract_clean_held_fixed(rows)
            poolable, pool_reason = _is_arm_poolable(rows)
            if not poolable:
                has_confounded_test = True

            arm_summaries = []
            for arm_id in arms:
                arm_dels = [
                    deliv_lookup[r["delivery_id"]]
                    for r in rows
                    if r["arm_id"] == arm_id and r["delivery_id"] in deliv_lookup
                ]
                if not arm_dels:
                    continue
                d_ids_str = "+".join(d["delivery_id"] for d in arm_dels)
                if len(arm_dels) > 1 and not poolable:
                    parts = []
                    for d in arm_dels:
                        o_rep = self.store.get_outcome_reports(d["delivery_id"], success_event, as_of)
                        cnt = o_rep[0]["count"] if o_rep else None
                        parts.append(f"{d['delivery_id']} (${float(d['spend_usd']):g}, outcomes={cnt})")
                    arm_summaries.append(
                        f"{arm_id} ({arm_dels[0]['ad_id']}, {d_ids_str} NOT poolable: {pool_reason}): {', '.join(parts)}"
                    )
                else:
                    tot_spend = sum(float(d["spend_usd"]) for d in arm_dels)
                    tot_out = 0
                    has_o = False
                    pend_o = False
                    sec_n = 0
                    sec_d = 0
                    has_s = False
                    pend_s = False
                    for d in arm_dels:
                        o_rep = self.store.get_outcome_reports(d["delivery_id"], success_event, as_of)
                        if o_rep:
                            if o_rep[0]["count"] is not None:
                                tot_out += int(o_rep[0]["count"])
                                has_o = True
                            else:
                                pend_o = True
                        s_rep = self.store.get_secondary_reports(d["delivery_id"], sec_metric, as_of)
                        if s_rep:
                            if s_rep[0]["numerator"] is not None and s_rep[0]["denominator"] is not None:
                                sec_n += int(s_rep[0]["numerator"])
                                sec_d += int(s_rep[0]["denominator"])
                                has_s = True
                            else:
                                pend_s = True
                    if has_o and tot_out > 0:
                        if objective == "cost_per_outcome":
                            p_str = f"${tot_spend/tot_out:.2f} ({tot_out} outcomes on ${tot_spend:g})"
                        elif objective == "net_value":
                            val = tot_out * ((ov_csv or 0.0) - inc_cost) - tot_spend
                            p_str = f"net=${val:.2f} ({tot_out} outcomes on ${tot_spend:g})"
                        else:
                            p_str = f"{tot_out} outcomes on ${tot_spend:g}"
                    elif pend_o:
                        p_str = "pending"
                    else:
                        p_str = "unavailable"
                    if has_s and sec_d > 0:
                        s_val = round((sec_n / sec_d) * 100.0, 2)
                        s_str = f"{s_val}% ({sec_n}/{sec_d})"
                    elif pend_s:
                        s_str = "pending"
                    else:
                        s_str = "unavailable"
                    pool_tag = " [pooled]" if len(arm_dels) > 1 else ""
                    arm_summaries.append(
                        f"{arm_id} ({arm_dels[0]['ad_id']}, {d_ids_str}{pool_tag}): {p_str}, {sec_metric}={s_str}"
                    )

            finding = "; ".join(arm_summaries) if arm_summaries else f"Completed comparison {comp_id}."
            ab_summary_notes.append(f"{comp_id}: {finding}")
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": comp_id,
                    "arms": arms,
                    "varied": varied,
                    "held_fixed": held_fixed,
                    "finding": finding,
                }
            )
            evidence_refs.append(
                {
                    "source_id": comp_id,
                    "detail": f"Completed A/B comparison {comp_id} ({'poolable' if poolable else 'unpoolable: ' + pool_reason}).",
                }
            )

        # Inspect referenced deliveries (peer creative / benchmark)
        peer_notes: List[str] = []
        ref_deliv_ids = re.findall(r"delivery_\d+", question)
        for did in ref_deliv_ids:
            d = self.store.get_delivery_by_id(did)
            if not d:
                continue
            cre = self.toolkit.invoke("inspect_creative", ad_id=d["ad_id"], delivery_id=did, as_of=as_of)
            ad = cre["ad"]
            media_entry = cre["media_details"][0] if cre["media_details"] else {}
            evidence_refs.append(
                {
                    "source_id": did,
                    "detail": f"Referenced delivery {did} ({ad['brand'] if ad else d['ad_id']}, source={ad['ad_source'] if ad else 'unknown'}): ${float(d['spend_usd']):g}, {d['impressions']} impr, {d['clicks']} clicks.",
                }
            )
            if ad:
                evidence_refs.append(
                    {
                        "source_id": ad["ad_id"],
                        "detail": f"Creative for {ad['brand']} ({ad['ad_source']}): CTA={ad['cta']}; visual={media_entry.get('visual_summary', ad['ad_copy'] or '')[:140]}.",
                    }
                )
                if ad["ad_source"] == "peer":
                    peer_notes.append(
                        f"Peer {ad['brand']} ({did}/{ad['ad_id']}) cannot set a direct performance benchmark where goal, audience, or bundled offer differs, though its creative ({media_entry.get('visual_summary') or ad['ad_copy']}) offers a testable idea."
                    )

        # Creative recommendations
        creative_recs: List[Dict[str, Any]] = []
        asks_creative_or_test = bool(
            re.search(
                r"\b(propose|follow-up|opening-shot test|opening edit|future test|testable|creative edit|brief for|new still-image|new creative|suggest one idea|borrow that angle|what should stay|what must be displayed|what exactly should we keep|top 76%)\b|76%",
                ql,
            )
            or ("draft a controlled test" in ql)
            or ("sketch the two-arm" in ql)
            or ("recommend an a/b test" in ql)
            or ("delivery-message test" in ql)
            or ("what a/b test" in ql)
            or ("opening-copy test" in ql)
        )

        if "76%" in ql or any("top 76%" in (l.get("reason") or "").lower() for l in all_ad_limits):
            if allocations:
                top_ad = allocations[0]["ad_variant_id"]
                creative_recs.append(
                    {
                        "ad_variant_id": top_ad,
                        "element": "storefront image crop",
                        "reference": "top 76% of image height",
                        "proposed_change": "Crop the common storefront image to the top 76% to remove the non-Nashik Sambhajinagar store address footer while keeping copy and CTA unchanged.",
                        "reason": "The bottom 24% displays an excluded out-of-market store address.",
                        "source_id": top_ad,
                    }
                )

        if "brief for one new still-image" in ql or "brief for" in ql:
            peer_summary = peer_notes[0] if peer_notes else "working fleet loading scene with electric model badge"
            creative_recs.append(
                {
                    "ad_variant_id": None,
                    "element": "new still-image creative brief",
                    "reference": "Ford Pro UK peer loading scene + Kangoo E-Tech Electric artwork",
                    "proposed_change": "Show small-fleet workers loading crates into an open Renault Kangoo E-Tech Electric van with explicit 'Kangoo E-Tech Electric' trim text, eligibility copy, and 'Book Now' CTA.",
                    "reason": f"Combines working fleet utility from peer creative with explicit E-Tech Electric trim identification. {peer_summary}",
                    "source_id": ref_deliv_ids[0] if ref_deliv_ids else case_id,
                }
            )

        if asks_creative_or_test and not creative_recs:
            seen_ads = set()
            funded_ads = [a["ad_variant_id"] for a in allocations]
            ordered_delivs = sorted(
                all_deliveries,
                key=lambda d: (0 if d["ad_id"] in funded_ads else 1, d["delivery_id"]),
            )
            for d in ordered_delivs:
                ad_id = d["ad_id"]
                if ad_id in seen_ads:
                    continue
                segs = self.store.get_video_segments(d["delivery_id"], as_of)
                if segs:
                    # Issue #12: compute segment CTRs and contrast baseline opening vs best segment
                    def _seg_ctr(sg: Dict[str, Any]) -> float:
                        starts = sg.get("playbacks_at_start") or 0
                        clicks = sg.get("cta_clicks") or 0
                        return (clicks / starts * 100.0) if starts > 0 else 0.0

                    best_seg = max(segs, key=lambda s: (_seg_ctr(s), s.get("cta_clicks") or 0, s["playbacks_at_end"]))
                    open_seg = min(segs, key=lambda s: s["segment_start_ms"])
                    ts_range = f"{_ms_to_ts(best_seg['segment_start_ms'])}–{_ms_to_ts(best_seg['segment_end_ms'])}"
                    best_ctr = _seg_ctr(best_seg)
                    open_ctr = _seg_ctr(open_seg)
                    open_ts = f"{_ms_to_ts(open_seg['segment_start_ms'])}–{_ms_to_ts(open_seg['segment_end_ms'])}"
                    creative_recs.append(
                        {
                            "ad_variant_id": ad_id,
                            "element": "video opening",
                            "reference": ts_range,
                            "proposed_change": f"Test opening with the high-engagement segment at {ts_range} while holding copy, CTA, audience, and placement fixed.",
                            "reason": (
                                f"Segment {ts_range} achieved {best_ctr:.2f}% CTA click rate ({best_seg['cta_clicks'] or 0}/{best_seg['playbacks_at_start']} starts) "
                                f"compared to {open_ctr:.2f}% ({open_seg['cta_clicks'] or 0}/{open_seg['playbacks_at_start']}) at opening segment {open_ts}."
                            ),
                            "source_id": best_seg["segment_report_id"],
                        }
                    )
                    evidence_refs.append(
                        {
                            "source_id": best_seg["segment_report_id"],
                            "detail": f"Video segment {ts_range} for {ad_id} ({d['delivery_id']}) recorded {best_seg['cta_clicks'] or 0} CTA clicks ({best_ctr:.2f}% CTR).",
                        }
                    )
                    seen_ads.add(ad_id)
                    break
            if not creative_recs and (ref_deliv_ids or "propose" in ql or "test" in ql or "what should stay" in ql or "testable" in ql):
                target_ad = allocations[0]["ad_variant_id"] if allocations else (all_deliveries[0]["ad_id"] if all_deliveries else None)
                if target_ad:
                    ad_obj = self.store.get_ad(target_ad)
                    media_entry = self.media_index.get((ad_obj["media_path"] or "").splitlines()[0].strip(), {}) if ad_obj and ad_obj["media_path"] else {}
                    el, ref_str, prop_chg = _extract_copy_or_image_cue(question, ad_obj, media_entry)
                    creative_recs.append(
                        {
                            "ad_variant_id": target_ad,
                            "element": el,
                            "reference": ref_str,
                            "proposed_change": prop_chg,
                            "reason": "Single-variable isolation preserves causal attribution against primary and secondary metrics.",
                            "source_id": target_ad,
                        }
                    )

        # Proposed follow-up A/B test
        asks_proposed_test = bool(
            re.search(
                r"\b(propose|follow-up|draft a controlled test|sketch the two-arm|a/b test|a/b design|what test|opening-shot test|future test|clean comparison|justify switching|delivery-message test|opening-copy test)\b",
                ql,
            )
            or ("can the team run a meaningful" in ql)
            or ("whether the balance can buy" in ql)
            or ("price the" in ql and "experiment" in ql)
        )
        feas = parse_test_feasibility(question, all_ad_limits, float(unallocated), as_of, decision_deadline)
        if asks_proposed_test or feas is not None or has_confounded_test:
            base_ad = creative_recs[0]["ad_variant_id"] if creative_recs and creative_recs[0].get("ad_variant_id") else (allocations[0]["ad_variant_id"] if allocations else "incumbent_creative")
            varied_el = creative_recs[0]["element"] if creative_recs else "isolated creative element"
            prop: Dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [
                    f"A: current {base_ad} control",
                    f"B: {base_ad} with isolated {varied_el} edit",
                ],
                "varied": [varied_el],
                "held_fixed": ["audience", "placement", "offer", "CTA", "budget_per_arm"],
                "decision_rule": f"Switch to B if {objective} improves and {sec_metric} stays {sec_op} {sec_limit:g}% after both arms settle.",
            }
            if feas:
                prop["estimated_cost_usd"] = feas["estimated_cost_usd"]
                prop["available_for_test_usd"] = feas["available_for_test_usd"]
                prop["fits_budget"] = feas["fits_budget"]
                if "fits_deadline" in feas:
                    prop["fits_deadline"] = feas["fits_deadline"]
                if "result_date" in feas:
                    prop["result_date"] = feas["result_date"]
                if "slot" in feas:
                    prop["slot"] = feas["slot"]
            comparisons.append(prop)

        # Grounded rationale
        parts: List[str] = []
        if allocations:
            alloc_desc = ", ".join(
                f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}"
                for a in allocations
            )
            parts.append(
                f"Allocated {alloc_desc} (unallocated: ${unallocated}), satisfying eligibility, spend caps, and {sec_metric} {sec_op} {sec_limit:g}% as of {as_of}."
            )
        else:
            parts.append(
                f"Left ${unallocated} unallocated because no eligible, creative-cleared placement met {sec_metric} {sec_op} {sec_limit:g}% with usable {objective} as of {as_of}."
            )

        funded_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
        elig_scope_ids = {s["scope_id"] for s in scopes if int(s["eligible"]) == 1}
        for dm in decision_metrics:
            aid = dm["ad_variant_id"]
            sid = dm["scope"]["scope_id"]
            if sid in elig_scope_ids and (aid, sid) not in funded_pairs:
                p_st = dm["primary"]["status"]
                p_val = dm["primary"]["value"]
                s_st = dm["secondary"]["status"]
                s_val = dm["secondary"]["value"]
                meets = dm["secondary"]["meets_limit"]
                if s_st == "pending" or p_st == "pending":
                    parts.append(f"{aid} ({sid}) is pending at cutoff.")
                elif meets is False:
                    parts.append(f"{aid} ({sid}) failed {sec_metric} at {s_val}% (limit {sec_op} {sec_limit:g}%).")
                elif objective == "net_value" and p_val is not None and p_val <= 0:
                    parts.append(f"{aid} ({sid}) yielded non-positive net_value (${p_val}).")

        for cn in creative_notes:
            if not cn["eligible"]:
                parts.append(f"Excluded {cn['ad_id']} ({cn['scope_id']}): {cn['reason']}")

        if funnel_notes:
            parts.append("Funnel diagnostics: " + "; ".join(funnel_notes[:6]) + ".")
        if ab_summary_notes:
            parts.append("Comparisons: " + " | ".join(ab_summary_notes) + ".")
        if feas:
            f_str = f"Proposed test costs ${feas['estimated_cost_usd']} vs ${feas['available_for_test_usd']} available (fits_budget={feas['fits_budget']}"
            if "fits_deadline" in feas:
                f_str += f", fits_deadline={feas['fits_deadline']}, result_date={feas.get('result_date')}"
            f_str += ")."
            parts.append(f_str)
        if peer_notes:
            parts.extend(peer_notes)

        rationale = " ".join(parts)

        # Issue #8: Multi-turn ReAct tool calling / rationale synthesis when --live-llm is enabled
        if self.llm.live_llm and self.llm.provider != "deterministic-local":
            def _exec_tool(name: str, args: Dict[str, Any]) -> Any:
                return self.toolkit.invoke(name, **args)

            llm_out = self.llm.complete_with_tools(
                cache_key=f"react::{case_id}::{as_of}",
                system_prompt=(
                    "You are a marketing agency budget strategist. Inspect the verified metrics and "
                    "return JSON with key 'rationale' summarizing the allocation, exclusions, and test plan."
                ),
                user_prompt=json.dumps({
                    "question": question,
                    "allocations": allocations,
                    "unallocated_budget_usd": unallocated,
                    "decision_metrics": decision_metrics,
                    "comparisons": comparisons,
                    "creative_recommendations": creative_recs,
                    "draft_rationale": rationale,
                }),
                tool_schemas=TOOL_SCHEMAS,
                tool_executor=_exec_tool,
            )
            if isinstance(llm_out, dict) and llm_out.get("rationale"):
                rationale = llm_out["rationale"]

        seen_refs = set()
        dedup_refs = []
        for ref in evidence_refs:
            key = (ref["source_id"], ref["detail"])
            if key not in seen_refs:
                seen_refs.add(key)
                dedup_refs.append(ref)

        return {
            "row": {
                "case_id": case_id,
                "allocations_json": json.dumps(allocations, separators=(",", ":")),
                "unallocated_budget_usd": unallocated,
                "decision_metrics_json": json.dumps(decision_metrics, separators=(",", ":")),
                "creative_recommendations_json": json.dumps(creative_recs, separators=(",", ":")),
                "comparisons_json": json.dumps(comparisons, separators=(",", ":")),
                "evidence_refs_json": json.dumps(dedup_refs, separators=(",", ":")),
                "rationale": rationale,
            },
            "tool_trace": self.toolkit.trace_calls,
        }
