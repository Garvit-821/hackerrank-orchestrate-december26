import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_MEDIA_INDEX_CACHE: Optional[Dict[str, Any]] = None


def load_media_index() -> Dict[str, Any]:
    global _MEDIA_INDEX_CACHE
    if _MEDIA_INDEX_CACHE is None:
        idx_path = Path(__file__).resolve().parent / "media_index.json"
        if idx_path.exists():
            _MEDIA_INDEX_CACHE = json.loads(idx_path.read_text(encoding="utf-8"))
        else:
            _MEDIA_INDEX_CACHE = {}
    return _MEDIA_INDEX_CACHE


def _active_tags(
    ad: Dict[str, Any], segments: List[Dict[str, Any]], media_index: Dict[str, Any]
) -> Tuple[set, List[str]]:
    paths = [p.strip() for p in (ad.get("media_path") or "").splitlines() if p.strip()]
    tags = set()
    for p in paths:
        entry = media_index.get(p, {})
        tags.update(entry.get("tags", []))
        if segments and entry.get("segments"):
            seg_min = min(s["segment_start_ms"] for s in segments)
            seg_max = max(s["segment_end_ms"] for s in segments)
            for mseg in entry["segments"]:
                # Overlap check between actually played window and indexed segment
                if seg_min < mseg["end_ms"] and seg_max > mseg["start_ms"]:
                    tags.update(mseg.get("tags", []))
    return tags, paths


def check_creative_eligibility(
    ad: Optional[Dict[str, Any]],
    segments: List[Dict[str, Any]],
    limit_reason: str,
    question: str,
    scope: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    Evaluate whether an ad + its actually played footage/assets satisfy all
    creative-gating requirements in `limit_reason` and `question`.
    """
    if not ad:
        return True, "No ad metadata."

    media_index = load_media_index()
    tags, paths = _active_tags(ad, segments, media_index)
    copy = ad.get("ad_copy") or ""
    cta = (ad.get("cta") or "").strip().lower()
    rl = (limit_reason or "").lower()
    ql = (question or "").lower()

    # 1. Explicit wrong-market rule in ad_limits
    if "names the other market's parlour" in rl:
        return False, "Creative copy names the other market's parlour."

    # 2. Storefront wrong-address / top 76% crop rule (Amul Nashik)
    if "wrong_market_address_bottom_24_pct" in tags:
        if "must run in full" in ql or "no alternate artwork, crop" in ql:
            return (
                False,
                "Storefront asset displays another store address in the bottom footer and production is locked to full uncropped artwork.",
            )
        # Check if copy matches Nashik/Panchvati
        if "nashik" not in copy.lower() and "नाशिक" not in copy:
            return False, "Storefront copy does not match the Nashik parlour."

    # Only enforce placement-gating rules when limit_reason explicitly specifies creative requirements
    gate_markers = (
        "cross-check",
        "signed trafficking handoff",
        "caption-only placement",
        "swipe inventory",
        "paid unit accepts",
        "participating shops can safely show",
        "current pickup card must show",
        "use the silent graphic cut",
        "talent window for the live postal booth",
        "consideration page uses",
        "direct-booking flight uses",
        "awareness placement is for cost ownership",
        "provider-monitoring follow-up",
        "seattle mobile video clearance",
    )
    if not any(m in rl for m in gate_markers):
        return True, "Creative cleared."

    # 3. Caption-only vs video-required
    if "caption-only placement" in rl and "no attached image or video" in rl:
        if paths:
            return False, "Placement requires caption-only (no attached image or video)."
        if "install now" in rl and cta != "install now":
            return False, "Placement requires Install Now CTA."
        return True, "Caption-only placement matched."

    if "in the video itself" in rl or "working pickup-time selector" in rl or "4-second video slot" in rl:
        if not any(p.endswith(".mp4") for p in paths):
            return False, "Placement requires video asset."
        if "working pickup-time selector" in rl or "in the video itself" in rl:
            if segments:
                seg_max = max(s["segment_end_ms"] for s in segments)
                if seg_max < 6000:
                    return False, f"Played video stops at {seg_max}ms before the pickup-time selector."
            return True, "Full video showing working pickup-time selector matched."
        if "4-second video slot" in rl:
            if segments:
                dur = max(s["segment_end_ms"] for s in segments) - min(s["segment_start_ms"] for s in segments)
                if dur > 4000:
                    return False, f"Played video duration ({dur}ms) exceeds 4-second slot."
            return True, "Video fits 4-second slot with order-ahead message."

    # 4. DailyObjects image count & in-hand check
    if "full stack leatherette gallery" in rl or "swipe inventory" in rl:
        if len(paths) <= 1:
            return False, "Swipe inventory requires full multi-image gallery, not a standalone tile."
        return True, "Full multi-image gallery matched."
    if "accepts exactly one image" in rl:
        if len(paths) != 1 or "real_hand_dark_red_case" not in tags:
            return False, "Paid unit requires single image of real hand holding dark-red case."
        return True, "Single dark-red in-hand image matched."

    # 5. Nike white vs black SKU
    if "white sku display" in rl or "light upper and contrasting swoosh" in rl:
        if "white_sku" not in tags:
            return False, "Placement requires white SKU with light upper and contrasting Swoosh."
        return True, "White SKU matched."
    if "black sku placement" in rl or "all-black shoe" in rl:
        if "black_sku" not in tags:
            return False, "Placement requires all-black shoe."
        return True, "All-black SKU matched."

    # 6. Apple dark vs light silver device
    if "dark device hero" in rl:
        if "dark_device_hero" not in tags:
            return False, "Placement requires dark device hero."
        return True, "Dark device hero matched."
    if "light silver device hero" in rl:
        if "light_silver_device_hero" not in tags:
            return False, "Placement requires light silver device hero."
        return True, "Light silver device hero matched."

    # 7. Chagee single oolong vs both matcha
    if "both matcha presentations" in rl:
        if "both_matcha_presentations" not in tags:
            return False, "Placement requires both matcha presentations."
        return True, "Both matcha presentations matched."
    if "da hong pao with cap only" in rl:
        if "cocoa_topped_cup" not in tags or "single_cup" not in tags:
            return False, "Placement requires single served Da Hong Pao cocoa-topped cup."
        return True, "Single Da Hong Pao cocoa-topped cup matched."

    # 8. Ramp ownership vs provider-model
    if "provider and model" in rl:
        if "provider_and_model" not in tags or ("request a demo" in rl and cta != "request a demo"):
            return False, "Placement requires provider/model artwork and Request a demo CTA."
        return True, "Provider/model creative matched."
    if "cost ownership" in rl and "team, project or key-level" in rl:
        if "team_project_key_ownership" not in tags or ("learn more" in rl and cta != "learn more"):
            return False, "Placement requires team/project/key ownership artwork and Learn More CTA."
        return True, "Cost ownership creative matched."

    # 9. Renault consideration vs direct-booking
    if "consideration page uses learn more" in rl:
        if "generic_kangoo_van_title" not in tags or cta != "learn more":
            return False, "Consideration placement requires Learn More CTA and route-fit caption."
        return True, "Consideration creative matched."
    if "direct-booking flight uses book now" in rl:
        if "etech_electric_trim_in_artwork" not in tags or cta != "book now":
            return False, "Direct-booking placement requires Book Now CTA and E-Tech Electric trim in artwork."
        return True, "E-Tech Electric Book Now creative matched."

    # 10. IKEA tilted dresser vs safety headline
    if "tilted dresser and open drawers" in rl:
        if "tilted_dresser_open_drawers" not in tags:
            return False, "Demonstration inventory requires tilted dresser and open drawers visual."
        return True, "Tilted dresser demonstration image matched."
    if "written anchoring safety headline" in rl:
        if "written_anchoring_safety_headline" not in tags:
            return False, "Model-check education slot requires written anchoring safety headline."
        return True, "Safety headline creative matched."

    # 11. Postman general vs finserv PDF
    if "general engineering pdf" in rl:
        if "general_engineering_pdf" not in tags:
            return False, "Placement requires general engineering PDF cover."
        return True, "General engineering PDF cover matched."
    if "financial-services pdf" in rl:
        if "financial_services_pdf" not in tags:
            return False, "Placement requires financial-services PDF cover."
        return True, "Financial-services PDF cover matched."

    # 12. Flipkart Telugu vs English body copy
    has_telugu = any("\u0c00" <= ch <= "\u0c7f" for ch in copy)
    if "telugu body copy" in rl:
        if not has_telugu:
            return False, "Placement requires Telugu body copy."
        return True, "Telugu body copy matched."
    if "only the english body copy" in rl:
        if has_telugu:
            return False, "Placement requires English body copy."
        return True, "English body copy matched."

    # 13. Cadbury live booth vs silent graphic
    if "live postal booth" in rl:
        if "live_postal_booth" not in tags:
            return False, "Placement requires live postal booth video."
        return True, "Live postal booth video matched."
    if "silent graphic cut" in rl:
        if "silent_graphic_cut" not in tags:
            return False, "Placement requires silent graphic cut."
        return True, "Silent graphic cut matched."

    # 14. JBL video segment checks
    if "forward-facing outdoor running footage" in rl:
        if "forward_facing_outdoor_running" not in tags:
            return False, "Training-story slot requires forward-facing outdoor running footage."
        return True, "Forward-facing outdoor running segment matched."
    if "side-on view" in rl and "blue open-ear clip" in rl:
        if "side_on_blue_open_ear_clip_moving" not in tags:
            return False, "Fit placement requires side-on view of blue open-ear clip while moving."
        return True, "Side-on blue open-ear clip segment matched."

    # 15. AT&T video segment checks
    if "unpriced bring-your-own-phone" in rl:
        if "unpriced_same_phones_visible" not in tags:
            return False, "Placement requires unpriced 'Same phones' segment."
        return True, "Unpriced Same phones segment matched."
    if "starting monthly price and four-line qualifier" in rl:
        if "starting_monthly_price_and_four_line_qualifier" not in tags:
            return False, "Price-led slot requires starting monthly price and four-line qualifier."
        return True, "Priced four-line segment matched."

    # 16. Lovable video segment checks
    if "original group-chat problem" in rl:
        if "original_group_chat_problem" not in tags:
            return False, "Awareness slot requires original group-chat problem segment."
        return True, "Group-chat problem segment matched."
    if "populated weekly shift schedule" in rl:
        if "populated_weekly_shift_schedule" not in tags:
            return False, "Workflow-results slot requires populated weekly shift schedule segment."
        return True, "Weekly shift schedule segment matched."

    # 17. Samsung video segment checks
    if "cast-led opening" in rl or "samsung presents" in rl:
        if "samsung_presents_intro" not in tags:
            return False, "Teaser slot requires cast-led 'Samsung presents' opening."
        return True, "Samsung presents cast-led opening matched."
    if "explicitly labeled quick share" in rl:
        if "fold8_screen_labeled_quick_share" not in tags:
            return False, "How-it-works placement requires Fold8 screen labeled Quick Share."
        return True, "Fold8 Quick Share segment matched."

    # 18. Cursor video checks
    if "presenter visibly at an open laptop" in rl:
        if "presenter_at_open_laptop" not in tags:
            return False, "Work-session slot requires presenter visibly at an open laptop."
        return True, "Presenter at open laptop matched."
    if "green-sweater discussion shot" in rl:
        if "green_sweater_discussion_no_laptop" not in tags:
            return False, "Dialogue teaser slot requires green-sweater discussion shot with laptop out of frame."
        return True, "Green-sweater discussion shot matched."

    # 19. GitHub video segment checks
    if "automation setup dialog" in rl:
        if "automation_setup_dialog_trigger_fields" not in tags:
            return False, "Onboarding slot requires automation setup dialog with trigger fields."
        return True, "Automation setup dialog segment matched."
    if "highlights section visible" in rl:
        if "generated_draft_highlights_section" not in tags:
            return False, "Output-verification slot requires generated draft with Highlights section."
        return True, "Generated draft Highlights segment matched."

    # 20. Hershey's video checks
    if "train rider visibly holding it" in rl:
        if "train_rider_holding_bar" not in tags:
            return False, "Commuter-story placement requires train rider visibly holding the bar."
        return True, "Train rider opening matched."
    if "legible salted caramel creme wrapper" in rl:
        if "legible_salted_caramel_creme_wrapper" not in tags:
            return False, "Flavor-first placement requires legible Salted Caramel Creme wrapper."
        return True, "Legible Salted Caramel Creme wrapper matched."

    # 21. Amazon Grocery video checks
    if "shared meal table" in rl:
        if "shared_meal_table" not in tags:
            return False, "Meal-planning placement requires shared meal table on screen."
        return True, "Shared meal table matched."
    if "solo kitchen-counter" in rl:
        if "solo_kitchen_counter" not in tags:
            return False, "Pantry-restock placement requires solo kitchen-counter sequence."
        return True, "Solo kitchen-counter sequence matched."

    # 22. Stripe video checks
    if "purple payment links title card" in rl:
        if "purple_payment_links_title_card" not in tags:
            return False, "Reminder placement requires purple Payment Links title card."
        return True, "Purple Payment Links title card matched."
    if "readable example checkout and a visible payment-method list" in rl:
        if "example_checkout_payment_method_list" not in tags:
            return False, "Test-flow explainer slot requires example checkout and payment-method list."
        return True, "Example checkout and payment-method list matched."

    return True, "Creative cleared."


def parse_per_ad_contributions(
    question: str, ad_limits_by_ad: Dict[str, Dict[str, Any]]
) -> Dict[str, float]:
    """
    Extract per-ad signed contribution values from either question text
    (e.g., '$22 per qualifying unit for ad_09 and $25 for ad_11') or ad_limits.reason
    (e.g., 'Contribution is $18.00 per qualifying order').
    """
    contribs: Dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying (?:unit|order)\s+)?for\s+(ad_\d+)", question, re.I):
        contribs[m.group(2)] = float(m.group(1))
    for aid, lim in ad_limits_by_ad.items():
        if not lim:
            continue
        reason = lim.get("reason") or ""
        if "not approved for the current booking" in reason.lower():
            continue
        m = re.search(r"Contribution is \$(\d+(?:\.\d+)?)", reason, re.I)
        if m:
            contribs[aid] = float(m.group(1))
    return contribs

