import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import _extract_clean_varied, _is_arm_poolable
from creative_gate import (
    check_creative_eligibility,
    check_scope_language_match,
    detect_copy_script,
    parse_per_ad_contributions,
    parse_test_feasibility,
)
from optimizer import _solve_fixed_portfolio_knapsack


class TestCampaignAgentUnits(unittest.TestCase):
    def test_detect_copy_script_and_scope_language(self):
        self.assertEqual(detect_copy_script("Hello world"), "Latin")
        self.assertEqual(detect_copy_script("पंचवटी, नाशिकमध्ये आहात?"), "Devanagari")
        self.assertEqual(detect_copy_script("ఫ్లిప్‌కార్ట్‌లో కొత్తవారా?"), "Telugu")

        ok_te, _ = check_scope_language_match({"language": "te-IN"}, "English only", "check language")
        self.assertFalse(ok_te)
        ok_te2, _ = check_scope_language_match({"language": "te-IN"}, "ఫ్లిప్‌కార్ట్‌లో కొత్తవారా?", "check language")
        self.assertTrue(ok_te2)

    def test_extract_clean_varied_preserves_quotes(self):
        rows = [
            {
                "changed_element": "This is the Amul treatment in Nashik. The caption opens with “पंचवटी, नाशिकमध्ये आहात? अमूल स्कूपिंग पार्लरला भेट द्या.” The button reads “Learn more”. Arm B contains the change. Primary ad copy language from English to Marathi."
            }
        ]
        varied = _extract_clean_varied(rows)
        self.assertEqual(varied, ["Primary ad copy language from English to Marathi"])

    def test_ab_pooling_contamination(self):
        clean_rows = [{"assignment_method": "Independent post-flight roster reconciliation with disjoint subjects."}]
        self.assertTrue(_is_arm_poolable(clean_rows)[0])
        dirty_rows = [{"assignment_method": "Refill block contains repeat shoppers from the assigned panel."}]
        self.assertFalse(_is_arm_poolable(dirty_rows)[0])

    def test_creative_gate_rules(self):
        # Nike white vs black SKU
        rule_w = "Signed trafficking handoff for both trial variants in this placement. The white SKU display is the only approved presentation for this placement."
        self.assertTrue(check_creative_eligibility({"media_path": "media/nike/air-monarch-on-and-off-field-1362780035846833.jpg", "ad_copy": "", "cta": "Shop Now"}, [], rule_w, "", {})[0])
        self.assertFalse(check_creative_eligibility({"media_path": "media/nike/air-monarch-work-3422506447952881.jpg", "ad_copy": "", "cta": "Shop Now"}, [], rule_w, "", {})[0])

        # Amul Nashik storefront lock vs crop
        ad_amul = {"media_path": "media/amul/nashik-scooping-parlour-1931441694681199.jpg", "ad_copy": "In Panchvati, Nashik?", "cta": "Learn more"}
        self.assertFalse(check_creative_eligibility(ad_amul, [], "", "The storefront image must run in full because production is locked.", {})[0])
        self.assertTrue(check_creative_eligibility(ad_amul, [], "top 76% of its height", "ship a signed placement crop: top 76%", {})[0])

        # Video segment timestamp gating (JBL)
        rule_fit = "Signed trafficking handoff for both trial variants in this placement. The fit placement requires a side-on view that makes the position of the blue open-ear clip visible while the wearer is moving."
        ad_jbl = {"media_path": "media/jbl/soundgear-sisters-training-1022795287549995.mp4", "ad_copy": "", "cta": "Shop now"}
        self.assertFalse(check_creative_eligibility(ad_jbl, [{"segment_start_ms": 400, "segment_end_ms": 4400}], rule_fit, "", {})[0])
        self.assertTrue(check_creative_eligibility(ad_jbl, [{"segment_start_ms": 31700, "segment_end_ms": 35800}], rule_fit, "", {})[0])

    def test_parse_per_ad_contributions(self):
        contribs = parse_per_ad_contributions(
            "Terms are $22 per qualifying unit for ad_09 and $25 for ad_11.",
            {"ad_101": {"reason": "Contribution is $9.20 per qualifying order."}, "ad_102": {"reason": "Contribution is $11.45 before incentive. Not approved for the current booking."}},
        )
        self.assertEqual(contribs["ad_09"], 22.0)
        self.assertEqual(contribs["ad_11"], 25.0)
        self.assertEqual(contribs["ad_101"], 9.20)
        self.assertNotIn("ad_102", contribs)

    def test_parse_test_feasibility_slots_and_dates(self):
        reason = (
            "Start February 22 and allow two more days after delivery for confirmed download and failure reports. "
            "Standard costs $28 total, needs 24 assigned users per arm, has 30 available per arm in total, and delivers 12 per arm per day. "
            "Accelerated costs $22 total, needs 16 per arm, can deliver 16 per arm per day, and has 17 approved unique users per arm in total for the entire slot."
        )
        res = parse_test_feasibility("settled result by February 25", [{"reason": reason}], 30.0, "2026-02-22", "2026-02-25")
        self.assertIsNotNone(res)
        self.assertEqual(res["slot"], "Accelerated")
        self.assertTrue(res["fits_budget"])
        self.assertTrue(res["fits_deadline"])

    def test_generalized_knapsack_portfolio(self):
        opts = [
            {"legs": [("ad_13", "sea", 60.0, 3, 20)], "orders": 12},
            {"legs": [("ad_12", "bos", 60.0, 1, 20)], "orders": 8},
            {"legs": [("ad_13", "sea", 42.0, 1, 12), ("ad_12", "bos", 58.0, 1, 18)], "orders": 17},
        ]
        # With combined <=10% only -> selects opts[0]+opts[1] (20 orders)
        best_comb = _solve_fixed_portfolio_knapsack(opts, [(0, 2), (1, 2)], {"sea": 80.0, "bos": 64.0}, {}, 120.0, 10.0, None)
        self.assertEqual(best_comb["orders"], 20)
        # With per-market <=12% -> opts[0] fails at 15%, selects bundle opts[2] (17 orders)
        best_pm = _solve_fixed_portfolio_knapsack(opts, [(0, 2), (1, 2)], {"sea": 80.0, "bos": 64.0}, {}, 120.0, 10.0, 12.0)
        self.assertEqual(best_pm["orders"], 17)


if __name__ == "__main__":
    unittest.main()
