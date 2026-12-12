import csv
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    tmp_out = Path("/tmp/sample_pred_v2.csv")
    tmp_usage = Path("/tmp/sample_usage_v2.md")

    subprocess.run(
        [
            sys.executable,
            str(repo_root / "code" / "main.py"),
            "--input",
            str(repo_root / "dataset" / "sample_marketing_requests.csv"),
            "--output",
            str(tmp_out),
            "--usage-report",
            str(tmp_usage),
            "--trace-out",
            "/tmp/sample_traces_v2.jsonl",
        ],
        check=True,
        cwd=str(repo_root),
    )

    with open(repo_root / "dataset" / "sample_output.csv", encoding="utf-8") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    with open(tmp_out, encoding="utf-8") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    assert set(gold.keys()) == set(pred.keys()), "Sample case_id coverage mismatch"

    for cid, g in gold.items():
        p = pred[cid]
        ga = {(x["ad_variant_id"], x["scope"]["scope_id"]): float(x["allocation_usd"]) for x in json.loads(g["allocations_json"])}
        pa = {(x["ad_variant_id"], x["scope"]["scope_id"]): float(x["allocation_usd"]) for x in json.loads(p["allocations_json"])}
        assert ga == pa, f"{cid} allocation mismatch: gold={ga} pred={pa}"
        assert abs(float(g["unallocated_budget_usd"]) - float(p["unallocated_budget_usd"])) < 0.01, f"{cid} unallocated mismatch"

        gdm = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in json.loads(g["decision_metrics_json"])}
        pdm = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in json.loads(p["decision_metrics_json"])}
        for k, gv in gdm.items():
            pv = pdm.get(k)
            assert pv is not None, f"{cid} missing decision metric {k}"
            assert gv["primary"] == pv["primary"], f"{cid} {k} primary mismatch: gold={gv['primary']} pred={pv['primary']}"
            assert gv["secondary"]["value"] == pv["secondary"]["value"], f"{cid} {k} secondary value mismatch"
            assert gv["secondary"]["meets_limit"] == pv["secondary"]["meets_limit"], f"{cid} {k} meets_limit mismatch"

        # Check creative_recommendations presence & comparison test feasibility fields
        gcr = json.loads(g["creative_recommendations_json"])
        pcr = json.loads(p["creative_recommendations_json"])
        assert (len(gcr) > 0) == (len(pcr) > 0), f"{cid} creative_rec presence mismatch: gold={len(gcr)} pred={len(pcr)}"

        gcmp = json.loads(g["comparisons_json"])
        pcmp = json.loads(p["comparisons_json"])
        assert len(gcmp) == len(pcmp), f"{cid} comparisons count mismatch: gold={len(gcmp)} pred={len(pcmp)}"
        for gc in gcmp:
            if gc.get("status") == "proposed" and "fits_budget" in gc:
                p_prop = [x for x in pcmp if x.get("status") == "proposed"][0]
                assert p_prop.get("estimated_cost_usd") == gc["estimated_cost_usd"], f"{cid} estimated_cost_usd mismatch"
                assert p_prop.get("available_for_test_usd") == gc["available_for_test_usd"], f"{cid} available_for_test_usd mismatch"
                assert p_prop.get("fits_budget") == gc["fits_budget"], f"{cid} fits_budget mismatch"

    print("ALL 37 SAMPLE REGRESSION CHECKS PASSED (allocations, metrics, creative presence, comparisons, test feasibility)!")

    # Verify scored output.csv special edge cases
    with open(repo_root / "output.csv", encoding="utf-8") as f:
        scored = {r["case_id"]: r for r in csv.DictReader(f)}

    assert len(scored) == 500, f"Expected 500 rows, got {len(scored)}"

    def _allocs(cid):
        return [(x["ad_variant_id"], float(x["allocation_usd"])) for x in json.loads(scored[cid]["allocations_json"])]

    def _props(cid):
        return [x for x in json.loads(scored[cid]["comparisons_json"]) if x.get("status") == "proposed"]

    # Block quotes
    assert _allocs("case_54") == [("ad_41", 150.0)], f"case_54 failed: {_allocs('case_54')}"
    assert _allocs("case_63") == [("ad_28", 131.0)], f"case_63 failed: {_allocs('case_63')}"
    # Fixed bundle
    assert sorted(_allocs("case_293")) == [("ad_12", 60.0), ("ad_13", 60.0)], f"case_293 failed: {_allocs('case_293')}"
    assert sorted(_allocs("case_442")) == [("ad_12", 58.0), ("ad_13", 42.0)], f"case_442 failed: {_allocs('case_442')}"
    # net_value question-contrib & full-budget alternatives
    assert _allocs("case_36") == [("ad_09", 125.0)], f"case_36 failed: {_allocs('case_36')}"
    assert _allocs("case_145"), "case_145 should fund positive net value block"
    # Amul Nashik crop vs production lock
    assert _allocs("case_638") == [("ad_188", 150.0)], f"case_638 failed: {_allocs('case_638')}"
    assert _allocs("case_639") == [], f"case_639 failed: {_allocs('case_639')}"
    # Test cost & deadline feasibility
    assert _props("case_50")[0]["fits_budget"] is True and _props("case_50")[0]["fits_deadline"] is True
    assert _props("case_88")[0]["fits_budget"] is False and _props("case_88")[0]["fits_deadline"] is True
    assert _props("case_138")[0]["fits_deadline"] is True
    assert _props("case_426")[0]["fits_deadline"] is False
    assert _props("case_433")[0]["fits_deadline"] is True and _props("case_433")[0]["slot"] == "Accelerated"
    assert _props("case_459")[0]["fits_deadline"] is False
    # Zero live-mode misroutes + >= floor
    assert len(_allocs("case_382")) == 1 and _allocs("case_382")[0][0] == "ad_107"
    assert _allocs("case_429") == []
    # Multimodal creative gating spot checks
    assert _allocs("case_188")[0][0] == "ad_34" and _allocs("case_303")[0][0] == "ad_33"
    assert _allocs("case_78")[0][0] == "ad_219" and _allocs("case_588")[0][0] == "ad_218"
    assert _allocs("case_93")[0][0] == "ad_214" and _allocs("case_454")[0][0] == "ad_215"
    assert _allocs("case_101")[0][0] == "ad_102" and _allocs("case_513") == []
    assert _allocs("case_237")[0][0] == "ad_23" and _allocs("case_614")[0][0] == "ad_21"
    assert _allocs("case_71")[0][0] == "ad_200" and _allocs("case_192")[0][0] == "ad_201"
    assert _allocs("case_127")[0][0] == "ad_196" and _allocs("case_612")[0][0] == "ad_197"
    assert _allocs("case_268")[0][0] == "ad_202" and _allocs("case_627")[0][0] == "ad_203"
    assert _allocs("case_246")[0][0] == "ad_206" and _allocs("case_379")[0][0] == "ad_207"
    assert _allocs("case_376")[0][0] == "ad_204" and _allocs("case_536")[0][0] == "ad_205"

    print("ALL SCORED EDGE-CASE ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
