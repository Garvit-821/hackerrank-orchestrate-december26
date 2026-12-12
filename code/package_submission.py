import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


SECRET_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{35}|sk-[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{36}|" + "BEGIN PRIVATE" + " KEY)"
)


def verify_output_csv(output_csv: Path, requests_csv: Path, template_csv: Path) -> None:
    expected_hdr = template_csv.read_text(encoding="utf-8").strip().split(",")
    raw = output_csv.read_bytes()
    if b"\r" in raw:
        raise AssertionError(f"CR characters found in {output_csv}")
    with open(requests_csv, "r", encoding="utf-8", newline="") as f:
        expected_ids = [r["case_id"] for r in csv.DictReader(f)]
    with open(output_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_hdr:
            raise AssertionError(f"Header mismatch: {reader.fieldnames} != {expected_hdr}")
        rows = list(reader)
    if [r["case_id"] for r in rows] != expected_ids:
        raise AssertionError("case_id ordering or coverage mismatch in output.csv")
    json_cols = [c for c in expected_hdr if c.endswith("_json")]
    for r in rows:
        for col in json_cols:
            if "\n" in r[col]:
                raise AssertionError(f"Multiline JSON in {r['case_id']} {col}")
            val = json.loads(r[col])
            if not isinstance(val, list):
                raise AssertionError(f"{col} is not a JSON array in {r['case_id']}")


def scan_secrets(root: Path) -> None:
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8")
            if SECRET_RE.search(txt):
                raise AssertionError(f"Potential secret detected in {p}")
        except UnicodeDecodeError:
            pass


def package_and_verify(repo_root: Path) -> None:
    code_dir = repo_root / "code"
    output_csv = repo_root / "output.csv"
    code_zip = repo_root / "code.zip"

    verify_output_csv(
        output_csv,
        repo_root / "dataset" / "marketing_requests.csv",
        repo_root / "dataset" / "output.csv",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / "stage"
        (stage / "evaluation").mkdir(parents=True)

        for ext in ("*.py", "*.json", "*.txt", "*.md"):
            for f in code_dir.glob(ext):
                shutil.copy2(f, stage / f.name)
        for ext in ("*.py", "*.md", "*.jsonl"):
            for f in (code_dir / "evaluation").glob(ext):
                shutil.copy2(f, stage / "evaluation" / f.name)

        scan_secrets(stage)

        tmp_zip = tmp_path / "code.zip"
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(stage))

        # Test clean extraction & bit-for-bit reproduction
        extract_dir = tmp_path / "extracted"
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(extract_dir)

        repro_csv = tmp_path / "repro_output.csv"
        subprocess.run(
            [
                sys.executable,
                str(extract_dir / "main.py"),
                "--dataset-dir",
                str(repo_root / "dataset"),
                "--input",
                str(repo_root / "dataset" / "marketing_requests.csv"),
                "--output",
                str(repro_csv),
                "--usage-report",
                str(tmp_path / "repro_usage.md"),
                "--trace-out",
                str(tmp_path / "repro_traces.jsonl"),
            ],
            check=True,
        )

        if repro_csv.read_bytes() != output_csv.read_bytes():
            raise AssertionError("Reproduced output.csv does not match repo root output.csv bit-for-bit!")

        shutil.copy2(tmp_zip, code_zip)

    print(f"Verified output.csv, zero secrets, and bit-for-bit reproduction -> {code_zip}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Package and verify HackerRank Orchestrate code.zip submission.")
    parser.add_argument("--repo-root", default=".", help="Repository root path")
    args = parser.parse_args()
    package_and_verify(Path(args.repo_root).resolve())


if __name__ == "__main__":
    main()
