"""Index archived automatic abnormal classifications for RQ1 triage review.

This inventory does not establish the paper's candidate, deduplicated, or
known-issue counts. It lists archived outputs that need manual adjudication.
"""

import csv
from collections import Counter
from pathlib import Path


ROOT = Path("/data/zyzhao/DLframework/evaluate")
OUT = Path(__file__).with_name("auto_abnormal_index.csv")
FRAMEWORK_DIRS = {
    "PyTorch": ROOT / "for_generate_test_bug_trigger",
    "TensorFlow": ROOT / "tf_for_generate_test_bug_trigger",
}
ENCODER_DIR = "codellama-CodeLlama-7b-hf-hdbscan-cluster_results"


def first_output_line(text: str) -> str:
    marker = "------This is output------"
    if marker not in text:
        return ""
    return next((line.strip() for line in text.split(marker, 1)[1].splitlines() if line.strip()), "")


rows = []
for framework, root in FRAMEWORK_DIRS.items():
    for oracle in ("crash", "inconsistency"):
        for path in sorted((root / oracle / ENCODER_DIR / "abnormal").glob("*.md")):
            month = path.name[:6]
            if not ("202508" <= month <= "202604"):
                continue
            text = path.read_text(errors="replace")
            output_line = first_output_line(text)
            rows.append({
                "candidate_id": f"{framework.lower()}-{len(rows)+1:04d}",
                "framework": framework,
                "oracle_folder": oracle,
                "month": month,
                "classification_file": str(path),
                "script_file": str(path.with_suffix(".py")),
                "script_exists": int(path.with_suffix(".py").is_file()),
                "output_first_line": output_line[:500],
                "contains_bug_trig": int("BUG_TRIG" in text),
                "has_output_marker": int("------This is output------" in text),
                "manual_duplicate_group": "",
                "matched_known_issue": "",
                "nightly_result": "",
                "manual_disposition": "",
                "review_notes": "",
            })

with OUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("indexed", len(rows))
print("framework", dict(Counter(row["framework"] for row in rows)))
print("oracle", dict(Counter((row["framework"], row["oracle_folder"]) for row in rows)))
print("script_missing", sum(1 for row in rows if not row["script_exists"]))
print("output_marker_missing", sum(1 for row in rows if not row["has_output_marker"]))
print("contains_bug_trig", sum(row["contains_bug_trig"] for row in rows))
print("output", OUT)
