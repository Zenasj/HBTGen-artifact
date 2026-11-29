"""Build a review ledger from the local final issue-report list.

This script never infers confirmation or source-cluster provenance from GitHub
state/labels. Those facts require separate evidence.
"""

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "issue_report" / "issue_report.md"
OUT = Path(__file__).with_name("case_ledger.csv")

section = None
rows = []
for line in SOURCE.read_text(encoding="utf-8").splitlines():
    if line.startswith("# pytorch/pytorch"):
        section = "PyTorch"
    elif line.startswith("# tensorflow/tensorflow"):
        section = "TensorFlow"
    elif line.startswith("# "):
        section = None
    if section is None:
        continue
    match = re.search(r"\[Issue #(?P<id>\d+)\]\((?P<url>https://github\.com/[^)]+)\)", line)
    if not match:
        continue
    prefix = line[: match.start()]
    title = prefix.split("</span>")[-1].strip().removesuffix("·").strip()
    labels = re.findall(r"white-space:nowrap;'>([^<]+)</span>", line)
    rows.append({
        "compiler": section,
        "issue_id": match.group("id"),
        "issue_url": match.group("url"),
        "title": title,
        "labels_in_report": " | ".join(labels),
        "confirmed_in_59": "yes_by_table_aggregate_only" if section == "TensorFlow" else "requires_case_evidence",
        "generated_test_id": "",
        "sampled_model_pattern_id": "",
        "sampled_invocation_pattern_id": "",
        "source_cluster_issue_ids": "",
        "affected_component_evidence": "",
        "fix_pr_and_changed_function_evidence": "",
        "trigger_condition_evidence": "",
        "category_X_or_Z": "unassessed",
        "review_notes": "",
    })

assert len(rows) == 63, len(rows)
assert sum(r["compiler"] == "PyTorch" for r in rows) == 50
assert sum(r["compiler"] == "TensorFlow" for r in rows) == 13
assert len({(r["compiler"], r["issue_id"]) for r in rows}) == 63

with OUT.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} cases to {OUT}")
