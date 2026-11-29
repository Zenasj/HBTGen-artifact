"""Search final-corpus original issue bodies for the 63 review anchors."""

import csv
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
tree = ast.parse((HERE / "search_anchors.py").read_text(encoding="utf-8"))
ANCHORS = next(ast.literal_eval(node.value) for node in tree.body
               if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "ANCHORS"
                                                       for target in node.targets))
ROOT = Path("/data/zyzhao/DLframework/issue-collect")
cases = list(csv.DictReader((HERE / "case_ledger.csv").open(encoding="utf-8")))
output = []
for compiler, summarydir, bodydir, expected in [
    ("PyTorch", "issues-with-summary", "issues-with-comments", 10214),
    ("TensorFlow", "tf-issues-with-summary", "tf-issues-with-comments", 2717),
]:
    summaries = sorted((ROOT / summarydir).glob("issue_*.txt"))
    assert len(summaries) == expected
    docs = []
    missing = 0
    for sp in summaries:
        bp = ROOT / bodydir / (sp.stem + ".md")
        if bp.exists():
            body = bp.read_text(encoding="utf-8", errors="replace")
        else:
            missing += 1
            body = ""
        docs.append((sp.stem.removeprefix("issue_"), body, sp.read_text(encoding="utf-8", errors="replace")))
    for case in cases:
        if case["compiler"] != compiler:
            continue
        anchor = ANCHORS[case["issue_id"]]
        hits = [(i, bool(body), (body or summary).lower().count(anchor.lower())) for i, body, summary in docs if anchor.lower() in (body or summary).lower()]
        output.append({"compiler": compiler, "reported_issue": case["issue_id"], "anchor": anchor,
                       "matching_issue_count": len(hits), "historical_issue_ids": " ".join(i for i, _, _ in hits[:80]),
                       "no_body_fallback_count": sum(not b for _, b, _ in hits), "corpus_bodies_missing": missing})
    print(compiler, "original bodies inspected", expected-missing, "summary fallback", missing, flush=True)
with (HERE / "original_body_anchor_hits.csv").open("w", encoding="utf-8", newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(output[0]))
    w.writeheader();w.writerows(output)
print("Wrote",len(output),"rows")
