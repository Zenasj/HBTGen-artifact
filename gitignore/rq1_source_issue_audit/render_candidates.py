"""Render ranked code matches with historical issue titles for manual audit."""

import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = list(csv.DictReader((HERE / "case_ledger.csv").open(encoding="utf-8")))
CANDIDATES = list(csv.DictReader((HERE / "historical_candidates.csv").open(encoding="utf-8")))
by_report = defaultdict(list)
for r in CANDIDATES:
    by_report[(r["compiler"], r["reported_issue"])].append(r)

source = Path("/data/zyzhao/DLframework/issue-collect")
lines = ["# Historical issue candidates for manual review", "",
         "The listed matches come from code similarity across all local issue scripts. They are **candidates**, not source-cluster provenance or bug-equivalence decisions.", ""]
for r in REPORTS:
    compiler, issue = r["compiler"], r["issue_id"]
    lines += [f"## {compiler} #{issue}: {r['title']}", ""]
    for c in by_report[(compiler, issue)][:5]:
        hid = c["historical_issue"]
        d = "issues" if compiler == "PyTorch" else "tf-issues-with-comments"
        f = source / d / f"issue_{hid}.md"
        title = f.read_text(encoding="utf-8", errors="replace").splitlines()[0].removeprefix("# ") if f.exists() else "[local issue text missing]"
        sd = "issues-with-summary" if compiler == "PyTorch" else "tf-issues-with-summary"
        sf = source / sd / f"issue_{hid}.txt"
        summary = sf.read_text(encoding="utf-8", errors="replace").strip()[:250] if sf.exists() else ""
        lines.append(f"- [{hid}](https://github.com/{'pytorch/pytorch' if compiler == 'PyTorch' else 'tensorflow/tensorflow'}/issues/{hid}) — similarity {c['tfidf_cosine']}: {title}. {summary}")
    lines.append("")
(HERE / "historical_candidates.md").write_text("\n".join(lines), encoding="utf-8")
print("Rendered", len(REPORTS), "cases")
