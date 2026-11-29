"""Search exactly the final 10,214/2,717 historical issue summaries."""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
SOURCE = Path("/data/zyzhao/DLframework/issue-collect")
reports = list(csv.DictReader((HERE / "case_ledger.csv").open(encoding="utf-8")))
outrows = []
for compiler, subdir, expected in [("PyTorch", "issues-with-summary", 10214), ("TensorFlow", "tf-issues-with-summary", 2717)]:
    paths = sorted((SOURCE / subdir).glob("issue_*.txt"))
    assert len(paths) == expected, (compiler, len(paths))
    docs = [p.read_text(encoding="utf-8", errors="replace")[:1500] for p in paths]
    selected = [r for r in reports if r["compiler"] == compiler]
    # Report titles identify both the API and the triggering condition more
    # directly than the full reproducer, which is dominated by boilerplate.
    queries = [r["title"] for r in selected]
    vec = TfidfVectorizer(token_pattern=r"(?u)\b[\w.]{2,}\b", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=70000)
    hist = vec.fit_transform(docs)
    sims = vec.transform(queries) @ hist.T
    for report, simrow in zip(selected, sims):
        scores = simrow.toarray().ravel()
        for rank, idx in enumerate(scores.argsort()[-15:][::-1], 1):
            path = paths[int(idx)]
            outrows.append({
                "compiler": compiler,
                "reported_issue": report["issue_id"],
                "rank": rank,
                "historical_issue": path.stem.removeprefix("issue_"),
                "similarity": f"{scores[int(idx)]:.6f}",
                "historical_summary": docs[int(idx)].strip(),
                "summary_path": str(path),
                "manual_same_component": "",
                "manual_same_trigger": "",
                "manual_notes": "",
            })
    print(compiler, expected, "final-corpus summaries searched", flush=True)
with (HERE / "final_corpus_candidates.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(outrows[0]))
    w.writeheader()
    w.writerows(outrows)
print("Wrote", len(outrows), "candidate pairs")
