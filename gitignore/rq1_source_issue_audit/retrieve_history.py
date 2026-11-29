"""Rank full historical-code corpus against each reported reproducer.

Retrieval is for manual review only; similarity is not a bug-equivalence test.
"""

import csv
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE / "case_ledger.csv").open(encoding="utf-8")))
out = HERE / "historical_candidates.csv"

def normalize(text):
    text = re.sub(r"(?m)^\s*(?:#.*|from\s+\S+\s+import\s+.*|import\s+.*)$", " ", text)
    return text[:30000]

results = []
for compiler, dirname, reportdir in [
    ("PyTorch", "pytorch-issue", "pytorch__pytorch"),
    ("TensorFlow", "tensorflow-issue", "tensorflow__tensorflow"),
]:
    historical = sorted((ROOT / "data" / dirname).glob("issue_*.py"))
    current = [r for r in rows if r["compiler"] == compiler]
    queries = []
    for r in current:
        f = Path("/data/zyzhao/DLframework/evaluate/issue") / reportdir / "issues" / (r["issue_id"] + ".py")
        queries.append(normalize(f.read_text(encoding="utf-8", errors="replace")) if f.exists() else normalize(r["title"]))
    docs = [normalize(p.read_text(encoding="utf-8", errors="replace")) for p in historical]
    vec = TfidfVectorizer(token_pattern=r"(?u)\b[a-zA-Z_][\w.]{2,}\b", sublinear_tf=True, min_df=2, max_features=60000)
    matrix = vec.fit_transform(docs)
    scores = vec.transform(queries) @ matrix.T
    for r, query, score_vec in zip(current, queries, scores):
        arr = score_vec.toarray().ravel()
        top = arr.argsort()[-15:][::-1]
        qtokens = set(re.findall(r"\b[a-zA-Z_][\w.]{3,}\b", query.lower()))
        for rank, idx in enumerate(top, 1):
            hpath = historical[int(idx)]
            htokens = set(re.findall(r"\b[a-zA-Z_][\w.]{3,}\b", docs[int(idx)].lower()))
            overlap = sorted(qtokens & htokens, key=lambda t: (-len(t), t))[:25]
            results.append({
                "compiler": compiler,
                "reported_issue": r["issue_id"],
                "rank": rank,
                "historical_issue": hpath.stem.removeprefix("issue_"),
                "historical_path": str(hpath),
                "tfidf_cosine": f"{arr[int(idx)]:.6f}",
                "overlapping_tokens_sample": " ".join(overlap),
                "manual_same_component": "",
                "manual_same_trigger": "",
                "manual_notes": "",
            })
    print(compiler, len(historical), "historical scripts checked", len(current), "reports", flush=True)

with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
print("Wrote", len(results), "ranked candidate rows to", out)
