# RQ1 source-issue comparison audit

## Scope and present state

The paper's Table III states 63 reported bugs: 50 PyTorch and 13 TensorFlow.
It also states 59 confirmed bugs: 46 PyTorch and all 13 TensorFlow. The final
issue-report list does not identify which four PyTorch cases are outside the
confirmed set. The ledger therefore marks all PyTorch cases for case-level
confirmation review. A GitHub open/closed status or label is insufficient to
infer the paper's developer-confirmation criterion.

`case_ledger.csv` contains one row per reported issue and blank fields for the
required provenance and comparison evidence. It was generated reproducibly by
`build_ledger.py` from `issue_report/issue_report.md`; no X/Z assignments have
been made. This directory is excluded by the repository's `.gitignore`.

## Counting rule

Before counting, identify the exact 59 confirmed report IDs. For each, trace
the generating test to the sampled model and invocation patterns, and trace
those patterns to their original source-cluster issue IDs. Compare with *all*
those source issues, not merely a convenient example. Record the affected
compiler component, any fixing PR and changed function, and the triggering
condition, with citations or local paths in the corresponding evidence fields.
Classify X only if the stated component/function distinction is supported for
the entire source set. Otherwise classify Z only when component overlap and a
different triggering condition are both supported. Leave ambiguous cases
unassessed and revise the sentence if the categories do not partition 59.

Only after 59 assessed rows can Y be calculated as `100 * X / 59` and
`Z = 59 - X` verified. Table III's 30 fixed reports imply that at least 29
confirmed reports cannot be checked by a fixing-PR function unless a later
fixing PR is identified. Component comparison may still be possible.

## Evidence locations checked

- `issue_report/issue_report.md`: final issue links and labels, 63 entries.
- `HBTGen/tf/RQ1-BugSummary.tex`: aggregate 46 + 13 confirmed counts.
- `evaluate/issue/issue_report.json`: per-report code statistics, no source cluster.
- `evaluate/issue/{pytorch__pytorch,tensorflow__tensorflow}/*.md`: local GitHub
  issue copies; they describe reported symptoms but not generation provenance.
- `cluster/issues-with-labels/...`: historical cluster contents, but no
  association from final reported issue IDs to generated tests was found.
- `ablation_experiments/llm_backend/manifests/sampling_1000.json` has sampling
  IDs for a later ablation, not the original RQ1 campaign.

## Full-corpus screening performed

`retrieve_history.py` searched all 10,260 local PyTorch and 2,728 TensorFlow
code files, including extra retained files, and saved 15 code-similar
candidates per reported issue in `historical_candidates.csv`.
`retrieve_final_corpus.py` then searched **exactly** 10,214 PyTorch and 2,717
TensorFlow summaries in the final issue-collect corpus; its ranked candidates
are in `final_corpus_candidates.csv`. `search_anchors.py` additionally checked
one issue-specific API/feature anchor per reported issue across the same final
corpus and wrote `anchor_hits.csv`. These are retrieval indexes, not verdicts.
`manual_findings.md` contains direct comparisons of selected original issue
bodies and reproducer code. It records strong historical overlaps that make the
proposed all-59 X/Z partition especially risky. The raw corpus and all
intermediate candidate files remain available for further review.

`search_original_bodies.py` additionally searched the **full original issue
text** for all 12,931 final-corpus IDs, with no missing bodies. Its exact-name
screen in `original_body_anchor_hits.csv` has 8 reports whose selected
issue-specific anchor string never appears in the historical issue text and
55 whose anchor appears at least once (8/63 = 12.7%). The eight IDs are
PyTorch #156010, #159245, #160066, #161906, #163051, #172213 and TensorFlow
#100865, #100874. This is an *exact-string occurrence statistic*, not a
component-level novelty or trigger-condition judgment: an anchor may be an API,
an error phrase, or an internal function; the same issue can refer to a
related function under a different name. It must not be substituted for X/Y/Z
in the proposed manuscript sentence.

No exact X, Y, or Z is currently supported by these records. In particular,
the 63 final reports, 59 aggregate confirmations, and 30 aggregate fixes must
not be used to invent a partition of source-component novelty.
