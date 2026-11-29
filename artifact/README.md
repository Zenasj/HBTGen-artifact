# HBTGen artifact index

This directory indexes the public materials referenced by the manuscript. Paths
below are relative to the repository root.

| Manuscript material | Repository location |
| --- | --- |
| Final historical issue IDs (10,214 PyTorch; 2,717 TensorFlow) | [`artifact/historical_issue_ids.csv`](historical_issue_ids.csv) |
| Complete fixed prompts for both compilers | [Prompt and message guide](prompt_assembly.md) and the ten linked files under `src/` |
| Multi-turn message assembly format | [Prompt and message guide](prompt_assembly.md); implementation in `src/helper/llm_langchain_client.py` |
| Full issue-filter keyword lists | [`data/issue_filter_keywords.json`](../data/issue_filter_keywords.json) |
| Links to reported bugs and additional cases | [`issue_report/issue_report.md`](../issue_report/issue_report.md) |

The issue list was exported from the `issue_<ID>.py` files in the four
PyTorch/TensorFlow `crash` and `inconsistency` directories used for pattern
mining. The `category` column records the source directory. To regenerate the
CSV from the corresponding issue inputs:

```bash
python artifact/build_historical_issue_ids.py \
  --pytorch-root /path/to/issues-with-labels \
  --tensorflow-root /path/to/tf-issue-with-labels \
  --output artifact/historical_issue_ids.csv
```

The bug-report index links to 50 PyTorch and 13 TensorFlow reports from the
main evaluation, followed by the TVM and OneFlow exploratory reports.
