# RQ1 候选失败记录重建

此目录是从 `/data/zyzhao/DLframework/evaluate` 只读提取的审查索引，不是论文中的最终去重统计。运行 `python3 build_index.py` 可重新生成 `auto_abnormal_index.csv`。

筛选范围：PyTorch 的 `for_generate_test_bug_trigger`、TensorFlow 的 `tf_for_generate_test_bug_trigger`；两侧仅取 CodeLLaMA-7B/HDBSCAN 路径下的 `abnormal/*.md`，按文件名首个时间戳取 2025-08 至 2026-04。自动异常输出共 **1,096** 条，其中 PyTorch **367**（crash 189、inconsistency 178），TensorFlow **729**（crash 368、inconsistency 361）。全部有同名 `.py` 脚本和输出标记。

这些数字只是自动分类记录数。抽样可见部分记录来自脚本自身的 `BUG_TRIG` 断言，或环境与测试脚本错误；共有 **758** 条文本包含 `BUG_TRIG`。因此不能直接把 1,096 写成“候选失败数”。同一根因可能出现于多个分类输出，反过来相同错误首行也可能对应不同根因。

`auto_abnormal_index.csv` 的空白列用于逐条人工复核：先为同一发现填写 `manual_duplicate_group`，再在 `matched_known_issue` 记录历史或公开 issue 的 URL；`nightly_result` 记录重跑结果，`manual_disposition` 记录报告、已知变体、未复现、测试自身错误等去向。只有记录完整、核对这批自动分类输出是否覆盖 RQ1 全部候选并确认最终 63 个报告与之对应后，才能计算论文中的“候选失败→独立发现→匹配已知 issue”三项。当前本地没有保存这些逐项人工判定，索引列保持空白。
