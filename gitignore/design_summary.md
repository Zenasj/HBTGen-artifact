# DL Compiler Pipeline 设计思路总结

> 本文是对当前 `DLcompiler-github` 工具及其原始参考工程的设计梳理。
> 本次仅新增本文件，没有修改现有代码、实验数据、日志或 JSON/CSV/图片输出。

## 1. 工具定位

该工具面向深度学习编译器测试生成，核心思想是把真实框架 Issue 中的代码和问题模式，逐步转换为可执行的测试程序：

```text
Issue 数据准备
    → 代码结构抽取与向量化
    → 降维、密度聚类、聚类特征总结
    → LLM 生成模型程序
    → LLM 生成触发器程序
    → 迭代增强并做 AST 稳定性检查
    → 执行触发器并由 LLM 分类 normal / abnormal
```

当前仓库把流程封装成统一 CLI，同时保留 PyTorch 和 TensorFlow 两套提示词，便于扩展更多编译器。

## 2. 输入数据与数据契约

原始参考工程 `/data/zyzhao/DLframework/issue-collect` 的基本产物是同一个 Issue 的三个同名文件：

```text
issue_<id>.py   # 可执行或经过清洗的 Issue 代码
issue_<id>.md   # Issue 正文、讨论和上下文
issue_<id>.txt  # LLM 提取出的单行摘要/特征
```

`issue-collect` 负责从 GitHub 获取 Issue、处理评论和代码、断点跳过已存在文件，并通过 LLM 将长 Issue 压缩为结构化摘要。历史实现对 GitHub 403/503 和网络异常提供重试及限流等待，因此数据准备阶段本质上是一个可恢复的离线数据构建过程。

当前仓库通常直接消费已经整理好的：

```text
data/<compiler>-issue/*.py
data/<compiler>-issue-abstract-result/*
```

为了保证后续映射，聚类 CSV 必须能把原始 Python 路径映射到整数 cluster label；生成阶段再根据这些 label 找回原始代码。

## 3. CLI 与整体编排

入口为 `hapfu_main.py`，通过 `RunMode`、`TargetCompiler` 和 `RunConfig` 将参数解析与执行逻辑分离：

| 模式 | 主要输入 | 主要处理 | 主要输出 |
| --- | --- | --- | --- |
| `abstract` | Issue Python 文件、encoder ID | AST 抽取、Transformer 编码、UMAP+DBSCAN | `*-vectors.pth`、聚类 CSV、图片 |
| `feature` | 聚类 CSV、Issue Python 文件、LLM 配置 | 按 label 汇总代码，生成 cluster markdown 和 trigger markdown | `*-<label>.md`、`*-<label>-trigger.md` |
| `script` | 聚类 markdown/CSV、LLM 配置 | 模型/触发器/增强/分类的增量循环 | `generate/<compiler>/...` 下的模型、触发器及分类结果 |

编排层的设计目标是：新增模式时只需扩展枚举、参数校验和 dispatch；重逻辑留在 `src/` 模块中。编译器相关差异主要通过目录命名和外部 markdown prompt 注入。

## 4. 抽象与向量化层

实现位于 `src/abstract/abstract.py`，其关键设计不是直接对完整文件编码，而是提供三种抽取策略：

1. `model_classes`：保留继承 `nn.Module`、`tf.keras.Model`、`keras.Model`、`Layer` 等基类的模型类；若没有匹配类，则退化为所有类。
2. `non_model_code`：保留模型类之外的顶层代码和辅助类；若没有模型类，则保留全部类。
3. `full_file`：编码完整 Python 文件。

默认使用 `model_classes`，意图降低 Issue 中无关脚本、运行器和日志代码对相似度的干扰。

编码流程为：遍历输入目录 → 读取 Python → AST 抽取 → tokenizer 编码 → Transformer 最后一层 hidden state → attention mask 加权平均池化 → 保存为 `torch.save({file_path: np.ndarray})`。模型、tokenizer 和设备在每个 encoder 上复用；设备默认为自动选择 CUDA，否则 CPU。

向量文件按 encoder 命名，例如：

```text
codellama-CodeLlama-7b-hf-vectors.pth
```

输出放在输入目录的兄弟目录 `<input>-abstract-result`，从而不污染原始 Issue 数据。

## 5. 聚类与特征层

实现位于 `src/cluster_and_feature_generate/cluster.py` 和 `generate_feature.py`。

### 5.1 向量清洗、降维与聚类

- 从 `.pth` 读取路径到 NumPy 向量的字典。
- 丢弃包含 NaN 或全零的向量。
- 支持 PCA/UMAP 降维，默认随机种子为 `42`。
- 支持 DBSCAN、HDBSCAN 和 KMeans；主 CLI 默认采用 UMAP 三维降维后 DBSCAN。
- DBSCAN/HDBSCAN 的噪声标签固定为 `-1`。
- 将 `filepath,label` 写入 CSV，并可保存二维/三维散点图。
- 内置 silhouette、ARI、homogeneity、completeness、V-measure 等指标，既可做无监督质量检查，也可在有真实标签时评估 encoder/聚类效果。

这里的“species”可以理解为一个 encoder+聚类方法产生的聚类结果目录。后续特征生成以 species 为边界，避免混合不同 encoder 的 label 空间。

### 5.2 聚类特征生成

`generate_feature.py` 先递归发现 CSV 并解析最大 label，再对每个 label：

1. 找到该 cluster 对应的原始 Python 文件。
2. 用 AST 将模型类代码和非模型代码分开。
3. 调用 `extract_api_operation_snippets` 提取更适合描述框架行为的 API 操作片段。
4. 将代码与 CSV 映射交给 compiler-specific prompt。
5. 保存 cluster feature markdown；可选地保存独立的 trigger markdown。

该阶段具有幂等设计：`skip_if_exists`、`overwrite` 和 trigger 文件的独立跳过开关可避免重复调用 LLM。

## 6. LLM 客户端与提示词策略

`src/helper/llm_langchain_client.py` 将 LLM 调用统一为 OpenAI-compatible Chat API：

- API key、model、base URL 和 temperature 从调用方传入。
- prompt 文件作为最终任务指令，代码/Issue 内容作为前置上下文。
- 优先使用 `tiktoken` 做 token-aware chunking；不可用时退化为字符切分。
- 通过编号 chunk 保持长输入顺序。
- LangChain 内部重试加上 tenacity 指数退避，适应长上下文和临时服务异常。
- LLM 输出中的第一个 fenced Python 块会被抽取；其余说明转成 Python 注释，保证输出仍可保存为 `.py`。

提示词被设计为外置 markdown，而不是硬编码在业务逻辑中。当前至少分为：聚类特征、模型生成、trigger 生成、增强和结果分类；PyTorch/TensorFlow 使用不同版本。

## 7. 测试程序生成与增量评估

实现位于 `src/generate_scripts/generate_scripts.py`，当前版本的顶层循环按 species 串行完成一条闭环：

```text
随机选择 1..N 个 cluster label
    → 合并 cluster markdown (+ trigger markdown)
    → 生成 model.py
    → 根据文件名回解析 species 与 labels
    → 从 CSV 找回对应原始代码
    → 生成 trigger.py
    → 最多若干次 LLM enhancement
    → AST dump 前后相同则认为稳定
    → 执行 trigger_known_bugs
    → LLM 输出 [normal] 或 [abnormal]
```

每轮使用时间戳目录保存中间产物，避免覆盖；模型文件名包含时间戳和 label 集合，触发器文件沿用模型关联信息。分类结果放到全局 `normal/<species>` 和 `abnormal/<species>` 目录，并保存 `.py` 与 `.md`（markdown 同时记录 LLM 判断和运行输出）。

脚本模式有两层停止条件：总轮数和每轮/整个循环的最大小时数。增强阶段使用 AST 解析结果判断是否稳定，分类阶段可按 `nvidia-smi` 选择空闲显存较多的 GPU。

## 8. 与原始 generate/evaluate 工程的关系

原始 `/data/zyzhao/DLframework/generate` 和 `/data/zyzhao/DLframework/evaluate` 体现了当前工具的演化来源：

- 早期生成流程按 `crash` 与 `inconsistency` 两类目录分别采样 cluster feature。
- 早期流程通常是“生成模型 → 生成已知 bug trigger → enhancement”，并使用 `find_max_version`、时间戳和版本后缀保留多个候选。
- 当前仓库将两类生成逻辑统一为 species 闭环；是否异常交给执行输出和 LLM 分类，而不是在生成目录阶段硬编码类别。
- 早期 evaluate 脚本包含真实运行、异常处理、子进程超时、signal 退出码检查和 coverage 汇总。
- `get_coverage.py` 通过复制 LCOV `index.html` 并解析 Lines/Functions/Branches 覆盖率形成时间序列表格。

因此，当前仓库更偏向“可复用生成管线”，原始 evaluate 工程则提供“生成结果如何落地验证”的参考。两者的边界应保持清晰：生成器负责产出和初步分类，框架运行器负责隔离执行、异常/signal 记录、差分结果和 coverage。

## 9. 产物组织建议

建议将每次实验视为一个不可变快照，至少保留：

```text
data/<compiler>-issue/                         # 原始/清洗后的 Issue 代码
data/<compiler>-issue-abstract-result/
  <encoder>-vectors.pth                        # 向量
  <encoder>-<method>-cluster_results.csv       # 文件到 label 的映射
  <encoder>-<method>-clusters.png              # 可视化
  <encoder>-<method>-<label>.md                # cluster 特征
  <encoder>-<method>-<label>-trigger.md        # trigger 特征
generate/<compiler>/<timestamp>/
  models/<species>/*.py
  bugs_trigger/<species>/*.py
generate/<compiler>/normal/<species>/*
generate/<compiler>/abnormal/<species>/*
```

运行环境、框架/encoder/LLM 版本、设备、随机种子、prompt 版本、异常栈和 signal 信息应与实验快照关联保存；这对复现实验和判断“LLM 变化还是聚类变化导致结果变化”很重要。

## 10. 当前设计的优点与边界

优点：

- 从真实 Issue 反向抽象测试模式，减少完全随机生成的无效样本。
- AST 抽取同时服务向量化、代码拼接和增强稳定性，结构信息利用较充分。
- CSV 保留原始路径到 cluster label 的可追溯关系。
- prompt 外置、compiler 参数化、CLI 分模式，便于替换模型和扩展框架。
- 输出尽量采用追加/跳过已有文件的方式，适合长时间增量运行。

边界与风险：

- UMAP+DBSCAN 对 `n_neighbors`、`min_dist`、`eps` 和输入规模敏感；聚类 label 不是跨实验稳定语义，不能直接比较 label 数字。
- 路径和文件名承担了较多元数据传递职责，移动或重命名产物可能导致 CSV/markdown/生成脚本无法回溯。
- LLM 的格式约束依赖 fenced code 和 `[normal]/[abnormal]` 标记，异常输出需要显式记录为失败样本，不能静默丢弃。
- 当前 CLI 的运行环境变量仍包含固定设备/临时目录配置，部署到其他机器前需要外部化。
- 向量化与生成是高耗时阶段；默认不应在验证文档时直接运行 GPU 或长时间 LLM 任务。
- 生成阶段的“分类为 abnormal”不等价于已确认编译器 bug，仍需要独立复现、差分 oracle、最小化和覆盖率验证。

## 11. 推荐的后续验证闭环

不改变现有工具结构的情况下，后续实验可以按以下顺序组织：

1. 固定 Issue 数据版本、encoder、聚类参数、LLM 参数和随机种子，生成一份基线快照。
2. 检查 CSV 路径是否全部存在，cluster markdown 是否能回溯到原始 Issue。
3. 对生成模型和 trigger 做静态语法检查，再进入框架运行器。
4. 运行时记录框架版本、设备、环境变量、stdout/stderr、异常栈、退出码和 signal。
5. 对 abnormal 候选做重复运行、差分验证和最小化；对 normal 候选也保留结果，避免选择偏差。
6. 汇总有效样本数、异常类型、重复率、每轮生成成本，以及 Lines/Functions/Branches coverage。

这样可以把“生成成功”“程序可执行”“触发异常”“确认新颖 bug”四个概念分开统计。

## 12. 相关实现索引

| 主题 | 当前仓库 | 原始参考 |
| --- | --- | --- |
| CLI 编排 | `hapfu_main.py` | `helper_main.py` 中的手工串联示例 |
| AST 抽取与向量化 | `src/abstract/abstract.py` | `cluster/encoder.py` |
| 降维与聚类 | `src/cluster_and_feature_generate/cluster.py` | `cluster/cluster.py` |
| 聚类特征 | `src/cluster_and_feature_generate/generate_feature.py` | `cluster/get_feature.py`、`cluster/prompt*.md` |
| LLM 调用 | `src/helper/llm_langchain_client.py` | `cluster/call_via_langchain.py` |
| 测试生成 | `src/generate_scripts/generate_scripts.py` | `generate/generate_from_feature*.py` |
| 执行分类 | `src/generate_scripts/generate_scripts.py` | `evaluate/evaluate_bug_trigger.py`、`evaluate/for_evaluate.py` |
| 覆盖率汇总 | 后续可接入 | `evaluate/get_coverage.py` |

