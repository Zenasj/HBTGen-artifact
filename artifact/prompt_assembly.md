# Fixed prompts and message assembly

The ten fixed prompt files below are the exact task instructions selected by
`hapfu_main.py` for the two compiler targets. The same text is used in the
paper's prompt appendix.

| Task | PyTorch | TensorFlow |
| --- | --- | --- |
| Model-pattern extraction | [`generate_feature_pytorch.md`](../src/cluster_and_feature_generate/generate_feature_pytorch.md) | [`generate_feature_tensorflow.md`](../src/cluster_and_feature_generate/generate_feature_tensorflow.md) |
| Invocation-pattern extraction | [`generate_invocation_feature_pytorch.md`](../src/cluster_and_feature_generate/generate_invocation_feature_pytorch.md) | [`generate_invocation_feature_tensorflow.md`](../src/cluster_and_feature_generate/generate_invocation_feature_tensorflow.md) |
| Model instantiation | [`generate_model_pytorch.md`](../src/generate_scripts/generate_model_pytorch.md) | [`generate_model_tensorflow.md`](../src/generate_scripts/generate_model_tensorflow.md) |
| Invocation/test instantiation | [`generate_trigger_pytorch.md`](../src/generate_scripts/generate_trigger_pytorch.md) | [`generate_trigger_tensorflow.md`](../src/generate_scripts/generate_trigger_tensorflow.md) |
| Test refinement | [`generate_enhancement_pytorch.md`](../src/generate_scripts/generate_enhancement_pytorch.md) | [`generate_enhancement_tensorflow.md`](../src/generate_scripts/generate_enhancement_tensorflow.md) |

`src/helper/llm_langchain_client.py` constructs each request in this order:

1. A system message: `You are an expert in deep learning and software engineering.`
2. A user message: `The following input consists of N chunk(s). Please read them in order and use all of them to answer the final instruction.` Here `N` is the number of chunks in the runtime input.
3. One user message per input chunk, in order: `[Chunk i/N]\n{chunk}` for `i = 1, ..., N`.
4. A final user message: `All chunks above contain the full input context. Now execute the following task based on all of them:\n\n{fixed_prompt}`. `{fixed_prompt}` is the full content of the selected file above.

The chunk messages carry runtime data, while the files above supply the fixed
task instructions. For extraction, the input contains the issue snippets associated with
the current cluster. For test generation, the input is assembled from the
sampled model and invocation patterns and, during refinement, the generated
test and its execution feedback. The code may split a long input into several
chunks before constructing the messages.

Within one generated test case, `src/generate_scripts/generate_scripts.py`
starts with an empty `conversation` list. It passes that list through model
instantiation, invocation/test instantiation, and any refinement calls. The
client inserts earlier user and assistant messages after the system message
and before the new input messages, then appends each successful exchange to
the list. A new test case starts with a new empty list. Pattern-extraction
calls use independent requests.

The executable implementation is in `hapfu_main.py`,
`src/generate_scripts/generate_scripts.py`, and
`src/helper/llm_langchain_client.py`.
