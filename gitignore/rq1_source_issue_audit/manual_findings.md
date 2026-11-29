# Manual review notes (issue-text comparison)

These notes compare the *original issue bodies and reproducers*, beyond ranked
summary or code similarity. They are not a final X/Z partition.

GitHub's issue records show that the four historical issues #147071, #95857,
#88647, and tensorflow/tensorflow#57798 were closed before the May 1, 2025
corpus cutoff (March 2, 2025; November 28, 2023; November 11, 2024;
December 20, 2022, respectively). Closed status alone does not prove a fixing
PR or establish that a later observation is a new regression.

## High-risk historical overlap

| New report | Historical issue in final corpus | Evidence from both issue bodies | Review status |
|---|---|---|---|
| [PyTorch #160868](https://github.com/pytorch/pytorch/issues/160868) | [#147071](https://github.com/pytorch/pytorch/issues/147071) | Both call `torch.slice_copy` with `start=449`, `step=2**63-1`, input length 875, then `torch.reciprocal`; CPU Inductor segfaults and eager succeeds. The new issue wraps this in an `nn.Module` and adds an `aot_eager` control. | **Strong same-trigger overlap.** Do not count as a distinct historical trigger without a dated fix/regression explanation. |
| [PyTorch #159258](https://github.com/pytorch/pytorch/issues/159258) | [#95857](https://github.com/pytorch/pytorch/issues/95857) | Both attach `weakref.proxy(trainer)` to a model and run `torch.compile(model.log)` where `log` accesses `trainer.foo`. The old issue shows a wrong branch (`RuntimeError`), whereas the new one raises a guard-construction `TypeError`. | **Strong same-trigger-family overlap.** The failure mechanism differs, but the new issue does not establish a different triggering condition. |
| [PyTorch #157909](https://github.com/pytorch/pytorch/issues/157909) | [#88647](https://github.com/pytorch/pytorch/issues/88647) | Both use `F.conv_transpose2d` on `(1,1,2,2)` input/weight with `stride=2, padding=2`; GPU eager returns an empty tensor while CPU eager raises the same output-size error. The new report additionally tests `torch.compile(..., backend='cudagraphs', dynamic=True)`, which raises during fake-tensor evaluation. | **Exact historical input and eager discrepancy.** The new compiled-path observation may be additional, but the report repeats a known triggering configuration. |
| [TensorFlow #102383](https://github.com/tensorflow/tensorflow/issues/102383) | [#57798](https://github.com/tensorflow/tensorflow/issues/57798) | Both call `tf.raw_ops.UnsortedSegmentProd` with `num_segments=2**31`, causing an overflowed negative `work_element_count` and abort in `gpu_launch_config.h:129`. The historical script uses `@tf.function`; the new script invokes eagerly. | **Strong same-root-cause overlap.** Do not count as a distinct trigger solely because the outer wrapper differs. |

## Related but distinguishable conditions

| New report | Historical issue | Difference seen in the issue bodies | Review status |
|---|---|---|---|
| [TensorFlow #98283](https://github.com/tensorflow/tensorflow/issues/98283) | [#33550](https://github.com/tensorflow/tensorflow/issues/33550) | Both concern invalid `class_weight` keys in `model.fit`. The older issue says invalid keys are ignored with a `tf.data.Dataset` but an array pair raises `ValueError`; the newer report uses array inputs and says they are silently ignored. | Same API and symptom family, **different input path**. Whether this is a new root cause or a variant needs a fixing-PR/maintainer comparison. |
| [PyTorch #155091](https://github.com/pytorch/pytorch/issues/155091) | [#93838](https://github.com/pytorch/pytorch/issues/93838), [#83801](https://github.com/pytorch/pytorch/issues/83801) | The new report concerns a scripted model returning a dictionary and export guidance. #93838 concerns a dictionary *input* and tuple lowering; #83801 concerns a dictionary typed module attribute and `prim::Constant` export. | Same ONNX/JIT area, different described trigger and failure. |

## Potential overlap within newly reported issues

| Reports | Evidence | Review status |
|---|---|---|
| [TensorFlow #99385](https://github.com/tensorflow/tensorflow/issues/99385) and [#100872](https://github.com/tensorflow/tensorflow/issues/100872) | Both report an LSTM on GPU under `tf.function(jit_compile=True)` failing because `CudnnRNNV3` has no `XLA_GPU_JIT` kernel. #99385 also mentions GRU; #100872 uses TensorFlow 2.20 rather than 2.19. | **Likely same underlying limitation across versions.** A version change alone does not prove a distinct bug. |
| [PyTorch #162374](https://github.com/pytorch/pytorch/issues/162374) and [#162375](https://github.com/pytorch/pytorch/issues/162375) | Both use `pack_padded_sequence → GRU → pad_packed_sequence` under `torch.compile` and report a FakeTensor/data-allocation failure. The second report simplifies the model and enables `fullgraph=True`. | **Likely same failing path.** The simpler reproducer does not itself establish an independent defect. |

## Implication for the requested sentence

The proposed statement partitions all 59 confirmed bugs into X and Z and says
the latter have a **different triggering condition** from historical source
issues. The strong-overlap cases above cannot simply enter either category
without additional regression evidence. Both historical IDs are present in the
final 10,214/2,717 issue-summary directories. The 63-report audit may still
support a more limited count after case-level review, but a 59-case X+Z split
is not established by the present evidence.
