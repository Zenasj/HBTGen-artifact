# Historical issue candidates for manual review

The listed matches come from code similarity across all local issue scripts. They are **candidates**, not source-cluster provenance or bug-equivalence decisions.

## PyTorch #155091: `torch.jit.script` models with `Dict[str, Tensor]` return cannot be exported via `torch.onnx.export` without `dynamo=True`, and error message is unclear

- [32954](https://github.com/pytorch/pytorch/issues/32954) — similarity 0.328816: Can't use avg_pool2d with the default stride when converting to ONNX. [Summary] F.avg_pool2d at {stride unspecified (default to kernel size)} triggers {Crash};
- [147896](https://github.com/pytorch/pytorch/issues/147896) — similarity 0.326197: [ONNX] slice complex tensor needs implementation. [Summary] torch.ops.aten.slice.Tensor at complex tensor triggers Crash or exception;
- [101398](https://github.com/pytorch/pytorch/issues/101398) — similarity 0.321217: ONNX model different to pytorch and jit trace output. [Summary] torch.onnx.export at dummy_input (torch.ones((1, num_value))) triggers Result inconsistency;
- [32956](https://github.com/pytorch/pytorch/issues/32956) — similarity 0.319412: Slices don't work when converting to ONNX and using ONNX.js. [Summary] torch.Tensor.__getitem__ at tensor(1, 2) triggers Crash or exception;
- [107685](https://github.com/pytorch/pytorch/issues/107685) — similarity 0.312654: Error in ONNX during Export GLU with Opset 18. [Summary] torch.onnx.export at model with GLU function triggers Crash or exception;

## PyTorch #155190: Inconsistent behavior in `torch.export.export()` for empty forward functions with `*args` / `**kwargs`: one fails with `list index out of range`, the other succeeds

- [56339](https://github.com/pytorch/pytorch/issues/56339) — similarity 0.323716: Error in generating TorchScript: torch.jit.trace: 'Conv2dBottleneck' object has no attribute 'baseline_flops'. [Summary] torch.jit.trace at model containing Conv2dBottleneck triggers Crash or exception;
- [85591](https://github.com/pytorch/pytorch/issues/85591) — similarity 0.318476: Add BFloat16 dtype support for oneDNN Graph JIT fuser. [Summary] oneDNN Graph JIT fuser at BFloat16 dtype triggers Result inconsistency;
- [101960](https://github.com/pytorch/pytorch/issues/101960) — similarity 0.269787: trace model bug when out-operator has more than one output . [Summary] torch.cummax at out=(out_1, out_2) triggers Crash or exception;
- [103473](https://github.com/pytorch/pytorch/issues/103473) — similarity 0.257876: Error encountered when tracing model with Dynamo_Functorch for export with trilinear interpolation. [Summary] torch.nn.functional.interpolate at symbolic tensor triggers Crash or exception;
- [112745](https://github.com/pytorch/pytorch/issues/112745) — similarity 0.246690: torch._dynamo.export raises Unexpected type in sourceless builder <class 'nemo.core.neural_types.elements.VoidType'> for torchaudio model. [Summary] torch._dynamo.export at torchaudio model triggers Crash or exception;

## PyTorch #155309: `torch.export.export()` fails on GPU with LSTM model: "Cannot access data pointer of Tensor"

- [116925](https://github.com/pytorch/pytorch/issues/116925) — similarity 0.319321: Bfloat16 operation not working on LSTM.. [Summary] torch.nn.modules.rnn.LSTM.forward at CUDA tensor with dtype BFloat16 triggers Crash or exception;
- [95741](https://github.com/pytorch/pytorch/issues/95741) — similarity 0.311230: [local issue text missing]. [Summary] torch._dynamo.export at implicit inputs triggers Result inconsistency;
- [104294](https://github.com/pytorch/pytorch/issues/104294) — similarity 0.311230: Add torch.export passrate for TB_HF_TIMM benchmarks. [Summary] torch.export at TB/HF/TIMM benchmarks triggers Result inconsistency;
- [101935](https://github.com/pytorch/pytorch/issues/101935) — similarity 0.294504: LSTM Doesn't work on GPU - NotImplementedError: Could not run 'aten::mkldnn_rnn_layer' with arguments from the 'CUDA' backend.. [Summary] torch.nn.LSTM at CPU input triggers Crash or exception;
- [6421](https://github.com/pytorch/pytorch/issues/6421) — similarity 0.293356: [PyTorch]nn.LSTM.cuda() leads to CuDNNError: 8 when adding dropout parameter. [Summary] nn.LSTM at dropout parameter triggers Crash or exception;

## PyTorch #155688: `torch.compile(..., mode="max-autotune")` fails with `TypeError: Expected a number but got Identity` under `torch.no_grad()`

- [125804](https://github.com/pytorch/pytorch/issues/125804) — similarity 0.312113: torch.compile crash - Aborted  exit code 134. [Summary] torch.compile at CUDA graph creation triggers Crash or exception;
- [101449](https://github.com/pytorch/pytorch/issues/101449) — similarity 0.308633: Fused Adam on large model gives CUDA error: an illegal memory access was encountered. [Summary] torch.optim.Adam at large model (3B or 4B parameters) triggers Crash or exception;
- [16110](https://github.com/pytorch/pytorch/issues/16110) — similarity 0.286446: add if in register_buffer like register_parameters. [Summary] register_buffer at {unknown input} triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.269193: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;
- [105113](https://github.com/pytorch/pytorch/issues/105113) — similarity 0.264057: RuntimeError with AdaptiveMaxPool3d in certain conditions. [Summary] torch.nn.AdaptiveMaxPool3d at output_size with zero dimensions triggers Crash or exception;

## PyTorch #155798: `nn.RNN(...).to('cuda')` fails with `cuDNN error: CUDNN_STATUS_BAD_PARAM` on GPU, but works on CPU

- [101935](https://github.com/pytorch/pytorch/issues/101935) — similarity 0.605055: LSTM Doesn't work on GPU - NotImplementedError: Could not run 'aten::mkldnn_rnn_layer' with arguments from the 'CUDA' backend.. [Summary] torch.nn.LSTM at CPU input triggers Crash or exception;
- [148641](https://github.com/pytorch/pytorch/issues/148641) — similarity 0.479796: Fix torch.utils.checkpoint import error. [Summary] torch.utils.checkpoint.checkpoint at {unknown input} triggers {Crash or exception;}
- [41363](https://github.com/pytorch/pytorch/issues/41363) — similarity 0.469200: Possible bug in rnn.py. [Summary] {torch.nn.RNN.forward} at {dtype=torch.float64 tensor} triggers {Crash or exception;}
- [105113](https://github.com/pytorch/pytorch/issues/105113) — similarity 0.449674: RuntimeError with AdaptiveMaxPool3d in certain conditions. [Summary] torch.nn.AdaptiveMaxPool3d at output_size with zero dimensions triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.411231: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;

## PyTorch #156010: `torch.prod` or `torch.special.entr` triggers `CUDA driver error: invalid argument` on GPU unless kernel cache is cleared

- [103875](https://github.com/pytorch/pytorch/issues/103875) — similarity 0.385518: torchinductor does not handle well `Tensor.squeeze` with tuple dim argument. [Summary] torch.Tensor.squeeze at tuple dim argument triggers Crash or exception;
- [105113](https://github.com/pytorch/pytorch/issues/105113) — similarity 0.383050: RuntimeError with AdaptiveMaxPool3d in certain conditions. [Summary] torch.nn.AdaptiveMaxPool3d at output_size with zero dimensions triggers Crash or exception;
- [85728](https://github.com/pytorch/pytorch/issues/85728) — similarity 0.375712: `torch.nn.BCELoss` triggers CUDA error: device-side assert triggered when inputs are negative. [Summary] torch.nn.BCELoss at inputs outside [0,1] triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.373815: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;
- [26893](https://github.com/pytorch/pytorch/issues/26893) — similarity 0.363482: onnx export: einsum not supported. [Summary] torch.einsum at {unknown input} triggers Crash or exception;

## PyTorch #156167: `torch.export` fails with `KeyError` when `BatchNorm.running_mean` is read and modified, even when shape/value is unchanged

- [68178](https://github.com/pytorch/pytorch/issues/68178) — similarity 0.419032: fx quant: fix bug with fusion on a module used by multiple nodes. [Summary] torch.fx.quantization.fuse_fx at modules with multiple uses triggers Result inconsistency;
- [99629](https://github.com/pytorch/pytorch/issues/99629) — similarity 0.396494: [torch.compile] ShapeProp error for conv. [Summary] torch.compile at Model with Conv2d(dtype=torch.bfloat16) triggers Result inconsistency;
- [45834](https://github.com/pytorch/pytorch/issues/45834) — similarity 0.388176: Uninitialised buffers don't show up in `state_dict()`. [Summary] state_dict() at uninitialised buffers (None) triggers Result inconsistency;
- [102857](https://github.com/pytorch/pytorch/issues/102857) — similarity 0.365669: AttributeError when attempting  to remove inductor buffers twice. [Summary] V.graph.scheduler.remove_kernel_local_buffers() at "REMOVED" buffers triggers Crash or exception;
- [71259](https://github.com/pytorch/pytorch/issues/71259) — similarity 0.364613: fix conv+bn folding issue when bn hasn't running states. [Summary] torch.nn.utils.fusion.fuse_conv_bn_eval at BatchNorm2d (track_running_stats=False) triggers Crash or exception;

## PyTorch #156301: `torch.compile(..., mode="max-autotune", dynamic=True)` causes small but nonzero output mismatch with `nn.Conv2d` compared to eager output

- [135636](https://github.com/pytorch/pytorch/issues/135636) — similarity 0.554578: Inline of strided conv cause continuous recompilations with torch 2.4. [Summary] torch.compile at strided convolution input on CUDA with dynamic=True triggers Crash or exception;
- [99568](https://github.com/pytorch/pytorch/issues/99568) — similarity 0.393102: [torch.compile] could not create a descriptor for a dilated convolution forward propagation primitive. [Summary] torch.compile at dilated convolution forward triggers Crash or exception;
- [105113](https://github.com/pytorch/pytorch/issues/105113) — similarity 0.386678: RuntimeError with AdaptiveMaxPool3d in certain conditions. [Summary] torch.nn.AdaptiveMaxPool3d at output_size with zero dimensions triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.382415: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;
- [99842](https://github.com/pytorch/pytorch/issues/99842) — similarity 0.365887: [torch.compile] raises error that `the MutationLayout's real layout shouldn't be FlexibleLayout`. [Summary] torch.compile at input with MutationLayout's real layout as FlexibleLayout triggers Crash or exception;

## PyTorch #156304: `torch.compile(fullgraph=True, options=...)` fails with `NoValidChoicesError` on simple `Conv2d` model, but gives no actionable trace

- [135636](https://github.com/pytorch/pytorch/issues/135636) — similarity 0.471611: Inline of strided conv cause continuous recompilations with torch 2.4. [Summary] torch.compile at strided convolution input on CUDA with dynamic=True triggers Crash or exception;
- [105113](https://github.com/pytorch/pytorch/issues/105113) — similarity 0.340577: RuntimeError with AdaptiveMaxPool3d in certain conditions. [Summary] torch.nn.AdaptiveMaxPool3d at output_size with zero dimensions triggers Crash or exception;
- [26893](https://github.com/pytorch/pytorch/issues/26893) — similarity 0.338643: onnx export: einsum not supported. [Summary] torch.einsum at {unknown input} triggers Crash or exception;
- [35285](https://github.com/pytorch/pytorch/issues/35285) — similarity 0.325294: Wrong scopeName of exported onnx graph when there is slice operation. [Summary] torch.onnx.export at {model containing slice operations} triggers {Result inconsistency;}
- [151523](https://github.com/pytorch/pytorch/issues/151523) — similarity 0.316325: [inductor] [cpu] `nn.Conv2d-F.hardshrink-.view-torch.mv` throws `CppCompileError` on CPU inductor. [Summary] torch.compile at {unknown input} triggers Crash or exception;

## PyTorch #156955: `torch.jit.load()` crashes with C++ `c10::Error` if file system is full (no graceful handling)

- [13744](https://github.com/pytorch/pytorch/issues/13744) — similarity 0.370175: [local issue text missing]. [Summary] torch.onnx.export_to_pretty_string at loaded models with nn.LogSoftmax/Softmax layers triggers Crash or exception;
- [137476](https://github.com/pytorch/pytorch/issues/137476) — similarity 0.323094: torch.compile graph break: torch._dynamo.exc.Unsupported: __self__ mismatch for bound method. [Summary] torch.compile at PatchedMyModule (with copied methods) triggers Crash or exception;
- [110803](https://github.com/pytorch/pytorch/issues/110803) — similarity 0.291460: Toggling model.train() causes guard failures every time. [Summary] torch.compile at model with changing training mode triggers Result inconsistency;
- [149281](https://github.com/pytorch/pytorch/issues/149281) — similarity 0.289060: "Significant" Numerical differences for different tensor shapes in CUDA. [Summary] torch.nn.Linear at tensor with shape (sequence_size, env_size, input_dim) triggers Result inconsistency;
- [31960](https://github.com/pytorch/pytorch/issues/31960) — similarity 0.286724: [libtorch, jit] Unexpected right-hand found in assignment in class body. This is not yet supported.. [Summary] torch::jit::load at modules with Final fields triggers Crash or exception;

## PyTorch #157909: Inconsistent behavior between eager and compiled mode for `F.conv_transpose2d`

- [69903](https://github.com/pytorch/pytorch/issues/69903) — similarity 0.374057: RuntimeError: UNSUPPORTED DTYPE. [Summary] torch.jit.trace at bfloat16 input triggers Crash or exception;
- [135636](https://github.com/pytorch/pytorch/issues/135636) — similarity 0.372700: Inline of strided conv cause continuous recompilations with torch 2.4. [Summary] torch.compile at strided convolution input on CUDA with dynamic=True triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.345390: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;
- [120914](https://github.com/pytorch/pytorch/issues/120914) — similarity 0.327355: Module parametrization doesn't trace correctly in Dynamo. [Summary] register_parametrization at module parameter triggers Crash or exception;
- [148152](https://github.com/pytorch/pytorch/issues/148152) — similarity 0.327201: [inductor] `F.fractional_max_pool2d` throws `LoweringException: ZeroDivisionError: division by zero` while eager passes the check. [Summary] F.fractional_max_pool2d at input tensor(1, 1, 6, 6) with kernel_size=3 and output_size=(1, 1) triggers Crash or exception;

## PyTorch #157998: Question: Is it expected that `QuantStub` and `DeQuantStub` are skipped in `torch.compile`?

- [135636](https://github.com/pytorch/pytorch/issues/135636) — similarity 0.485944: Inline of strided conv cause continuous recompilations with torch 2.4. [Summary] torch.compile at strided convolution input on CUDA with dynamic=True triggers Crash or exception;
- [43394](https://github.com/pytorch/pytorch/issues/43394) — similarity 0.456746: Quantization - Missing operation nn.ConstantPad2d. [Summary] nn.ConstantPad2d at {unknown input} triggers Crash or exception;
- [99568](https://github.com/pytorch/pytorch/issues/99568) — similarity 0.377655: [torch.compile] could not create a descriptor for a dilated convolution forward propagation primitive. [Summary] torch.compile at dilated convolution forward triggers Crash or exception;
- [99842](https://github.com/pytorch/pytorch/issues/99842) — similarity 0.355238: [torch.compile] raises error that `the MutationLayout's real layout shouldn't be FlexibleLayout`. [Summary] torch.compile at input with MutationLayout's real layout as FlexibleLayout triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.342646: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;

## PyTorch #158007: `torch.compile` cannot compile a model with a basic `LSTM`, even on latest main

- [23930](https://github.com/pytorch/pytorch/issues/23930) — similarity 0.503104: forward_packed operator in LSTM not supported by jit scriptmodule. [Summary] torch.nn.LSTM.forward at Tensor triggers Crash or exception;
- [24235](https://github.com/pytorch/pytorch/issues/24235) — similarity 0.437214: [ONNX] Can't export LSTM. [Summary] torch.onnx.export at ScriptModule with non-tensor attributes (e.g., bool) triggers Crash or exception;
- [24473](https://github.com/pytorch/pytorch/issues/24473) — similarity 0.391039: Error while loading lstm model from libtorch. [Summary] torch.jit.load at model file triggers Crash or exception;
- [101935](https://github.com/pytorch/pytorch/issues/101935) — similarity 0.335169: LSTM Doesn't work on GPU - NotImplementedError: Could not run 'aten::mkldnn_rnn_layer' with arguments from the 'CUDA' backend.. [Summary] torch.nn.LSTM at CPU input triggers Crash or exception;
- [28306](https://github.com/pytorch/pytorch/issues/28306) — similarity 0.332558: Torch ONNX export broken for RandomUniform and RandomUniformLike. [Summary] torch.onnx.export at RandomUniform and RandomUniformLike operations triggers Crash or exception;

## PyTorch #158530: `torch.compile` leads to numeric mismatch compared to `float64` eager baseline

- [94703](https://github.com/pytorch/pytorch/issues/94703) — similarity 0.492241: why the output shape can't be infered in the exported in the onnx graph when registering a custome operator by the Function class . [Summary] MyStrangeOp.symbolic at (input, weight, bias, float_attr_f, int_attr_i) triggers Result inconsistency;
- [67551](https://github.com/pytorch/pytorch/issues/67551) — similarity 0.462084: Using nn.Conv2d with padding="same" supports a stride of 2, however it currently fails due to an error message. [Summary] torch.nn.Conv2d at padding='same' and stride != 1 triggers Crash or exception;
- [117033](https://github.com/pytorch/pytorch/issues/117033) — similarity 0.449712: IndexError from torch._dynamo.export when using module with 2 convolutions. [Summary] torch._dynamo.export at module with 2 convolutions triggers Crash or exception;
- [71062](https://github.com/pytorch/pytorch/issues/71062) — similarity 0.449454: RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.. [Summary] torch.nn.utils.parametrize.cached at parametrized modules with reused weights in multi-GPU training triggers Crash or exception;
- [69673](https://github.com/pytorch/pytorch/issues/69673) — similarity 0.408533: [torch.onnx.export] Some operations were disappeared when converting pytorch model to onnx model by torch.onnx.export. [Summary] torch.onnx.export at models using class variables with operations detached from output tensor triggers Result inconsistency;

## PyTorch #158544: Bug or Precision Tradeoff? Small `torch.compile` Mismatch with `max-autotune-no-cudagraphs` on CUDA

- [16097](https://github.com/pytorch/pytorch/issues/16097) — similarity 0.338411: jit tracing typecheck. [Summary] torch.jit.trace at dict triggers Crash or exception;
- [71259](https://github.com/pytorch/pytorch/issues/71259) — similarity 0.324665: fix conv+bn folding issue when bn hasn't running states. [Summary] torch.nn.utils.fusion.fuse_conv_bn_eval at BatchNorm2d (track_running_stats=False) triggers Crash or exception;
- [132030](https://github.com/pytorch/pytorch/issues/132030) — similarity 0.301761: torch.onnx.is_in_onnx_export(): RuntimeError: 0 INTERNAL ASSERT FAILED at ".._torch_csrc_jit_ir_alias_analysis.cpp":608, please report a bug to PyTorch. We don't have an op for aten::mul but it isn't a special case.. [Summary] torch.onnx.export at boolean and tensor multiplication triggers Crash or exception;
- [68178](https://github.com/pytorch/pytorch/issues/68178) — similarity 0.297405: fx quant: fix bug with fusion on a module used by multiple nodes. [Summary] torch.fx.quantization.fuse_fx at modules with multiple uses triggers Result inconsistency;
- [125804](https://github.com/pytorch/pytorch/issues/125804) — similarity 0.286838: torch.compile crash - Aborted  exit code 134. [Summary] torch.compile at CUDA graph creation triggers Crash or exception;

## PyTorch #159133: Inconsistent Error Message for Cross-Device Input in torch.compile

- [144462](https://github.com/pytorch/pytorch/issues/144462) — similarity 0.402883: [Inductor][GPU] Input is padded with incorrect value when executing `torch.nn.functional.pad` on gpu. [Summary] torch.nn.functional.pad at one-element tensor on GPU triggers Result inconsistency;
- [125804](https://github.com/pytorch/pytorch/issues/125804) — similarity 0.354008: torch.compile crash - Aborted  exit code 134. [Summary] torch.compile at CUDA graph creation triggers Crash or exception;
- [98849](https://github.com/pytorch/pytorch/issues/98849) — similarity 0.342057: debug_wrapper raised RuntimeError: Cannot call sizes() on tensor with symbolic sizes_strides. [Summary] torch.nn.Dropout at tensor with symbolic sizes/strides triggers Crash or exception;
- [116848](https://github.com/pytorch/pytorch/issues/116848) — similarity 0.336982: Starting on 11_21 nightlies with inference_mode() gives black images using diffusers SD. [Summary] {F.interpolate} at {tensor with nearest mode interpolation} triggers {Result inconsistency;}
- [114059](https://github.com/pytorch/pytorch/issues/114059) — similarity 0.334430: [dynamo] Cacheing issue with nopython. [Summary] torch.compile at function with graph_break() triggers Result inconsistency;

## PyTorch #159139: `torch.compile(nn.ModuleList())` changes `bool()` behavior

- [110941](https://github.com/pytorch/pytorch/issues/110941) — similarity 0.305557: Noisy warnings from broadcasting in boolean operations. [Summary] torch.logical_and at boolean tensors with broadcastable shapes triggers Result inconsistency;
- [91620](https://github.com/pytorch/pytorch/issues/91620) — similarity 0.278588: Apple M1 (mps backend): torch.eye not working with dtype=bool in device="mps". [Summary] torch.eye at dtype=bool triggers Crash or exception;
- [102315](https://github.com/pytorch/pytorch/issues/102315) — similarity 0.265179: [torch.compile] ModuleList does not correctly test for truth. [Summary] torch.compile at empty torch.nn.ModuleList triggers Result inconsistency;
- [93249](https://github.com/pytorch/pytorch/issues/93249) — similarity 0.264506: `min` reduction on float16 tensor failed on certain shapes. [Summary] torch.min at float16 tensor triggers Crash or exception;
- [151650](https://github.com/pytorch/pytorch/issues/151650) — similarity 0.258850: [Inductor] Error getting cuda arch: Torch not compiled with CUDA enabled. [Summary] torch.compile at backend='inductor' in non-CUDA environment triggers Crash or exception;

## PyTorch #159245: Bug: `torch.compile` triggers C++ compile error due to conflicting declaration in generated `.cpp` code

- [28411](https://github.com/pytorch/pytorch/issues/28411) — similarity 0.392343: torch.jit.script and inheritance. [Summary] torch.jit.script at inheritance from torch.nn.Sequential triggers {Result inconsistency;}
- [68178](https://github.com/pytorch/pytorch/issues/68178) — similarity 0.361948: fx quant: fix bug with fusion on a module used by multiple nodes. [Summary] torch.fx.quantization.fuse_fx at modules with multiple uses triggers Result inconsistency;
- [18169](https://github.com/pytorch/pytorch/issues/18169) — similarity 0.347117: Gradients blowing up when F.dropout is used with Conv1D. [Summary] F.dropout at output of Conv1D layer triggers Result inconsistency;
- [76726](https://github.com/pytorch/pytorch/issues/76726) — similarity 0.334680: Torchscript model Runtime Error after quantization. [Summary] torch.ops.quantized.batch_norm2d at {unknown input} triggers Crash or exception;
- [89330](https://github.com/pytorch/pytorch/issues/89330) — similarity 0.332845: Special-case fsdp wrapped modules to be Unspecialized. [Summary] {dynamo.NNModuleVariable} at {FSDP-wrapped nn.Modules} triggers {Result inconsistency;}

## PyTorch #159258: `torch.compile` crashes when accessing a `weakref.proxy` inside a compiled method

- [95857](https://github.com/pytorch/pytorch/issues/95857) — similarity 0.763204: weakref.proxy issue with torch.compile. [Summary] torch.compile at method using weakref.proxy triggers Crash or exception;
- [102329](https://github.com/pytorch/pytorch/issues/102329) — similarity 0.386520: [torch.compile] Dynamo passes wrong number of arguments to instance attribute function *args. [Summary] torch.compile at vararg function stored as class instance attribute triggers Result inconsistency;
- [101102](https://github.com/pytorch/pytorch/issues/101102) — similarity 0.360361: [Dynamo] UnspecializedNNModuleVariable side effect bug. [Summary] torch.compile at creation of nn.Module (Dropout) inside forward method triggers Crash or exception;
- [101027](https://github.com/pytorch/pytorch/issues/101027) — similarity 0.350680: Compiled Graph Cache for Inductor. [Summary] CompiledGraphCache at FX graph nodes triggers Result inconsistency;
- [52106](https://github.com/pytorch/pytorch/issues/52106) — similarity 0.339094: jit.script crashes when type annotation `Dict[str, object]`. [Summary] torch.jit.script at Dict[str, object] triggers Crash or exception;

## PyTorch #159353: torch.cond triggers shape mismatch with linear layer when nested in custom model

- [137476](https://github.com/pytorch/pytorch/issues/137476) — similarity 0.326214: torch.compile graph break: torch._dynamo.exc.Unsupported: __self__ mismatch for bound method. [Summary] torch.compile at PatchedMyModule (with copied methods) triggers Crash or exception;
- [120759](https://github.com/pytorch/pytorch/issues/120759) — similarity 0.298574: [torch.compile] `torch.compile` surfaces `grad_input must be contiguous` error in `nll_loss2d_backward`. [Summary] torch.compile at 4D tensor input triggers Crash or exception;
- [68934](https://github.com/pytorch/pytorch/issues/68934) — similarity 0.298537: The dim is not checked strictly for a model in GPU. [Summary] nn.Linear at tensor with shape [16, 522] triggers Result inconsistency;
- [120160](https://github.com/pytorch/pytorch/issues/120160) — similarity 0.281649: AOTAutograd does not fully decompose the `torch.cond` subgraphs. [Summary] torch.cond at subgraphs with non-decomposed ops triggers Crash or exception;
- [149281](https://github.com/pytorch/pytorch/issues/149281) — similarity 0.264494: "Significant" Numerical differences for different tensor shapes in CUDA. [Summary] torch.nn.Linear at tensor with shape (sequence_size, env_size, input_dim) triggers Result inconsistency;

## PyTorch #159460: `torch.compile` fails with `InternalTorchDynamoError` when module defines attribute named `parameters = None`

- [92324](https://github.com/pytorch/pytorch/issues/92324) — similarity 0.333926: `torch.compile` failed on `torch.add` with a constant python number. [Summary] torch.add at Python float constant triggers Crash or exception;
- [24164](https://github.com/pytorch/pytorch/issues/24164) — similarity 0.329709: `torch.jit.script` is unable to parse comment. [Summary] torch.jit.script at comment containing "→" triggers Crash or exception;
- [26893](https://github.com/pytorch/pytorch/issues/26893) — similarity 0.328887: onnx export: einsum not supported. [Summary] torch.einsum at {unknown input} triggers Crash or exception;
- [101027](https://github.com/pytorch/pytorch/issues/101027) — similarity 0.326881: Compiled Graph Cache for Inductor. [Summary] CompiledGraphCache at FX graph nodes triggers Result inconsistency;
- [135636](https://github.com/pytorch/pytorch/issues/135636) — similarity 0.324011: Inline of strided conv cause continuous recompilations with torch 2.4. [Summary] torch.compile at strided convolution input on CUDA with dynamic=True triggers Crash or exception;

## PyTorch #159852: `torch.cond()` behaves inconsistently when using symbolic predicate

- [99401](https://github.com/pytorch/pytorch/issues/99401) — similarity 0.547181: Support `cond` branches that reference variables defined in an outer scope. [Summary] torch.cond at variables from outer scope triggers Crash or exception;
- [120160](https://github.com/pytorch/pytorch/issues/120160) — similarity 0.515228: AOTAutograd does not fully decompose the `torch.cond` subgraphs. [Summary] torch.cond at subgraphs with non-decomposed ops triggers Crash or exception;
- [98844](https://github.com/pytorch/pytorch/issues/98844) — similarity 0.509722: [PT2] Some errors with `cond` and `torch.compile`. [Summary] cond at {unknown input} triggers Crash or exception;
- [138664](https://github.com/pytorch/pytorch/issues/138664) — similarity 0.471739: torch.cond would fail on eager mode. [Summary] torch.cond at functions returning Python scalars via .item() triggers Crash or exception;
- [92561](https://github.com/pytorch/pytorch/issues/92561) — similarity 0.461702: Spurious side effect diff when cond branches call different functions in outer scope. [Summary] torch._dynamo.cond at branches with differing outer function references triggers Crash or exception;

## PyTorch #160066: `torch.compile` crashes on model exported via `torch.export`, with lifted constant from cache tensor

- [126524](https://github.com/pytorch/pytorch/issues/126524) — similarity 0.445330: torch.roll converts nn.Parameter into regular torch.Tensor. [Summary] torch.roll at nn.Parameter triggers Crash or exception;
- [79870](https://github.com/pytorch/pytorch/issues/79870) — similarity 0.412215: Error using JIT with internal pytorch function dataloader.py. [Summary] torch.utils.data.DataLoader at (TensorDataset, batch_size, shuffle) triggers Crash or exception;
- [129029](https://github.com/pytorch/pytorch/issues/129029) — similarity 0.271965:  nn.Linear outputs differ on the same input tensor. [Summary] nn.Linear at output tensor from first linear layer triggers Result inconsistency;
- [101027](https://github.com/pytorch/pytorch/issues/101027) — similarity 0.241799: Compiled Graph Cache for Inductor. [Summary] CompiledGraphCache at FX graph nodes triggers Result inconsistency;
- [141564](https://github.com/pytorch/pytorch/issues/141564) — similarity 0.240985: torch.fx.symbolic_trace does not support dynamic constructs. [Summary] torch.fx.symbolic_trace at dynamic constructs triggers Crash or exception;

## PyTorch #160241: `torch.export.export` fails when model is in `eval()` mode due to `torch.typename` being skipped by Dynamo

- [40193](https://github.com/pytorch/pytorch/issues/40193) — similarity 0.657776: Trying to implement DropConnect (Wan et. al, 2013) in PyTorch 1.5. [Summary] torch.nn.RNNBase.flatten_parameters at modified LSTM weights triggers Result inconsistency;
- [32346](https://github.com/pytorch/pytorch/issues/32346) — similarity 0.614001: Pytorch 1.4.0 weight drop - 'LSTM' object has no attribute 'weight_hh_l0'. [Summary] torch.nn.modules.rnn.RNNBase._apply at LSTM with renamed parameters triggers Crash or exception;
- [32929](https://github.com/pytorch/pytorch/issues/32929) — similarity 0.580007: If .cuda() or .cpu() used, Weight Drop gives - RuntimeError: MatrixRef: ArrayRef size 3 not divisible by stride 4. [Summary] WeightDrop at device placement (cuda/cpu) triggers Crash or exception;
- [38198](https://github.com/pytorch/pytorch/issues/38198) — similarity 0.441751: ValueError: can't optimize a non-leaf Tensor. [Summary] F.dropout at weight tensor (module parameter) triggers Crash or exception;
- [81384](https://github.com/pytorch/pytorch/issues/81384) — similarity 0.346558: Inconsistent results between CPU and MPS on MLP.. [Summary] torch.add at 3D tensors triggers Result inconsistency;

## PyTorch #160242: `torch.compile` produces output mismatch vs eager float64 for some seeds

- [150387](https://github.com/pytorch/pytorch/issues/150387) — similarity 0.303776: Inconsistent results with PyTorch DeepLabV3 model even after fixing random seeds. [Summary] {forward} at {input tensor} triggers {Result inconsistency;}
- [61844](https://github.com/pytorch/pytorch/issues/61844) — similarity 0.259052: RFC: retire `torch.testing.assert_allclose` in favor of `torch.testing.assert_close`. [Summary] torch.testing.assert_allclose at {unknown input} triggers Result inconsistency;
- [105623](https://github.com/pytorch/pytorch/issues/105623) — similarity 0.241600: [local issue text missing]. [Summary] torch.testing.assert_close at {CPU device parameter} triggers {Result inconsistency;}
- [18652](https://github.com/pytorch/pytorch/issues/18652) — similarity 0.239052: [local issue text missing]. [Summary] torch.nn.Conv1d at large kernel sizes (20+) with padding triggers Crash or exception;
- [11670](https://github.com/pytorch/pytorch/issues/11670) — similarity 0.234900: ONNX export issue (To CoreML). [Summary] torch.onnx.export at x.view(x.size()) triggers Crash or exception;

## PyTorch #160391: `torch.compile` backward pass fails with `AssertionError` in Inductor C++ codegen when model returns tuple outputs

- [38469](https://github.com/pytorch/pytorch/issues/38469) — similarity 0.607907: [Help] Runtime error: shape is invalid for input. [Summary] view() at tensor with size 384 triggers Result inconsistency;
- [25704](https://github.com/pytorch/pytorch/issues/25704) — similarity 0.588529: Loss is not converging in pytorch, but does in tensorflow. [Summary] torch.optim.RMSprop at model parameters triggers Result inconsistency;
- [37213](https://github.com/pytorch/pytorch/issues/37213) — similarity 0.488228: Failed internal assertion with `torch::pickle_load` in LibTorch 1.5.0. [Summary] torch::pickle_load at model state_dict input triggers Crash or exception;
- [97951](https://github.com/pytorch/pytorch/issues/97951) — similarity 0.485301: with torch.device("meta") get Error. [Summary] torch.device at "meta" triggers Crash or exception;
- [39135](https://github.com/pytorch/pytorch/issues/39135) — similarity 0.479755: RuntimeError: Given groups=1, weight of size 16 6 5 5, expected input[6, 16, 2, 2] to have 6 channels, but got 16 channels instead. [Summary] nn.Conv2d at input[6, 16, 2, 2] triggers Crash or exception;

## PyTorch #160399: `torch.compile` causes segmentation fault with simple `ModuleList` model after multiple compile calls

- [48898](https://github.com/pytorch/pytorch/issues/48898) — similarity 0.449306: Weight normalization causes layer to not move to GPU. [Summary] torch.nn.utils.weight_norm at direct weight access triggers Result inconsistency;
- [135636](https://github.com/pytorch/pytorch/issues/135636) — similarity 0.361089: Inline of strided conv cause continuous recompilations with torch 2.4. [Summary] torch.compile at strided convolution input on CUDA with dynamic=True triggers Crash or exception;
- [91506](https://github.com/pytorch/pytorch/issues/91506) — similarity 0.360100: PyTorch 2.0 compiled torch.linspace crashes when given steps=1. [Summary] torch.linspace at steps=1 triggers Crash or exception;
- [86627](https://github.com/pytorch/pytorch/issues/86627) — similarity 0.356059: [ONNX] CSE pass in export pollutes Scope information. [Summary] torch._C._jit_pass_cse at common subexpressions across modules triggers Result inconsistency;
- [26893](https://github.com/pytorch/pytorch/issues/26893) — similarity 0.342812: onnx export: einsum not supported. [Summary] torch.einsum at {unknown input} triggers Crash or exception;

## PyTorch #160868: `torch.compile` (Inductor) segfaults on `torch.slice_copy` with huge step; eager and `aot_eager` OK

- [147071](https://github.com/pytorch/pytorch/issues/147071) — similarity 0.343588: [Inductor][CPU] SIGSEGV in `torch.slice_copy` with large step value. [Summary] torch.slice_copy at large step value triggers Crash or exception;
- [90291](https://github.com/pytorch/pytorch/issues/90291) — similarity 0.253260: torch.slice_copy incorrectly parses default value for the step argument. [Summary] torch.slice_copy at {omitted step argument} triggers {Result inconsistency;}
- [115711](https://github.com/pytorch/pytorch/issues/115711) — similarity 0.244762: [torch.compile] nn.Module int_float attributes caused re-compile. [Summary] torch.compile at nn.Module int/float attributes triggers Result inconsistency;
- [110152](https://github.com/pytorch/pytorch/issues/110152) — similarity 0.242533: TORCH.SLICE_SCATTER size error. [Summary] torch.slice_scatter at tensors with sizes incompatible with the slice triggers {Crash or exception;}
- [129334](https://github.com/pytorch/pytorch/issues/129334) — similarity 0.222241: `end`, `start` and `step` argument of `arange()` work with a 0D tensor against error messages. [Summary] torch.arange at tensors with dimensions >0 triggers Crash or exception;

## PyTorch #160873: `torch.compile` (Inductor) fails on MKL-DNN tensor densify (`to_dense`) with "Cannot access data pointer of Tensor that doesn't have storage"

- [96981](https://github.com/pytorch/pytorch/issues/96981) — similarity 0.296370: [ONNX] Export failed for Module with Keyword-only inputs. [Summary] torch.onnx.export at Module with keyword-only arguments in forward function triggers Crash or exception;
- [151650](https://github.com/pytorch/pytorch/issues/151650) — similarity 0.270589: [Inductor] Error getting cuda arch: Torch not compiled with CUDA enabled. [Summary] torch.compile at backend='inductor' in non-CUDA environment triggers Crash or exception;
- [104066](https://github.com/pytorch/pytorch/issues/104066) — similarity 0.269207: torch.compile drops Python thread_locals. [Summary] torch.compile at threading.local attribute access triggers Result inconsistency;
- [91690](https://github.com/pytorch/pytorch/issues/91690) — similarity 0.256600: narrow_copy : silently incorrect for non-contiguous inputs on CPU. [Summary] torch.narrow_copy at non-contiguous tensors triggers Result inconsistency;
- [145697](https://github.com/pytorch/pytorch/issues/145697) — similarity 0.249935: Constant folding pass leads to model inference errors. [Summary] torch._inductor.constant_folding.constant_fold at graphs with side-effect nodes triggers Result inconsistency;

## PyTorch #161902: `torch.export` with invalid dynamic_shapes expressions raises `AttributeError: 'One' object has no attribute 'name'` instead of a clear error

- [127531](https://github.com/pytorch/pytorch/issues/127531) — similarity 0.377748: Triton `kernel.run` segfaults when passed non-default stream. [Summary] kernel.run at stream parameter triggers Crash or exception;
- [121860](https://github.com/pytorch/pytorch/issues/121860) — similarity 0.299283: [export] allow static constraints in dynamic_shapes. [Summary] torch.export at dynamic_shapes with static integer constraints triggers Crash or exception;
- [132698](https://github.com/pytorch/pytorch/issues/132698) — similarity 0.296262: [export] change error message for specializations. [Summary] torch.export at guards that can be solved triggers Result inconsistency;
- [144273](https://github.com/pytorch/pytorch/issues/144273) — similarity 0.289536: The axis name set by `torch.export.Dim` is not in ExportedProgram. [Summary] torch.export.export at dynamic_shapes with torch.export.Dim named "batch" triggers Result inconsistency;
- [103539](https://github.com/pytorch/pytorch/issues/103539) — similarity 0.284891: [local issue text missing]. [Summary] split_module at dynamic shapes triggers Crash or exception;

## PyTorch #161906: `torch.compile` fails with `aten.complex.default` size/stride assertion when using STFT output recombined into complex tensor

- [30865](https://github.com/pytorch/pytorch/issues/30865) — similarity 0.392454: stft does not consistently check window device. [Summary] torch.stft at window tensor on different device triggers Crash or exception;
- [21478](https://github.com/pytorch/pytorch/issues/21478) — similarity 0.355775: JIT torch.stft calls aten::stft which throws error. [Summary] torch.stft at (Tensor, int, Optional[int], Optional[int], Optional[Tensor], bool, str, bool, bool) triggers Crash or exception;
- [62747](https://github.com/pytorch/pytorch/issues/62747) — similarity 0.335411: length mismatch for istft. [Summary] torch.istft at hop_length > n_fft//2 input triggers Result inconsistency;
- [97240](https://github.com/pytorch/pytorch/issues/97240) — similarity 0.319497: torch.stft with center=False produces wrong dimension. [Summary] torch.stft at 1D tensor with n_fft=100, hop_length=25, win_length=5, center=False triggers Result inconsistency;
- [87584](https://github.com/pytorch/pytorch/issues/87584) — similarity 0.316532: stft output shape is not right. [Summary] torch.stft at win_length < n_fft input triggers Result inconsistency;

## PyTorch #161933: `torch.compile` produces inconsistent results vs eager (FP64 baseline) with data-dependent indexing and reciprocal ops

- [107876](https://github.com/pytorch/pytorch/issues/107876) — similarity 0.299716: Gradients of GELU inconsistent on CPU, work on GPU. [Summary] torch.nn.functional.gelu at {unknown input} triggers {Result inconsistency;}
- [62594](https://github.com/pytorch/pytorch/issues/62594) — similarity 0.269447: classy_vision resnext101_32x4d gives incorrect result when passed channel last Tensor. [Summary] torch.nn.BatchNorm2d at tensor with channels_last memory format triggers Result inconsistency;
- [132030](https://github.com/pytorch/pytorch/issues/132030) — similarity 0.224390: torch.onnx.is_in_onnx_export(): RuntimeError: 0 INTERNAL ASSERT FAILED at ".._torch_csrc_jit_ir_alias_analysis.cpp":608, please report a bug to PyTorch. We don't have an op for aten::mul but it isn't a special case.. [Summary] torch.onnx.export at boolean and tensor multiplication triggers Crash or exception;
- [79501](https://github.com/pytorch/pytorch/issues/79501) — similarity 0.222267: Different results between batched and one by one inference of nn.GRU. [Summary] {nn.GRU} at {batched vs non-batched inputs} triggers {Result inconsistency;}
- [15988](https://github.com/pytorch/pytorch/issues/15988) — similarity 0.220373: Why does ONNX export modifies the behavior of Tensor.shape?. [Summary] torch.Tensor.size() at tensor input triggers Result inconsistency;

## PyTorch #162374: `torch.compile` fails on `pad_packed_sequence` after GRU with `PackedSequence` (FakeTensor "data is not allocated" error)

- [18320](https://github.com/pytorch/pytorch/issues/18320) — similarity 0.366595: JITed program is getting stuck. [Summary] torch.jit.script at tensors with changing requires_grad state triggers Crash or exception;
- [24788](https://github.com/pytorch/pytorch/issues/24788) — similarity 0.289853: Bug while exporting onnx model from greedy decoding attention ScriptModule. [Summary] {torch.onnx.export} at {scripted model with loop and control flow} triggers {Crash or exception;}
- [116925](https://github.com/pytorch/pytorch/issues/116925) — similarity 0.265525: Bfloat16 operation not working on LSTM.. [Summary] torch.nn.modules.rnn.LSTM.forward at CUDA tensor with dtype BFloat16 triggers Crash or exception;
- [41363](https://github.com/pytorch/pytorch/issues/41363) — similarity 0.264777: Possible bug in rnn.py. [Summary] {torch.nn.RNN.forward} at {dtype=torch.float64 tensor} triggers {Crash or exception;}
- [128076](https://github.com/pytorch/pytorch/issues/128076) — similarity 0.246825: [local issue text missing]. [Summary] _iterate_valid_model_state at tied weight embeddings triggers Crash or exception;

## PyTorch #162375: `torch.compile` fails with `pack_padded_sequence` + `pad_packed_sequence` (FakeTensor error)

- [43227](https://github.com/pytorch/pytorch/issues/43227) — similarity 0.373321: nn.utils.rnn.pack_padded_sequence: RuntimeError: 'lengths' argument should be a 1D CPU int64 tensor, but got 1D cuda:0 Long tensor. [Summary] nn.utils.rnn.pack_padded_sequence at CUDA tensor for 'lengths' triggers Crash or exception;
- [42259](https://github.com/pytorch/pytorch/issues/42259) — similarity 0.330812: [local issue text missing]. [Summary] torch.jit.script at functions returning Any with differing return types triggers Crash or exception;
- [144207](https://github.com/pytorch/pytorch/issues/144207) — similarity 0.327725: `pack_padded_sequence ` -> `pad_packed_sequence` can silently truncate input tensor when max length is smaller than actual max sequence length. [Summary] pack_padded_sequence at lengths with max smaller than actual sequence lengths triggers Result inconsistency;
- [122405](https://github.com/pytorch/pytorch/issues/122405) — similarity 0.274925: randint, compile and dynamic shape. [Summary] torch.randint at dynamic shape triggers Crash or exception;
- [41582](https://github.com/pytorch/pytorch/issues/41582) — similarity 0.264742: TorchScript will report an error if my `lengths` is a CUDA tensor. [Summary] pack_padded_sequence at CUDA tensor triggers Crash or exception;

## PyTorch #162376: [ONNX] Regression in 2.8.0: exporting LSTM with `nn.utils.weight_norm` aborts in legacy TorchScript exporter (works in 2.7.1)

- [120759](https://github.com/pytorch/pytorch/issues/120759) — similarity 0.373279: [torch.compile] `torch.compile` surfaces `grad_input must be contiguous` error in `nll_loss2d_backward`. [Summary] torch.compile at 4D tensor input triggers Crash or exception;
- [33552](https://github.com/pytorch/pytorch/issues/33552) — similarity 0.333807: RNNs do not have gradients while using DataParallel in 1.4.0. [Summary] {nn.DataParallel} at {RNN module (e.g., LSTM/GRU)} triggers {Result inconsistency;}
- [86457](https://github.com/pytorch/pytorch/issues/86457) — similarity 0.327715: `flatten_parameters()` does not work with normed LSTM. [Summary] flatten_parameters() at normed LSTM (wrapped with weight_norm) triggers Result inconsistency;
- [68934](https://github.com/pytorch/pytorch/issues/68934) — similarity 0.313319: The dim is not checked strictly for a model in GPU. [Summary] nn.Linear at tensor with shape [16, 522] triggers Result inconsistency;
- [137476](https://github.com/pytorch/pytorch/issues/137476) — similarity 0.301259: torch.compile graph break: torch._dynamo.exc.Unsupported: __self__ mismatch for bound method. [Summary] torch.compile at PatchedMyModule (with copied methods) triggers Crash or exception;

## PyTorch #163033: [ONNX][Legacy Exporter] Segmentation fault when `dynamic_axes` keys don’t match input/output names (should error, not crash)

- [26893](https://github.com/pytorch/pytorch/issues/26893) — similarity 0.412755: onnx export: einsum not supported. [Summary] torch.einsum at {unknown input} triggers Crash or exception;
- [114864](https://github.com/pytorch/pytorch/issues/114864) — similarity 0.388859: `torch.Tensor.index_add` segfault by negative-size-param. [Summary] {torch.Tensor.index_add} at {0-dimensional tensor with source tensor of shape (1,1,1)} triggers {Crash or exception;}
- [32489](https://github.com/pytorch/pytorch/issues/32489) — similarity 0.369511: Torchscript error "Unexpected indent" when lines start with #. [Summary] torch.jit.script at function with unindented comments starting with '#' triggers Crash or exception;
- [20322](https://github.com/pytorch/pytorch/issues/20322) — similarity 0.304529: Segmentation fault occur when using index_copy_. [Summary] torch.Tensor.index_copy_ at source tensor with incompatible shape triggers Crash or exception;
- [102509](https://github.com/pytorch/pytorch/issues/102509) — similarity 0.297361: [Dynamo] No graph break for super(MyConv{1_2_3}d, self).forward and super(MyConvTranspose, self).forward. [Summary] NNModuleVariable.call_method at super() calls to MyConv{1_2_3}d and MyConvTranspose forward methods triggers Crash or exception;

## PyTorch #163037: [compile/inductor][functionalization] `prims.broadcast_in_dim` triggers alias-annotation error under `torch.compile` (eager OK)

- [151650](https://github.com/pytorch/pytorch/issues/151650) — similarity 0.420807: [Inductor] Error getting cuda arch: Torch not compiled with CUDA enabled. [Summary] torch.compile at backend='inductor' in non-CUDA environment triggers Crash or exception;
- [134447](https://github.com/pytorch/pytorch/issues/134447) — similarity 0.407899: torch.compile does not work with test coverage tools. [Summary] torch.compile at {Python code} triggers {Result inconsistency;}
- [142403](https://github.com/pytorch/pytorch/issues/142403) — similarity 0.379407: TunableOp produces empty result csv file. [Summary] TunableOp at CUDA matrix multiplication (GEMM) operations triggers Result inconsistency;
- [129742](https://github.com/pytorch/pytorch/issues/129742) — similarity 0.352553: hasattr tracing for torch tensor is unsupported. [Summary] hasattr at torch.Tensor triggers Crash or exception;
- [92814](https://github.com/pytorch/pytorch/issues/92814) — similarity 0.302096: `torch.compile` triggers assertion error when explicitly provide `out=None`. [Summary] torch.compile at function with explicit out=None parameter triggers Crash or exception;

## PyTorch #163040: [torch.export.load] Passing an `ExportedProgram` raises `AttributeError: 'ExportedProgram' object has no attribute 'tell'` instead of a clear `TypeError`

- [134447](https://github.com/pytorch/pytorch/issues/134447) — similarity 0.317975: torch.compile does not work with test coverage tools. [Summary] torch.compile at {Python code} triggers {Result inconsistency;}
- [142403](https://github.com/pytorch/pytorch/issues/142403) — similarity 0.281026: TunableOp produces empty result csv file. [Summary] TunableOp at CUDA matrix multiplication (GEMM) operations triggers Result inconsistency;
- [84683](https://github.com/pytorch/pytorch/issues/84683) — similarity 0.264748: [local issue text missing]. [Summary] torch.Tensor.scatter_add_() at CUDA tensors triggers Result inconsistency;
- [97226](https://github.com/pytorch/pytorch/issues/97226) — similarity 0.264748: [local issue text missing]. [Summary] {torch} at {ARMv8.0-a CPU architecture} triggers {Crash or exception;}
- [134332](https://github.com/pytorch/pytorch/issues/134332) — similarity 0.264748: [local issue text missing]. [Summary] torch._C._host_emptyCache() at {unknown input} triggers {Crash or exception;}

## PyTorch #163048: [compile/aot-autograd] `torch.autograd.grad` w.r.t. an intermediate tensor works in eager but fails under `torch.compile` (“tensor not used in the graph”)

- [110149](https://github.com/pytorch/pytorch/issues/110149) — similarity 0.358671: nn.Linear forward error on AArch64 if the out_features equals to 1. [Summary] torch.nn.Linear at out_features equals to 1 triggers Crash or exception;
- [92295](https://github.com/pytorch/pytorch/issues/92295) — similarity 0.293976: [Bug][functorch] `self.parameters()` is not available during forward pass with either `functorch.make_functional` nor `torch.func.functional_call`. [Summary] torch.func.functional_call at parameters and buffers triggers Result inconsistency;
- [130791](https://github.com/pytorch/pytorch/issues/130791) — similarity 0.286869: An additional dimension appears in the return when using torch.compile on torch.nn.LSTM models. [Summary] torch.compile at GPU tensors triggers Result inconsistency;
- [27726](https://github.com/pytorch/pytorch/issues/27726) — similarity 0.274362: [Android] Unknown builtin op: aten::mul. [Summary] torch.jit.trace at model operations involving aten::mul triggers Crash or exception;
- [117778](https://github.com/pytorch/pytorch/issues/117778) — similarity 0.272447: `torch.roll` with `fill_` produces wrong outputs for specific input shapes. [Summary] torch.roll at (1024, 2) triggers Result inconsistency;

## PyTorch #163051: [torch.export] `AssertionError: assert isinstance(a, FakeTensor)` in `_free_unbacked_symbols_with_path` when exporting model that uses `torch.func.jvp` + `functional_call` + dict params

- [94896](https://github.com/pytorch/pytorch/issues/94896) — similarity 0.444825: jvp + nn.DataParallel throws RuntimeError. [Summary] jvp at nn.DataParallel wrapped model triggers Crash or exception;
- [66363](https://github.com/pytorch/pytorch/issues/66363) — similarity 0.280812: `torch.nn.utils.parametrizations.spectral_norm` cannot use twice. [Summary] spectral_norm at module (Conv2d) used twice triggers Crash or exception;
- [142439](https://github.com/pytorch/pytorch/issues/142439) — similarity 0.278996: Slicing ModuleList fails in non-strict export. [Summary] torch.nn.ModuleList.__getitem__ at slice triggers Crash or exception;
- [52419](https://github.com/pytorch/pytorch/issues/52419) — similarity 0.264954: [JIT] Regression? in accessing NamedTuple named field. [Summary] torch.jit.script at NamedTuple stored as module attribute triggers Crash or exception;
- [69083](https://github.com/pytorch/pytorch/issues/69083) — similarity 0.255224: Fixed wrong return type in ModuleList getitem. [Summary] nn.ModuleList.__getitem__ at slice triggers Result inconsistency;

## PyTorch #163064: torch.compile: Segfault or "Unhandled FakeTensor Device Propagation" when compiling a Module on CPU, moving it to CUDA, recompiling, then calling with a CPU input

- [97042](https://github.com/pytorch/pytorch/issues/97042) — similarity 0.369064: Dynamo: `torch.compile` doesn't support `Tensor.var_mean`. [Summary] {Tensor.var_mean} at {Tensor} triggers {Crash or exception;}
- [105113](https://github.com/pytorch/pytorch/issues/105113) — similarity 0.364090: RuntimeError with AdaptiveMaxPool3d in certain conditions. [Summary] torch.nn.AdaptiveMaxPool3d at output_size with zero dimensions triggers Crash or exception;
- [99423](https://github.com/pytorch/pytorch/issues/99423) — similarity 0.349056: [torch.compile] mkldnn_reorder_linear_weight: bf16 path needs the cpu support avx512bw, avx512vl and avx512d. [Summary] torch.compile at bfloat16 tensors triggers Crash or exception;
- [98979](https://github.com/pytorch/pytorch/issues/98979) — similarity 0.337326: [torch.compile] raises `dense_to_mkldnn expects float or bfloat16 tensor input`. [Summary] torch.compile at torch.float64 triggers Crash or exception;
- [99649](https://github.com/pytorch/pytorch/issues/99649) — similarity 0.321085: [torch.compile] raises an error that expanded size doesn't match when enabling `shape_padding`. [Summary] torch.compile at tensor with shape (1, 3, 4) on CUDA when shape_padding is enabled triggers Result inconsistency;

## PyTorch #163640: [torch.compile] TransformerEncoder with boolean src_key_padding_mask fails under Dynamo fullgraph mode

- [83142](https://github.com/pytorch/pytorch/issues/83142) — similarity 0.431754: Transformer encoder error when encoding long sequence (more than 1024 tokens). [Summary] nn.TransformerEncoder at sequences longer than 1024 tokens triggers Crash or exception;
- [132613](https://github.com/pytorch/pytorch/issues/132613) — similarity 0.424877: autocast to float16_bfloat16 fails on transformer encoder (in `eval` mode). [Summary] torch.nn.TransformerEncoder.forward at eval mode with autocast to bfloat16 triggers Crash or exception;
- [100469](https://github.com/pytorch/pytorch/issues/100469) — similarity 0.421326: TransformerEncoderLayer always warns when using src_key_padding_mask in inference mode.. [Summary] torch.nn.TransformerEncoderLayer at src_key_padding_mask triggers Crash or exception;
- [111276](https://github.com/pytorch/pytorch/issues/111276) — similarity 0.379272: [amp][cpu] `multi_head_attention_forward` raise mismatch in the dtype when using `torch.cpu.amp.autocast`. [Summary] F.multi_head_attention_forward at src_key_padding_mask (float) triggers Crash or exception;
- [42424](https://github.com/pytorch/pytorch/issues/42424) — similarity 0.359226: Model Parameters of MultiheadAttention is different in python and C++. [Summary] torch::nn::MultiheadAttention at parameters (in_proj_weight, in_proj_bias) triggers Result inconsistency;

## PyTorch #166604: [inductor][pattern_matcher] RuntimeError in joint graph passes when compiling simple `randperm` + advanced indexing pipeline

- [53015](https://github.com/pytorch/pytorch/issues/53015) — similarity 0.451898: randperm default return type differs between python and jit. [Summary] torch.randperm at default parameters (no dtype specified) triggers Result inconsistency;
- [56676](https://github.com/pytorch/pytorch/issues/56676) — similarity 0.430269: `torch.randperm` default dtype is different between eager and TorchScript. [Summary] torch.randperm at unspecified dtype triggers Result inconsistency;
- [136414](https://github.com/pytorch/pytorch/issues/136414) — similarity 0.286911: Fix AOT Graph capture not propagating non_blocking copy parameter to …. [Summary] torch.Tensor.to at CPU tensor triggers Result inconsistency;
- [136513](https://github.com/pytorch/pytorch/issues/136513) — similarity 0.286911: Fix AOT Graph capture not propagating non_blocking copy parameter to …. [Summary] torch.compile at Function including .to() with non_blocking=True triggers Result inconsistency;
- [12946](https://github.com/pytorch/pytorch/issues/12946) — similarity 0.283859: [jit][trace] non-argument tensors with requires_grad=True are traced as constants. [Summary] torch.jit.trace at non-argument tensors with requires_grad=True triggers Result inconsistency;

## PyTorch #171673: `torch.export.export(..., dynamic_shapes=..., strict=False)` crashes with `AssertionError` in `symbolic_shapes.prettify_results` (`assert op == "=="`), triggered by `torch.stft` + dynamic time dim

- [37722](https://github.com/pytorch/pytorch/issues/37722) — similarity 0.363734: Tensor initialization: Incorrect IDE typing hints. [Summary] torch.Tensor at with list, integer, or Tensor arguments triggers Result inconsistency;
- [136869](https://github.com/pytorch/pytorch/issues/136869) — similarity 0.296035: [export] Draft of draft export. [Summary] torch._decomp.slice_forward at {unknown input} triggers Result inconsistency;
- [103539](https://github.com/pytorch/pytorch/issues/103539) — similarity 0.279449: [local issue text missing]. [Summary] split_module at dynamic shapes triggers Crash or exception;
- [137748](https://github.com/pytorch/pytorch/issues/137748) — similarity 0.260896: AOT inductor can't handle dynamic shape 2*s1. [Summary] torch._inductor.aot_compile at dynamic shape with symbolic expression (e.g., 2*s1) triggers Crash or exception;
- [141305](https://github.com/pytorch/pytorch/issues/141305) — similarity 0.260874: [Export] torch.export of a model with torch.cond doesn't work. [Summary] torch.cond at symbolic integers (SymInt) triggers Crash or exception;

## PyTorch #171674: `torch.export.export(torch.compile(model), ...)` fails with Inductor `fake mode mismatch` assertion (`detect_fake_mode`)

- [110100](https://github.com/pytorch/pytorch/issues/110100) — similarity 0.402199: torch.export.export does not support already-fakefied inputs within FakeTensorMode. [Summary] torch.export.export at FakeTensor triggers Crash or exception;
- [131835](https://github.com/pytorch/pytorch/issues/131835) — similarity 0.255606: Fix flaky test_non_contiguous_input_mm_plus_mm and test_precompilations. [Summary] torch._inductor.fx_passes.pad_mm.should_pad_bench at non-contiguous matrices triggers Crash or exception;
- [116593](https://github.com/pytorch/pytorch/issues/116593) — similarity 0.243927: Re-land: Implement pass-through `state_dict` and `load_state_dict` for OptimizedModule. [Summary] OptimizedModule.state_dict at {unknown input} triggers Result inconsistency;
- [146867](https://github.com/pytorch/pytorch/issues/146867) — similarity 0.227400: export._trace._WrapperModule doesn't work in strict mode. [Summary] torch.export._trace._WrapperModule at (torch.Tensor) triggers Crash or exception;
- [97012](https://github.com/pytorch/pytorch/issues/97012) — similarity 0.212046: [local issue text missing]. [Summary] FSDP at model parameters allocated on GPU triggers Crash or exception;

## PyTorch #172204: `torch.compile` with Inductor (dynamic=True, fullgraph=True) fails on ViT-like block with SymPy Relational `__bool__` error in `ir.get_stride_order`

- [104228](https://github.com/pytorch/pytorch/issues/104228) — similarity 0.313581: Bit shifting `SymInt`s causes graph breaks. [Summary] lshift at SymInt triggers Crash or exception;
- [110287](https://github.com/pytorch/pytorch/issues/110287) — similarity 0.304887: [local issue text missing]. [Summary] torch._dynamo at itertools.accumulate with Tensor inputs triggers Crash or exception;
- [131189](https://github.com/pytorch/pytorch/issues/131189) — similarity 0.297825: [local issue text missing]. [Summary] torch.ones at (int, device=SymInt) triggers Crash or exception;
- [124290](https://github.com/pytorch/pytorch/issues/124290) — similarity 0.263075: Add pending_fresh_unbacked_symbols, populate unbacked_bindings for Dynamo. [Summary] torch.compile at Tensor passed to function expecting float triggers Crash or exception;
- [114220](https://github.com/pytorch/pytorch/issues/114220) — similarity 0.258186: boolean masking creates a graph break due to aten.nonzero. [Summary] torch.Tensor.__getitem__ at boolean mask input triggers Crash or exception;

## PyTorch #172213: Eager buffer mutation after `torch.compile` + backward + `torch.export.export` hits `_map_assigned_buffer_to_proxy` `FakeTensor` assertion

- [132678](https://github.com/pytorch/pytorch/issues/132678) — similarity 0.207712: [export] Fix exportdb test. [Summary] copy.deepcopy at tensors with __dict__ containing FakeTensor triggers Crash or exception;
- [101322](https://github.com/pytorch/pytorch/issues/101322) — similarity 0.207483: DTensor __torch_dispatch__ not called for custom ops. [Summary] TORCH_LIBRARY at DTensor (custom_ops) triggers Result inconsistency;
- [125853](https://github.com/pytorch/pytorch/issues/125853) — similarity 0.207094: unsqueeze_copy doesn't seem to respect dynamic shapes. [Summary] torch.ops.aten.unsqueeze_copy at FakeTensor with dynamic first dimension triggers Result inconsistency;
- [66548](https://github.com/pytorch/pytorch/issues/66548) — similarity 0.201324: `torch.save` and `torch.load` fail to roundtrip with `io.BytesIO`. [Summary] torch.load at io.BytesIO triggers Crash or exception;
- [122514](https://github.com/pytorch/pytorch/issues/122514) — similarity 0.196610: Disallow {FakeTensor,FunctionalTensor}.data_ptr. [Summary] data_ptr() at FakeTensor or FunctionalTensor instances triggers Crash or exception;

## PyTorch #172739: Deprecated `torch._export.aot_load()` crashes with segmentation fault when loading compiled AOT artifacts with constants

- [130230](https://github.com/pytorch/pytorch/issues/130230) — similarity 0.358280: Strange bug: cdist segfaults on M1 Max ARM, for certain size tensors, if numpy is loaded first. Happens in 2.3.1 but not 2.2.2. [Summary] torch.cdist at tensors of certain sizes triggers Crash or exception;
- [72947](https://github.com/pytorch/pytorch/issues/72947) — similarity 0.312949: Segfault when assigning scalar to `.imag` or `.real` attributes. [Summary] Tensor.real/Tensor.imag at scalar (non-tensor) triggers Crash or exception;
- [78020](https://github.com/pytorch/pytorch/issues/78020) — similarity 0.302253: MPS: crashes and strange behavior with `bool` Tensors. [Summary] torch.Tensor arithmetic operations at bool dtype Tensor triggers Result inconsistency;
- [97161](https://github.com/pytorch/pytorch/issues/97161) — similarity 0.286825: Segmentation Fault for `vmap`ed function accessing `BatchedTensor.data`. [Summary] torch.func.vmap at BatchedTensor triggers Crash or exception;
- [133294](https://github.com/pytorch/pytorch/issues/133294) — similarity 0.219471: why PyTorch relies on a specific commit ID of libgomp.so.1?(I have solved the issue, but I have some questions.). [Summary] torch._export.aot_load at dynamically compiled library relying on system GCC triggers Result inconsistency;

## PyTorch #172744: `torch.linalg.ldl_solve` triggers `double free or corruption` in eager mode (CPU)

- [50980](https://github.com/pytorch/pytorch/issues/50980) — similarity 0.303282: dtype consistency not checked for larger tensors. [Summary] _baddbmm_mkl at tensors with mismatched dtypes and large dimensions triggers Result inconsistency;
- [27495](https://github.com/pytorch/pytorch/issues/27495) — similarity 0.240582: [JIT] builtin function attributes do not recursively compile. [Summary] torch.jit.script at module with builtin function attribute triggers Result inconsistency;
- [50722](https://github.com/pytorch/pytorch/issues/50722) — similarity 0.228047: [feature request] Global available CUDA memory counter per device. [Summary] torch.cuda.memory_stats at {unknown input} triggers Result inconsistency;
- [52045](https://github.com/pytorch/pytorch/issues/52045) — similarity 0.207124: [FX_ENH] autograd for a real valued function using complex numbers seems inconsistent. [Summary] torch.autograd.gradcheck at real-valued tensor triggers Crash or exception;
- [149819](https://github.com/pytorch/pytorch/issues/149819) — similarity 0.196636: `free(): invalid next size` error when using `torch.linalg.ldl_solve`. [Summary] torch.linalg.ldl_solve at invalid LDL factorization matrix triggers Crash or exception;

## PyTorch #172830: `torch.compile` fails in FakeTensor meta path: `Cannot view ... strides ... as (1, 2048)` while eager works

- [38098](https://github.com/pytorch/pytorch/issues/38098) — similarity 0.261942: torch.save doesn't support cloudpickle. [Summary] torch.save at lambda functions triggers Crash or exception;
- [120548](https://github.com/pytorch/pytorch/issues/120548) — similarity 0.235665: Tensors with multiple unbacked SymInt dims don't work in Inductor. [Summary] torch.compile at tensors with multiple unbacked SymInt dimensions triggers Crash or exception;
- [14190](https://github.com/pytorch/pytorch/issues/14190) — similarity 0.235381: [feature request] Some automatic type conversions. [Summary] Tensor.> at tensors with mismatched dtypes triggers Crash or exception;
- [25510](https://github.com/pytorch/pytorch/issues/25510) — similarity 0.231954: [ONNX] Support list operators (len_pop_append) in torch.jit.script. [Summary] len at list triggers Crash or exception;
- [132678](https://github.com/pytorch/pytorch/issues/132678) — similarity 0.224394: [export] Fix exportdb test. [Summary] copy.deepcopy at tensors with __dict__ containing FakeTensor triggers Crash or exception;

## TensorFlow #98230: Inconsistent output after model reload when using @tf.function on `call`

- [65436](https://github.com/tensorflow/tensorflow/issues/65436) — similarity 0.431505: model.summary() broken for custom models subclassed from tf.keras.Model. [Summary] model.summary() at custom models subclassed from tf.keras.Model triggers Result inconsistency;
- [32113](https://github.com/tensorflow/tensorflow/issues/32113) — similarity 0.348409: model.summary() isn't works when dropout layer is in the model.. [Summary] model.summary() at model with Dropout layer triggers {Crash or exception;}
- [39547](https://github.com/tensorflow/tensorflow/issues/39547) — similarity 0.323814: keras training parameter value incorrect. [Summary] model.fit at tensor with shape (5,) triggers Result inconsistency;
- [46605](https://github.com/tensorflow/tensorflow/issues/46605) — similarity 0.316172: Subclassed tf.keras.Model can't access intermediate layer's output. [Summary] Layer.output at subclassed tf.keras.Model's intermediate layer triggers Crash or exception;
- [51509](https://github.com/tensorflow/tensorflow/issues/51509) — similarity 0.307798: Can't create multiple instances of tf.keras.Model subclasses. [Summary] tf.keras.Model.__init__ at multiple instance creation triggers Crash or exception;

## TensorFlow #98233: Inconsistent model output after save/load when using `@tf.function(jit_compile=True)`

- [22963](https://github.com/tensorflow/tensorflow/issues/22963) — similarity 0.400298: Subclassing the tf.keras.model.Model class, throw "ValueError: You tried to call `count_params` on dense_81, but the layer isn't built. You can build it manually via: `dense_81.build(batch_input_shape)`.". [Summary] Model.summary() at loaded model triggers Crash or exception;
- [51645](https://github.com/tensorflow/tensorflow/issues/51645) — similarity 0.379020: model.layers returns empty list. [Summary] model.layers at custom model subclass triggers Result inconsistency;
- [36198](https://github.com/tensorflow/tensorflow/issues/36198) — similarity 0.352681: model.summary() Does not Work in Some Cases. [Summary] model.summary() at model with unused layers triggers Crash or exception;
- [58940](https://github.com/tensorflow/tensorflow/issues/58940) — similarity 0.340928: autocast=False not respected when saving_loading Keras model. [Summary] Model.save() at float32 input triggers Result inconsistency;
- [26811](https://github.com/tensorflow/tensorflow/issues/26811) — similarity 0.321017: [TF2.0] Bug when saving weights with custom layers. [Summary] model.save_weights at custom layers with unnamed weights triggers Crash or exception;

## TensorFlow #98283: Invalid `class_weight` silently ignored in `model.fit()`, no error raised

- [51645](https://github.com/tensorflow/tensorflow/issues/51645) — similarity 0.443182: model.layers returns empty list. [Summary] model.layers at custom model subclass triggers Result inconsistency;
- [22963](https://github.com/tensorflow/tensorflow/issues/22963) — similarity 0.418008: Subclassing the tf.keras.model.Model class, throw "ValueError: You tried to call `count_params` on dense_81, but the layer isn't built. You can build it manually via: `dense_81.build(batch_input_shape)`.". [Summary] Model.summary() at loaded model triggers Crash or exception;
- [36198](https://github.com/tensorflow/tensorflow/issues/36198) — similarity 0.375694: model.summary() Does not Work in Some Cases. [Summary] model.summary() at model with unused layers triggers Crash or exception;
- [33550](https://github.com/tensorflow/tensorflow/issues/33550) — similarity 0.324752: tf.keras.Model.fit ignores class_weight when passed tf.data.Dataset. [Summary] tf.keras.Model.fit at tf.data.Dataset with invalid class keys in class_weight triggers Result inconsistency;
- [26319](https://github.com/tensorflow/tensorflow/issues/26319) — similarity 0.322118: Training parameter in Keras models passed as None in 1.13. [Summary] call at training phase triggers Result inconsistency;

## TensorFlow #99385: `tf.function(jit_compile=True)` fails with GRU/LSTM (CuDNNRNNV3) on XLA GPU JIT: "No registered 'CudnnRNNV3' OpKernel for XLA_GPU_JIT"

- [74475](https://github.com/tensorflow/tensorflow/issues/74475) — similarity 0.419484: GRU behaves very differently with GPU. [Summary] tf.keras.layers.GRU at tensor input with shape (batch, sequence, features) triggers Result inconsistency;
- [61865](https://github.com/tensorflow/tensorflow/issues/61865) — similarity 0.312649: Gather out-of-range read will return different value with `jit_compile`. [Summary] tf.gather at out-of-range indices triggers Result inconsistency;
- [31057](https://github.com/tensorflow/tensorflow/issues/31057) — similarity 0.271595: `tf.keras.Model.save` does not support subclassed model when saving model as SavedModel format. [Summary] tf.keras.Model.save at subclassed model with unspecified input shapes triggers Crash or exception;
- [36894](https://github.com/tensorflow/tensorflow/issues/36894) — similarity 0.255799: tf.keras.layers.ReLU() drops tensor._keras_mask (sample_weight) unintentionally.. [Summary] tf.keras.layers.ReLU() at tensors with _keras_mask triggers Result inconsistency;
- [61863](https://github.com/tensorflow/tensorflow/issues/61863) — similarity 0.227529: Compiled Model throws `pred must not be a Python bool`. [Summary] tf.cond at Python bool triggers Crash or exception;

## TensorFlow #99583: tf.image.combined_non_max_suppression aborts process on wrong-rank inputs (should raise Python exception instead)

- [33586](https://github.com/tensorflow/tensorflow/issues/33586) — similarity 0.355350: non_max_suppression GPU version not working on TF 1.15. [Summary] tf.image.non_max_suppression at {unknown input} triggers Crash or exception;
- [56133](https://github.com/tensorflow/tensorflow/issues/56133) — similarity 0.340650: TF 2.9 - CombinedNonMaxSuppression conversion to TFLite not working anymore. [Summary] tf.image.combined_non_max_suppression at (boxes: tensor<1x10x1x4xf32>, scores: tensor<?x10x5xf32>) triggers Crash or exception;
- [47927](https://github.com/tensorflow/tensorflow/issues/47927) — similarity 0.319256: TFLiteSavedModelConverterV2 breaks ordering of multi output models. [Summary] TFLiteSavedModelConverterV2 at multi-output models with experimental_implements=True triggers Result inconsistency;
- [48157](https://github.com/tensorflow/tensorflow/issues/48157) — similarity 0.311832: `SignatureDef` of saved Keras models should match the Keras input and output `dict`. [Summary] Model.save() at Keras models with dictionary inputs/outputs triggers Result inconsistency;
- [48590](https://github.com/tensorflow/tensorflow/issues/48590) — similarity 0.181670: error: 'tf.TensorScatterUpdate', 'tf.Size' op is neither a custom op nor a flex op. 

## TensorFlow #99631: [GPU] CUDA_ERROR_ILLEGAL_ADDRESS / “No algorithm worked” in Conv2D after full spatial self-attention at 224×224 (N≈50k → N²≈2.5B). Looks like index/size limit; should fail earlier with a clearer error

- [29492](https://github.com/tensorflow/tensorflow/issues/29492) — similarity 0.283313: Multiple calls to custom layer does not work. [Summary] BottleneckLayer at varying input channel dimensions triggers Crash or exception;
- [28777](https://github.com/tensorflow/tensorflow/issues/28777) — similarity 0.267605: Conv2D breaking when used with keras Model subclassing. [Summary] Conv2D at input with changing channel dimensions triggers Crash or exception;
- [28788](https://github.com/tensorflow/tensorflow/issues/28788) — similarity 0.256795: Bug in tf,keras.layers.Conv2D when use dilation_rate. [Summary] tf.keras.layers.Conv2D at inputs with varying spatial dimensions and dilation_rate set triggers Crash or exception;
- [89851](https://github.com/tensorflow/tensorflow/issues/89851) — similarity 0.252208: `Aborted` in `tensorflow.keras.remat`. [Summary] tensorflow.keras.remat at input shape (0,) triggers Crash or exception;
- [84205](https://github.com/tensorflow/tensorflow/issues/84205) — similarity 0.235870: [XLA] can't compile the tf.keras.layers.Conv2D when padding='valid'. [Summary] tf.keras.layers.Conv2D at input with spatial dimensions smaller than kernel size triggers Crash or exception;

## TensorFlow #99894: [GPU][BiasAdd] Kernel launch count overflow with large Dense/bias_add (negative `work_element_count` → abort)

- [44624](https://github.com/tensorflow/tensorflow/issues/44624) — similarity 0.198605: cuDNN LSTMs not utilized after loading a model using `tf.saved_model.load`. [Summary] tf.saved_model.load at {saved model} triggers {Result inconsistency;}
- [37382](https://github.com/tensorflow/tensorflow/issues/37382) — similarity 0.193744: Inconsistent device placement when using nondifferentiable_batch_function and GPU. [Summary] tf.nondifferentiable_batch_function at {unknown input} triggers {Result inconsistency;}
- [44563](https://github.com/tensorflow/tensorflow/issues/44563) — similarity 0.190733: Error using TensorBoard callback in graph mode in TF 2.4. [Summary] tf.keras.callbacks.TensorBoard at graph mode (disabled eager execution) triggers Crash or exception;
- [93452](https://github.com/tensorflow/tensorflow/issues/93452) — similarity 0.185276: ExportArchive can not deal with StaticHashTable. [Summary] ExportArchive.write_out at StaticHashTable triggers Crash or exception;
- [57838](https://github.com/tensorflow/tensorflow/issues/57838) — similarity 0.177289: Conv2D layer fails to run with XLA on CUDA. [Summary] {tf.keras.layers.Conv2D} at {4D float32 tensor with shape [1,2,2,2]} triggers {Crash or exception;}

## TensorFlow #100865: XLA GPU JIT: keras.layers.RandomRotation fails with "No registered 'ImageProjectiveTransformV3' OpKernel for XLA_GPU_JIT" (TF 2.20.0, Keras 3.11.3)

- [61938](https://github.com/tensorflow/tensorflow/issues/61938) — similarity 0.301395: XLA compiled `Embedding` could work for out-of-bound input. [Summary] tf.keras.layers.Embedding at out-of-bound integer input triggers Result inconsistency;
- [84205](https://github.com/tensorflow/tensorflow/issues/84205) — similarity 0.234303: [XLA] can't compile the tf.keras.layers.Conv2D when padding='valid'. [Summary] tf.keras.layers.Conv2D at input with spatial dimensions smaller than kernel size triggers Crash or exception;
- [88040](https://github.com/tensorflow/tensorflow/issues/88040) — similarity 0.228485: [XLA] can't compile `tf.linalg.inv` when input tensor dtype is `tf.complex64`. [Summary] tf.linalg.inv at tf.complex64 triggers Crash or exception;
- [57838](https://github.com/tensorflow/tensorflow/issues/57838) — similarity 0.226747: Conv2D layer fails to run with XLA on CUDA. [Summary] {tf.keras.layers.Conv2D} at {4D float32 tensor with shape [1,2,2,2]} triggers {Crash or exception;}
- [88042](https://github.com/tensorflow/tensorflow/issues/88042) — similarity 0.226079: [XLA] can't compile `tf.sparse.from_dense-tf.sparse.minimum`. [Summary] {tf.sparse.from_dense-tf.sparse.minimum} at {sparse tensors} triggers {Crash or exception;}

## TensorFlow #100872: XLA GPU JIT: Keras LSTM hits "No registered 'CudnnRNNV3' OpKernel for XLA_GPU_JIT" (TF 2.20.0, Keras 3.11.3)

- [61938](https://github.com/tensorflow/tensorflow/issues/61938) — similarity 0.256928: XLA compiled `Embedding` could work for out-of-bound input. [Summary] tf.keras.layers.Embedding at out-of-bound integer input triggers Result inconsistency;
- [84205](https://github.com/tensorflow/tensorflow/issues/84205) — similarity 0.205063: [XLA] can't compile the tf.keras.layers.Conv2D when padding='valid'. [Summary] tf.keras.layers.Conv2D at input with spatial dimensions smaller than kernel size triggers Crash or exception;
- [37382](https://github.com/tensorflow/tensorflow/issues/37382) — similarity 0.186020: Inconsistent device placement when using nondifferentiable_batch_function and GPU. [Summary] tf.nondifferentiable_batch_function at {unknown input} triggers {Result inconsistency;}
- [49917](https://github.com/tensorflow/tensorflow/issues/49917) — similarity 0.165087: tf random gives the same sequence of numbers when it shouldn't. [Summary] tf.random.uniform at control flow structures (e.g., tf.cond, static conditions) triggers Result inconsistency;
- [88042](https://github.com/tensorflow/tensorflow/issues/88042) — similarity 0.163834: [XLA] can't compile `tf.sparse.from_dense-tf.sparse.minimum`. [Summary] {tf.sparse.from_dense-tf.sparse.minimum} at {sparse tensors} triggers {Crash or exception;}

## TensorFlow #100874: XLA GPU JIT: tf.random.poisson lowers to RandomPoissonV2 which has no XLA_GPU_JIT kernel (fails under tf.function(jit_compile=True))

- [39634](https://github.com/tensorflow/tensorflow/issues/39634) — similarity 0.335476: Error with my Customized layers: bound method could not be transformed, Bad argument number for Name: 3, expecting 4. [Summary] DropoutControl.call at {unknown input} triggers Crash or exception;
- [58433](https://github.com/tensorflow/tensorflow/issues/58433) — similarity 0.287217: OperatorNotAllowedInGraphError: using random seed in tf.function. [Summary] tf.random.set_seed at tensor input triggers Crash or exception;
- [58940](https://github.com/tensorflow/tensorflow/issues/58940) — similarity 0.286918: autocast=False not respected when saving_loading Keras model. [Summary] Model.save() at float32 input triggers Result inconsistency;
- [42026](https://github.com/tensorflow/tensorflow/issues/42026) — similarity 0.283434: _create_keras_history_helper error ('NoneType' object has no attribute 'op') in 2.3.0 not in 2.2.0. [Summary] _create_keras_history_helper at {unknown input} triggers Crash or exception;
- [22963](https://github.com/tensorflow/tensorflow/issues/22963) — similarity 0.280469: Subclassing the tf.keras.model.Model class, throw "ValueError: You tried to call `count_params` on dense_81, but the layer isn't built. You can build it manually via: `dense_81.build(batch_input_shape)`.". [Summary] Model.summary() at loaded model triggers Crash or exception;

## TensorFlow #101409: [TF/Keras][Conv3D+MaxPool3D] Zero-sized spatial dims cause fatal cuDNN abort (should raise Python InvalidArgumentError instead)

- [25096](https://github.com/tensorflow/tensorflow/issues/25096) — similarity 0.302425: TF2.0-preview: cannot use layer as activation function anymore. [Summary] keras.layers.Dense at layer instance as activation triggers Crash or exception;
- [22963](https://github.com/tensorflow/tensorflow/issues/22963) — similarity 0.265252: Subclassing the tf.keras.model.Model class, throw "ValueError: You tried to call `count_params` on dense_81, but the layer isn't built. You can build it manually via: `dense_81.build(batch_input_shape)`.". [Summary] Model.summary() at loaded model triggers Crash or exception;
- [51645](https://github.com/tensorflow/tensorflow/issues/51645) — similarity 0.264270: model.layers returns empty list. [Summary] model.layers at custom model subclass triggers Result inconsistency;
- [84205](https://github.com/tensorflow/tensorflow/issues/84205) — similarity 0.248510: [XLA] can't compile the tf.keras.layers.Conv2D when padding='valid'. [Summary] tf.keras.layers.Conv2D at input with spatial dimensions smaller than kernel size triggers Crash or exception;
- [28788](https://github.com/tensorflow/tensorflow/issues/28788) — similarity 0.248452: Bug in tf,keras.layers.Conv2D when use dilation_rate. [Summary] tf.keras.layers.Conv2D at inputs with varying spatial dimensions and dilation_rate set triggers Crash or exception;

## TensorFlow #102383: [GPU][UnsortedSegmentProd] GPU kernel assertion on large num_segments (overflow in launch config)

- [57798](https://github.com/tensorflow/tensorflow/issues/57798) — similarity 0.369894: Process crash caused by check failed in `UnsortedSegmentProd`. [Summary] UnsortedSegmentProd at num_segments with large integer exceeding i32 limit triggers Crash or exception;
- [56279](https://github.com/tensorflow/tensorflow/issues/56279) — similarity 0.329521: Bad file descriptor error during cleanup of MirroredStrategy model. [Summary] tf.distribute.MirroredStrategy at {unknown input} triggers {Crash or exception;}
- [31162](https://github.com/tensorflow/tensorflow/issues/31162) — similarity 0.251431: Can not use large dimension in Embedding layer on GPU(s).. [Summary] {tf.keras.layers.Embedding} at {large vocabulary size and embedding dimension} triggers {Crash or exception;}
- [39873](https://github.com/tensorflow/tensorflow/issues/39873) — similarity 0.240021: Tensorflow see's GPU but only uses xla_cpu and crashes when told to use xla_gpu. [Summary] tf.device at '/device:XLA_GPU:0' triggers Crash or exception; Result inconsistency;
- [53062](https://github.com/tensorflow/tensorflow/issues/53062) — similarity 0.229191: r2.7 not recognizing old GPU with compute capability 3.0 (GTX 770) at runtime, while everything seems fine during build and installation.. [Summary] tf.config.list_physical_devices at GPU with compute capability 3.0 triggers Result inconsistency;

## TensorFlow #108080: `tf.function(..., jit_compile=True)` inside `tf.GradientTape` fails with `UNIMPLEMENTED: TensorList crossing XLA/TF boundary`, followed by BFCAllocator fatal abort

- [58030](https://github.com/tensorflow/tensorflow/issues/58030) — similarity 0.175746: tf.keras.metrics.CategoricalAccuracy crash with xla on cuda when dtype is set to complex. [Summary] tf.keras.metrics.CategoricalAccuracy at dtype set to complex triggers Crash or exception;
- [61938](https://github.com/tensorflow/tensorflow/issues/61938) — similarity 0.169988: XLA compiled `Embedding` could work for out-of-bound input. [Summary] tf.keras.layers.Embedding at out-of-bound integer input triggers Result inconsistency;
- [88040](https://github.com/tensorflow/tensorflow/issues/88040) — similarity 0.166414: [XLA] can't compile `tf.linalg.inv` when input tensor dtype is `tf.complex64`. [Summary] tf.linalg.inv at tf.complex64 triggers Crash or exception;
- [88042](https://github.com/tensorflow/tensorflow/issues/88042) — similarity 0.163813: [XLA] can't compile `tf.sparse.from_dense-tf.sparse.minimum`. [Summary] {tf.sparse.from_dense-tf.sparse.minimum} at {sparse tensors} triggers {Crash or exception;}
- [84205](https://github.com/tensorflow/tensorflow/issues/84205) — similarity 0.151734: [XLA] can't compile the tf.keras.layers.Conv2D when padding='valid'. [Summary] tf.keras.layers.Conv2D at input with spatial dimensions smaller than kernel size triggers Crash or exception;
