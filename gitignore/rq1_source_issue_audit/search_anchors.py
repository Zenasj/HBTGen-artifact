"""Exact API/feature screening in the final historical-summary corpus.

The anchors are an audit aid. An API match is not a duplicate and an API
absence is not proof of a different internal component.
"""

import csv
from pathlib import Path

ROOT = Path("/data/zyzhao/DLframework/issue-collect")
HERE = Path(__file__).resolve().parent
ANCHORS = {
    "155091": "torch.onnx.export", "155190": "torch.export.export", "155309": "LSTM",
    "155688": "max-autotune", "155798": "RNN", "156010": "torch.special.entr",
    "156167": "running_mean", "156301": "max-autotune", "156304": "NoValidChoicesError",
    "156955": "torch.jit.load", "157909": "conv_transpose2d", "157998": "QuantStub",
    "158007": "LSTM", "158530": "float64", "158544": "max-autotune-no-cudagraphs",
    "159133": "cross-device", "159139": "ModuleList", "159245": "conflicting declaration",
    "159258": "weakref", "159353": "torch.cond", "159460": "parameter",
    "159852": "torch.cond", "160066": "lifted constant", "160241": "torch.typename",
    "160242": "float64", "160391": "backward", "160399": "ModuleList",
    "160868": "torch.slice_copy", "160873": "to_dense", "161902": "dynamic_shapes",
    "161906": "aten.complex.default", "161933": "data-dependent", "162374": "pad_packed_sequence",
    "162375": "pack_padded_sequence", "162376": "weight_norm", "163033": "dynamic_axes",
    "163037": "broadcast_in_dim", "163040": "torch.export.load", "163048": "torch.autograd.grad",
    "163051": "_free_unbacked_symbols", "163064": "FakeTensor", "163640": "src_key_padding_mask",
    "166604": "randperm", "171673": "prettify_results", "171674": "fake mode mismatch",
    "172204": "get_stride_order", "172213": "_map_assigned_buffer", "172739": "aot_load",
    "172744": "ldl_solve", "172830": "strides",
    "98230": "tf.function", "98233": "jit_compile", "98283": "class_weight",
    "99385": "CudnnRNNV3", "99583": "combined_non_max_suppression", "99631": "Conv2D",
    "99894": "BiasAdd", "100865": "ImageProjectiveTransformV3", "100872": "CudnnRNNV3",
    "100874": "RandomPoissonV2", "101409": "Conv3D", "102383": "UnsortedSegmentProd",
    "108080": "TensorList",
}
reports = list(csv.DictReader((HERE / "case_ledger.csv").open(encoding="utf-8")))
assert {r["issue_id"] for r in reports} == set(ANCHORS)
out = []
for compiler, d, expected in [("PyTorch", "issues-with-summary", 10214), ("TensorFlow", "tf-issues-with-summary", 2717)]:
    paths = sorted((ROOT / d).glob("issue_*.txt"))
    assert len(paths) == expected
    docs = [(p.stem.removeprefix("issue_"), p.read_text(encoding="utf-8", errors="replace").strip()) for p in paths]
    for r in reports:
        if r["compiler"] != compiler:
            continue
        a = ANCHORS[r["issue_id"]]
        hits = [(num, s) for num, s in docs if a.lower() in s.lower()]
        out.append({"compiler": compiler, "reported_issue": r["issue_id"], "anchor": a,
                    "matching_summary_count": len(hits), "matching_issue_ids": " ".join(n for n, _ in hits[:50]),
                    "matching_summaries_sample": " || ".join(f"{n}: {s}" for n, s in hits[:8])})
    print(compiler, "done", flush=True)
with (HERE / "anchor_hits.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("Wrote", len(out), "anchor rows")
