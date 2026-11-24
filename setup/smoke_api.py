"""
Phase 0 smoke test: DFC Python API on a split backbone.har (CPU is fine).
usage: smoke_api.py HAR LEVEL RATIO N [--mean m,m,m] [--std s,s,s] [--shape H,W,C]
Writes smoke_result.json and the optimized HAR into the current directory.
"""
import argparse
import json
import time

import tensorflow as tf  # noqa: F401  import before hailo (documented GPU issue)
import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext

ap = argparse.ArgumentParser()
ap.add_argument("har")
ap.add_argument("level", type=int)
ap.add_argument("ratio", type=float)
ap.add_argument("n", type=int)
ap.add_argument("--mean", default="0,0,0")
ap.add_argument("--std", default="255,255,255")
ap.add_argument("--shape", default=None, help="H,W,C if the HN lookup fails")
a = ap.parse_args()
mean = [float(v) for v in a.mean.split(",")]
std = [float(v) for v in a.std.split(",")]

runner = ClientRunner(har=a.har)
layers = runner.get_hn_dict()["layers"]
inputs = [k for k, v in layers.items() if v["type"] == "input_layer"]
print("input layers:", inputs)
if a.shape:
    h, w, c = (int(v) for v in a.shape.split(","))
else:
    h, w, c = layers[inputs[0]]["input_shapes"][0][1:]
print("input shape:", (h, w, c))

rng = np.random.default_rng(0)
calib = rng.integers(0, 256, (a.n, h, w, c)).astype(np.float32)   # 0-255, like real frames

script = (
    f"normalization1 = normalization({mean}, {std})\n"
    f"model_optimization_flavor(optimization_level={a.level}, compression_level=0)\n"
    f"model_optimization_config(compression_params, auto_4bit_weights_ratio={a.ratio})\n"
    f"model_optimization_config(calibration, calibset_size={a.n})\n"
)
print(script)
runner.load_model_script(script)
t0 = time.monotonic()
runner.optimize(calib)
opt_s = time.monotonic() - t0
out_har = f"smoke_l{a.level}_r{a.ratio}.har"
runner.save_har(out_har)
print(f"optimize seconds: {opt_s:.0f} -> {out_har}")

x = calib[:4]
xn = (x - np.array(mean, np.float32)) / np.array(std, np.float32)

def run(kind, data):
    with runner.infer_context(kind) as ctx:
        out = runner.infer(ctx, data)
    return out if isinstance(out, list) else [out]

native = run(InferenceContext.SDK_NATIVE, xn)
fp = run(InferenceContext.SDK_FP_OPTIMIZED, x)
quant = run(InferenceContext.SDK_QUANTIZED, x)

def snr_db(ref, y):
    return float(10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - y) ** 2), 1e-30)))

rows = []
for i, (n_, f_, q_) in enumerate(zip(native, fp, quant)):
    scale = float(np.abs(n_).max()) or 1.0
    row = {"output": i, "shape": list(n_.shape),
           "native_vs_fp_rel": float(np.abs(n_ - f_).max()) / scale,
           "fp_vs_quant_snr_db": snr_db(f_, q_)}
    rows.append(row)
    print(row)

json.dump({"har": a.har, "level": a.level, "ratio": a.ratio, "n": a.n, "shape": [h, w, c],
           "mean": mean, "std": std, "optimize_seconds": opt_s, "outputs": rows},
          open("smoke_result.json", "w"), indent=2)
