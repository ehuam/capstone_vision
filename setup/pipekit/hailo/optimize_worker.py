"""
DFC optimize worker. Runs inside the dfc venv as a plain script:
    <dfc_bin>/python optimize_worker.py job.json
Imports only stdlib, numpy, tensorflow and hailo_sdk client;
no pipekit (dfc_env drops PYTHONPATH).
cwd = the attempt's dfc/dir, so hailo_sdk.client.log lands there.
Always writes job["result"];
exit 0 = optimized and emulated, 1 = failed (error + traceback inside).
"""
import json, os, sys, time, traceback, resource
from importlib.metadata import PackageNotFoundError, version

WORKER_SCHEMA=1

def pkg(name:str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"
    
def snr_db(ref, y):
    import numpy as np
    ref64 = ref.astype(np.float64)
    num = float(np.sum(ref64 ** 2))
    den = float(np.sum((ref64 - y) **2))
    return float(10 * np.log10(num/max(den, 1e-30))) if num > 0 else None


def _run(job: dict, result: dict) -> None:
    t = result["timings_s"]
    t0 = time.monotonic()
    import tensorflow as tf                 # before hailo_sdk.client (documented GPU issue)
    import numpy as np
    from hailo_sdk_client import ClientRunner, InferenceContext
    result["tools"] = {
        "hailo-dataflow-compiler": pkg("hailo-dataflow-compiler"),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
    }
    result["tf_gpus"] = [ d.name for d in tf.config.list_physical_devices("GPU") ]
    result["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    t["import"] = round(time.monotonic() - t0, 2)
    
    t0 = time.monotonic()
    mean = np.asarray(job["mean"], np.float32)
    std = np.asarray(job["std"], np.float32)
    n = int(job["calibset_size"])
    calib_mm = np.load(job["calib"], mmap_mode="r")
    probe = np.asarray(np.load(job["probe"]), dtype=np.float32)
    if calib_mm.shape[0] < n:
        raise ValueError(f"calibration set has {calib_mm.shape[0]} frames < calibset_size {n}")
    
    runner = ClientRunner(har=job["har"])
    hn = runner.get_hn_dict()
    inputs = [k for k, v in hn["layers"].items() if v["type"] == "input_layer"]
    if len(inputs) != 1:
        raise ValueError(f"expected one input layer, got {inputs}")
    hwc = [int(v) for v in hn["layers"][inputs[0]]["input_shapes"][0][1:]]
    result["input_layer"], result["input_shape"] = inputs[0], hwc
    result["output_layers"] = hn.get("net_params", {}).get("output_layers_order")
    if list(calib_mm.shape[1:]) != hwc or list(probe.shape[1:]) != hwc: 
        raise ValueError(f"frames {list(calib_mm.shape[1:])} / {list(probe.shape[1:])} != HAR input {hwc}")
    calib = np.asarray(calib_mm[:n], dtype=np.float32)                  # 0 - 255 like real frames
    result["calib_frames_used"] = n
    t["load"] = round(time.monotonic() - t0, 2)
    
    with open(job["script"]) as f:
        runner.load_model_script(f.read())
    t0 = time.monotonic()
    runner.optimize(calib)
    t["optimize"] = round(time.monotonic() - t0, 2)
    del calib
    runner.save_har(job["out_har"])
    
    t0 = time.monotonic()
    
    def infer(kind, x):
        with runner.infer_context(kind) as ctx:
            out = runner.infer(ctx,x)
        out = out if isinstance(out, list) else [out]
        return [np.array(o, dtype=np.float32, copy=True) for o in out]  # own the memory: no buffer shared between calls    
    
    # Emulation is the measurement, so it runs in true float32. Ampere GPUs default to TF32 for
    # conv/matmul (~1e-3 relative error); optimize() above keeps TF32 for speed.
    tf.config.experimental.enable_tensor_float_32_execution(False)
    result["emulation"] = {"tf32": bool(tf.config.experimental.tensor_float_32_execution_enabled())}
    
    native = infer(InferenceContext.SDK_NATIVE, (probe - mean) / std)
    fp = infer(InferenceContext.SDK_FP_OPTIMIZED, probe)
    quant = infer(InferenceContext.SDK_QUANTIZED, probe)
    t["emulate"] = round(time.monotonic() - t0, 2)
    if not len(native) == len(fp) == len(quant):
        raise ValueError(f"output counts: native {len(native)}, fp {len(fp)}, quant {len(quant)}")
    for i, (nv, fv, qv) in enumerate(zip(native, fp, quant)):
        if not nv.shape == fv.shape == qv.shape:
            raise ValueError(f"output {i} shapes: native {nv.shape}, fp {fv.shape}, quant {qv.shape}")
    
    rows = []
    
    for i, (nv, fv, qv) in enumerate(zip(native, fp, quant)):
        scale = float(np.abs(nv).max()) or 1.0
        rows.append({
            "output": i,
            "shape": list(nv.shape),
            "native_vs_fp_rel": float(np.abs(nv -fv).max()) /scale,
            "fp_vs_quant_snr_db": snr_db(fv, qv),
            "native_vs_quant_snr_db": snr_db(nv, qv),
        })
    result["outputs"] = rows
    if job.get("probe_outputs"):                        # float16A: evaluation reads these, gates use rows above
        arrays = {f"{k}_{i}": a.astype(np.float16)
                  for k, outs in (("native", native), ("quant", quant)) for i,a in enumerate(outs)
                  }
        np.savez(job["probe_outputs"], **arrays)
        
    
def main(job_path: str) -> int:
    with open(job_path) as f:
        job = json.load(f)
    result = {
        "schema": WORKER_SCHEMA,
        "ok": False,
        "error": None,
        "timings_s": {}
              }
    t_all = time.monotonic()
    try:
        _run(job, result)
        result["ok"] = True
    except BaseException as e:                          # also KeyboardInterrupt: still write the result
        result["error"] = f"{e.__class__.__name__}: {e}"
        result["traceback"] = traceback.format_exc()
    finally:
        result["timings_s"]["total"] = round(time.monotonic() - t_all, 2)
        result["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2) # Linux: kb
        tmp = job["result"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(result, f, indent=2)
        os.replace(tmp, job["result"])
    return 0 if result["ok"] else 1

if __name__ == "__main__":                      
    raise SystemExit(main(sys.argv[1]))         
            
        
    
    
