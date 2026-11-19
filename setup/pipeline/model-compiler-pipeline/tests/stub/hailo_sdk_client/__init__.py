"""Test stub for hailo_sdk_client (NOT the real DFC). Put tests/stub on PYTHONPATH. mimicking the ClientRunner surface used by dfc_worker."""
import enum, os, json
__version__ = "3.34.0"
class States(enum.Enum):
    UNINITIALIZED=0; HAILO_MODEL=1; FP_OPTIMIZED_MODEL=2; QUANTIZED_MODEL=3; COMPILED_MODEL=4
class _Flavor:
    def __init__(self, lvl): self.optimization_level = lvl
    def __repr__(self): return f"MoFlavor(optimization_level={self.optimization_level})"
class _Backend: mo_flavor = None
class ClientRunner:
    def __init__(self, hw_arch="hailo8", har=None):
        self.state = States.UNINITIALIZED; self._sdk_backend = _Backend(); self._script = ""
    def translate_onnx_model(self, model, net_name="model", start_node_names=None, end_node_names=None, net_input_shapes=None, **kw):
        if "unsupported" in open(model).read(): raise RuntimeError("UnsupportedOperationError: SimCC")
        self.state = States.HAILO_MODEL; return ("{}", {})
    def load_model_script(self, s, append=False): self._script = s
    def optimize(self, calib_data, **kw):
        lvl = int(self._script.split("optimization_level=")[1].split(",")[0])
        if lvl >= 3 and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
            open("hailo_sdk.client.log","a").write("WARNING: GPU not found, reducing optimization level to 0\n")
            self._sdk_backend.mo_flavor = _Flavor(0)
        else:
            self._sdk_backend.mo_flavor = _Flavor(lvl)
        self.state = States.QUANTIZED_MODEL
    def compile(self, fps=None, mapping_timeout=None, allocator_script_filename=None):
        self.state = States.COMPILED_MODEL; return b"HEF" * 100
    def save_har(self, p, **kw): open(p, "w").write(self.state.name)
    def profile(self, **kw): return ({"fps": 412.5, "latency": {"ms": 3.1}, "name": "x"}, "layer,util\nconv1,0.5", None, None)
    def analyze_noise(self, dataset, data_count=None, batch_size=1, **kw): pass
    def get_params_statistics(self, keys=None):
        return {"net/conv1/layer_noise_analysis/snr": [21.5], "net/conv2/layer_noise_analysis/snr": [9.2], "net/conv1/other": 1}
