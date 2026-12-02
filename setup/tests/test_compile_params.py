"""
CompileParams.compiler_script: model-script lines for compile only (e.g. performance_param).
Empty must leave params, and so contract keys, exactly as before the field existed; non-empty must
give a different key. Run from setup/:  python tests/test_compile_params.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.models.compile import CompileParams                    # noqa: E402
from pipekit.models.contract import Contract                        # noqa: E402

STAGES = ("compile_resolve", "compile_run", "compile_parse", "compile_record")
BASE = {"model_name": "rtmw_l_384x288", "optimize_key": "0784d8736c7465c0", "dfc_version": "3.34.0",
        "hw_arch": "hailo8"}
MAX = "performance_param(compiler_optimization_level=max)"


def main():
    default = CompileParams.from_params(BASE)
    assert "compiler_script" not in default.to_params(), "an empty compiler_script must not appear in params"
    old_style = {**BASE, "compiler_extra": []}                       # params as written before the field
    assert default.to_params() == old_style, default.to_params()
    k_default = Contract("compile", STAGES, default.to_params()).key
    k_old = Contract("compile", STAGES, old_style).key
    assert k_default == k_old
    print(f"default ok: params and contract key {k_default} unchanged by the new field")

    cmax = CompileParams.from_params({**BASE, "compiler_script": [MAX]})
    assert cmax.to_params()["compiler_script"] == [MAX]
    k_max = Contract("compile", STAGES, cmax.to_params()).key
    assert k_max != k_default
    assert CompileParams.from_params(cmax.to_params()) == cmax         # ledger round trip
    print(f"compiler_script ok: {MAX} gives its own key {k_max}; round-trips through params")

    try:
        CompileParams.from_params({**BASE, "compiler_script": [MAX], "compiler_extra": ["--model-script", "x"]})
        raise AssertionError("accepted two model scripts")
    except ValueError:
        pass
    print("conflict ok: compiler_script and a --model-script in compiler_extra are refused together")
    print("all passed")


if __name__ == "__main__":
    main()
