"""
pipekit.hailo.model_script: commands, base settings, script_extra, precision overrides and flags of DFC
model scripts. Script lines as pipekit's render_script writes them and as the 2026-12-01 to -03 experiments
added them (E1 conv16, E2 dw16).

The render test ties model_script to pipekit.workflows.optimize.stages.render_script: a script rendered from
OptimizeParams must read back to the same settings and extras.

Run from setup/:  python -m pytest tests/test_model_script.py -q
"""
from __future__ import annotations

import re

import pytest

from pipekit.hailo import model_script as ms

RTM_MEAN, RTM_STD = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
BASE = (f"normalization1 = normalization({RTM_MEAN}, {RTM_STD})\n"
        "model_optimization_flavor(optimization_level=1, compression_level=0)\n"
        "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.0)\n"
        "model_optimization_config(calibration, calibset_size=1024)\n")
DW16 = "quantization_param({dw*}, precision_mode=a16_w16)"
CONV16 = "quantization_param({conv*}, precision_mode=a16_w16)"
E2, E1, L1 = BASE + DW16 + "\n", BASE + CONV16 + "\n", BASE


def kpt_probe_031_script_extra(alls_text: str):
    """capstone_tools.kpt_probe 0.3.1's function, verbatim: the moved one must give the same lines."""
    base = ("normalization", "model_optimization_flavor", "model_optimization_config")
    out = []
    for line in alls_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(?:\w+\s*=\s*)?(\w+)\s*\(", line)
        if m and m.group(1) in base:
            continue
        out.append(line)
    return tuple(out)


def test_parse_script():
    cmds, unparsed = ms.parse_script(E2 + "# a comment\n\nnot a command\n")
    assert [c.cmd for c in cmds] == ["normalization", "model_optimization_flavor", "model_optimization_config",
                                     "model_optimization_config", "quantization_param"]
    assert cmds[0].var == "normalization1" and cmds[4].var is None
    assert cmds[4].args == "{dw*}, precision_mode=a16_w16" and cmds[4].lineno == 5
    assert unparsed == ["not a command"]


def test_split_top_level():
    assert ms.split_top_level("[conv1, conv18], precision_mode=a16_w16") == ["[conv1, conv18]", "precision_mode=a16_w16"]
    assert ms.split_top_level(f"{RTM_MEAN}, {RTM_STD}") == [str(RTM_MEAN), str(RTM_STD)]


@pytest.mark.parametrize("text", [E2, E1, L1, E2 + "# trailing comment\n\n", "x = foo(1)\nbare words\n", ""])
def test_script_extra_same_as_kpt_probe_031(text):
    assert ms.script_extra(text) == kpt_probe_031_script_extra(text)


def test_script_extra_lines():
    assert ms.script_extra(E2) == (DW16,)
    assert ms.script_extra(L1) == ()


def test_base_settings():
    b = ms.base_settings(E2)
    assert b == {"optimization_level": 1, "compression_level": 0, "auto_4bit_weights_ratio": 0.0,
                 "calibset_size": 1024, "normalization": {"mean": RTM_MEAN, "std": RTM_STD}}
    yolo = ms.base_settings("normalization1 = normalization([0, 0, 0], [255, 255, 255])\n"
                            "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.6)\n")
    assert yolo["normalization"] == {"mean": [0.0, 0.0, 0.0], "std": [255.0, 255.0, 255.0]}
    assert yolo["auto_4bit_weights_ratio"] == 0.6 and yolo["optimization_level"] is None


def test_e2_dw16():
    s = ms.summarize(E2)
    assert s["dw16"] and s["sixteen_bit"] and not s["conv16"] and s["normalization"]
    assert s["script_extra"] == [DW16] and s["base"]["optimization_level"] == 1
    o = s["precision_overrides"][0]
    assert o["selector"] == "{dw*}" and o["precision_mode"] == "a16_w16"
    assert (o["bits_activation"], o["bits_weight"]) == (16, 16)


def test_e1_conv16():
    s = ms.summarize(E1)
    assert s["conv16"] and not s["dw16"]


def test_both_and_listed_layers():
    s = ms.summarize(E2 + "quantization_param([conv1, conv18], precision_mode=a16_w16)\n")
    assert s["dw16"] and s["conv16"] and len(s["precision_overrides"]) == 2


def test_no_overrides():
    s = ms.summarize(L1)
    assert s["precision_overrides"] == [] and not (s["dw16"] or s["conv16"] or s["sixteen_bit"])


def test_eight_bit_override_is_not_sixteen():
    s = ms.summarize("quantization_param({dw*}, precision_mode=a8_w8)\n")
    assert s["precision_overrides"][0]["bits_weight"] == 8 and not s["dw16"] and not s["sixteen_bit"]


def test_token_not_substring():
    """'dw' inside another layer name (e.g. 'pwdw_fuse') is not a depthwise selector."""
    assert not ms.summarize("quantization_param({pwdw_fuse*}, precision_mode=a16_w16)\n")["dw16"]


def test_empty_and_none():
    assert ms.summarize("")["commands"] == [] and ms.summarize(None)["precision_overrides"] == []
    assert ms.base_settings(None)["normalization"] is None


def test_check_against_record():
    rec = {"opt_level": 1, "ratio_requested": 0.0, "calibset_size": 1024,
           "normalization": {"mean": RTM_MEAN, "std": RTM_STD}}
    assert ms.check_against_record(E2, rec) == []
    drift = ms.check_against_record(E2, dict(rec, opt_level=2, ratio_requested=0.3))
    assert len(drift) == 2 and "optimization_level=1" in drift[0]
    assert ms.check_against_record(E2, dict(rec, normalization={"mean": [0, 0, 0], "std": [255, 255, 255]}))


def test_render_script_round_trip():
    """The optimize stage's own renderer: what it writes, model_script reads back unchanged."""
    from pipekit.models.optimize import OptimizeParams
    from pipekit.workflows.optimize.stages import render_script
    p = OptimizeParams.from_params(dict(
        model_name="rtmpose_m_halpe26_256x192", split_key="7cb208e3fdd9959c", opt_level=2, ratio=0.3,
        calibset_size=1024, calib_set="de8ba3ac4f5c172d", probe_set="2340c25ef7f884b9",
        mean=RTM_MEAN, std=RTM_STD, dfc_version="3.34.0", script_extra=[DW16, CONV16]))
    text = render_script(p)
    b = ms.base_settings(text)
    assert (b["optimization_level"], b["compression_level"]) == (2, 0)
    assert b["auto_4bit_weights_ratio"] == 0.3 and b["calibset_size"] == 1024
    assert b["normalization"] == {"mean": RTM_MEAN, "std": RTM_STD}
    assert ms.script_extra(text) == p.script_extra
    assert ms.summarize(text)["unparsed"] == []
    assert [c.cmd for c in ms.parse_script(text)[0]][:4] == ["normalization", "model_optimization_flavor",
                                                              "model_optimization_config", "model_optimization_config"]
    assert set(ms.parse_script(text)[0][i].cmd for i in range(4)) == set(ms.BASE_COMMANDS)
