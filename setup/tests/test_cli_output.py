"""
pipekit.hailo.cli_output against text copied from the 2026-12-07 sweep (out_20261207T0013Z, VM 103).

Run from setup/:  python -m pytest tests/test_cli_output.py -q
"""
from __future__ import annotations

import pytest

from pipekit.hailo import cli_output as co

ENV = """utc_start 2026-12-07T00:13:35.967Z
host capstone-edgesim
5.15.0-198-generic
settings T=15 REPS=3 COOL=120 IDLE=20 WARM=5 SP=1100 AF=256 PM=performance
HailoRT-CLI version 4.24.0
Executing on device: 0000:01:00.0
Identifying board
Control Protocol Version: 2
Firmware Version: 4.24.0 (release,app,extended context switch buffer)
Logger Version: 0
Device Architecture: HAILO8
Serial Number: HLLWMB0214600100
Part Number: HM218B1C2LA
Product Name: HAILO-8 AI ACCELERATOR M.2 B+M KEY MODULE

pcie 0000:01:00.0 8.0 GT/s PCIe x2
model name\t: Westmere E56xx/L56xx/X56xx (Nehalem-C)
4
avx_flags
utc_end 2026-12-07T05:24:00.457Z
"""

HEF = """Architecture HEF was compiled for: HAILO8
Network group name: rtmw_l_384x288, Multi Context - Number of contexts: 8
    Network name: rtmw_l_384x288/rtmw_l_384x288
        VStream infos:
            Input  rtmw_l_384x288/input_layer1 UINT8, NHWC(384x288x3)
            Output rtmw_l_384x288/conv59 UINT8, FCR(80x80x64)
"""

POWER = """Executing on device: 0000:01:00.0
[HailoRT] [warning] Using the overcurrent protection dvm for power measurement will disable the overcurrent protection.
If only taking one measurement, the protection will resume automatically.
If doing continuous measurement, to enable overcurrent protection again you have to stop the power measurement on this dvm.
Measuring power consumption over 20 seconds:
Total samples: 34
Max value (W): 0.898984
Min value (W): 0.895158
Average value (W): 0.895383
Average time per sample (ms): 573.618
"""

BENCH_CSV = """net_name,fps,hw_only_fps,num_of_frames,num_of_frames_hw_only,hw_latency,overall_latency,min_power,average_power,max_power
yolov8m_pose_640,52.4454,52.4451,787,787,17.3209,,2.68165,2.70416,2.72373
"""

RUN_CSV = """net_name,status,status_description,fps,num_of_frames,send_rate,recv_rate,hw_latency,overall_latency,min_power,average_power,max_power,min_current,average_current,max_current,min_temp,average_temp,max_temp
yolov8m_pose_640,0,HAILO_SUCCESS,,787,,,17.3217,19.0035,2.74286,2.76449,2.78494,,,,63.0139,65.3975,66.3526
"""

COUNTERS = """utc 2026-12-07T00:13:36.351Z
cpu  6647 0 3854 2551367 596 0 351 105 0 0
hailo: no line
"""

STEPS = "step\tutc_start\tutc_end\trc\nparse_hef\t2026-12-07T00:13:36.354Z\t2026-12-07T00:13:36.369Z\t0\nwarmup\ta\tb\t2\n"

SHA = """f2ff2e14f6306d18eeae2039d46edd9cfee77a895895955c6ee502f3c86a87ba  bench/data/compiled/yolov8m_pose_640/cc446beaf2cc7806/yolov8m_pose_640.hef
fa7d82ddaa0249b325b11130b7cb3b9ba319facdbf7e707473299d6f61219243  bench/probe_bin/a890e2e06847bd58.bin
"""


def test_csv_rows(tmp_path):
    b, r, empty = tmp_path / "b.csv", tmp_path / "r.csv", tmp_path / "e.csv"
    b.write_text(BENCH_CSV)
    r.write_text(RUN_CSV)
    empty.write_text(BENCH_CSV.splitlines()[0] + "\n")
    row = co.read_csv_row(b)
    assert row["net_name"] == "yolov8m_pose_640" and row["fps"] == pytest.approx(52.4454)
    assert row["overall_latency"] is None                       # empty cell
    run = co.read_csv_row(r)
    assert run["status_description"] == "HAILO_SUCCESS" and run["status"] == 0.0
    assert run["max_temp"] == pytest.approx(66.3526) and run["fps"] is None
    with pytest.raises(ValueError, match="no data row"):
        co.read_csv_row(empty)


def test_parse_hef():
    h = co.parse_hef(HEF)
    assert h["arch"] == "HAILO8" and h["contexts"] == 8
    assert h["groups"] == [{"name": "rtmw_l_384x288", "kind": "multi", "contexts": 8}]
    assert h["networks"] == ["rtmw_l_384x288/rtmw_l_384x288"]
    assert h["inputs"][0] == {"direction": "input", "name": "rtmw_l_384x288/input_layer1", "dtype": "UINT8",
                              "format": "NHWC", "shape": "384x288x3"}
    assert h["outputs"][0]["format"] == "FCR" and h["unparsed"] == []


def test_contexts_single_and_missing():
    assert co.parse_contexts("Network group name: x, Single Context") == 1
    assert co.parse_hef("Network group name: x, Single Context")["contexts"] == 1
    assert co.parse_contexts("nothing here") is None


def test_measure_power():
    p = co.parse_measure_power(POWER)
    assert p == {"duration_s": 20.0, "samples": 34, "max_w": 0.898984, "min_w": 0.895158,
                 "average_w": 0.895383, "sample_ms": 573.618, "overcurrent_warning": True}
    assert co.parse_idle(POWER) == pytest.approx(0.895383)
    assert co.parse_idle("") is None


def test_env():
    e = co.parse_env(ENV)
    assert e["utc_start"] == "2026-12-07T00:13:35.967Z" and e["utc_end"] == "2026-12-07T05:24:00.457Z"
    assert e["host"] == "capstone-edgesim" and e["kernel"] == "5.15.0-198-generic"
    assert e["settings"]["T"] == "15" and e["settings"]["PM"] == "performance"
    assert e["hailortcli"] == "4.24.0" and e["cpus"] == 4 and e["avx_flags"] == []
    assert e["cpu_model"].startswith("Westmere")
    assert e["pcie"] == [{"bdf": "0000:01:00.0", "speed": "8.0 GT/s PCIe", "width": 2}]
    assert e["identify"]["serial"] == "HLLWMB0214600100" and e["identify"]["part"] == "HM218B1C2LA"
    assert e["identify"]["firmware"] == "4.24.0" and e["identify"]["arch"] == "HAILO8"
    assert e["unparsed"] == []


def test_counters():
    c = co.parse_counters(COUNTERS)
    assert c["utc"] == "2026-12-07T00:13:36.351Z" and c["hailo_interrupts"] is None
    assert c["cpu"]["user"] == 6647 and c["cpu"]["idle"] == 2551367 and c["cpu"]["guest_nice"] == 0
    line = " 45:  1  2  IR-PCI-MSI 524288-edge  hailo"
    assert co.parse_counters(COUNTERS.replace("hailo: no line", line))["hailo_interrupts"] == line.strip()


def test_steps_and_sha():
    s = co.parse_steps(STEPS)
    assert [(r["step"], r["rc"]) for r in s] == [("parse_hef", 0), ("warmup", 2)]
    sha = co.parse_sha256_lines(SHA)
    assert len(sha) == 2 and sha[0]["path"].endswith("yolov8m_pose_640.hef") and len(sha[1]["sha256"]) == 64
