"""
chip_read on a fabricated chip_pilot.sh output (formats copied from the 2026-12-06 pilot).
Run from setup/:  python tests/test_chip_read.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capstone_tools.chip_read import drift_summary, parse_contexts, parse_idle, read_run   # noqa: E402

BENCH_H = "net_name,fps,hw_only_fps,num_of_frames,num_of_frames_hw_only,hw_latency,overall_latency,min_power,average_power,max_power"
RUN_H = ("net_name,status,status_description,fps,num_of_frames,send_rate,recv_rate,hw_latency,overall_latency,"
         "min_power,average_power,max_power,min_current,average_current,max_current,min_temp,average_temp,max_temp")
IDLE = """Measuring power consumption over 20 seconds:
Total samples: 34
Max value (W): 0.895158
Min value (W): 0.895158
Average value (W): 0.895158
"""
PARSE = "Architecture HEF was compiled for: HAILO8\nNetwork group name: m, Multi Context - Number of contexts: {}\n"


def hef_dir(run, name, sha, ctx, fps, lat, watts, temps, rc="0"):
    d = run / name
    d.mkdir()
    (d / "inputs.sha256").write_text(f"{sha}  bench/data/x.hef\nabc  bench/probe_bin/p.bin\n")
    (d / "parse_hef.txt").write_text(PARSE.format(ctx))
    (d / "idle_power.txt").write_text(IDLE)
    (d / "steps.tsv").write_text("step\tutc_start\tutc_end\trc\nparse_hef\ta\tb\t0\nrun_1\ta\tb\t" + rc + "\n")
    (d / "warmup.csv").write_text(RUN_H + f"\nm,0,HAILO_SUCCESS,,100,,,{lat},,,,,,,,{temps[0] - 5},{temps[0] - 4},{temps[0] - 3}\n")
    for i, (f, w, t) in enumerate(zip(fps, watts, temps), 1):
        (d / f"benchmark_{i}.csv").write_text(BENCH_H + f"\nm,{f},{f},787,787,{lat},,{w - 0.02},{w},{w + 0.02}\n")
        (d / f"run_{i}.csv").write_text(RUN_H + f"\nm,0,HAILO_SUCCESS,,787,,,{lat},{lat + 1.7},,{w + 0.05},,,,,{t - 2},{t},{t + 1}\n")


def main():
    assert parse_contexts(PARSE.format(3)) == 3 and parse_contexts("Single Context") == 1 and parse_contexts("x") is None
    assert abs(parse_idle(IDLE) - 0.895158) < 1e-9
    with tempfile.TemporaryDirectory() as t:
        run = Path(t)
        index = {"aaa": {"hef_sha256": "aaa", "model_name": "yolov8m_pose_640", "opt_level": 0, "ratio_requested": 0.0,
                         "compile_key": "cc446beaf2cc7806", "contexts": 3},
                 "bbb": {"hef_sha256": "bbb", "model_name": "yolov8m_pose_640", "opt_level": 4, "ratio_requested": 0.6,
                         "compile_key": "0599291cace6b0b6", "contexts": 3}}
        hef_dir(run, "20261206T225000Z_yolov8m_L0_r0_cc446bea_drift0", "aaa", 3, [52.35, 52.35, 52.44], 17.32,
                [2.70, 2.82, 2.90], [65.4, 72.8, 77.8])
        hef_dir(run, "20261206T225332Z_yolov8m_L4_r0.6_0599291c", "bbb", 4, [55.945, 55.945, 55.945], 17.01,
                [2.94, 3.00, 3.05], [79.1, 82.4, 84.3], rc="1")
        hef_dir(run, "20261206T230037Z_yolov8m_L0_r0_cc446bea_drift1", "aaa", 3, [52.35, 52.45, 52.45], 17.32,
                [2.88, 2.97, 3.03], [76.5, 81.3, 84.1])
        hef_dir(run, "20261206T230400Z_unknown", "zzz", 2, [100.0], 5.0, [2.0], [70.0])
        rows = read_run(run, index)
        by = {r["label"]: r for r in rows}
        a = by["yolov8m_L0_r0_cc446bea_drift0"]
        assert a["drift"] and a["reps"] == 3 and abs(a["fps"] - 52.38) < 0.01 and abs(a["fps_spread_pct"] - 0.172) < 0.01
        assert abs(a["fps_x_latency"] - 52.38 * 17.32 / 1000) < 1e-3 and a["idle_w"] == 0.895158
        assert abs(a["mj_per_frame"] - 2.80667 / 52.38 * 1000) < 0.05 and a["mj_above_idle"] < a["mj_per_frame"]
        assert abs(a["temp_start_c"] - 61.4) < 1e-6 and a["notes"] == ""
        b = by["yolov8m_L4_r0.6_0599291c"]
        assert not b["drift"] and "contexts: HEF 4, record 3" in b["notes"] and b["steps_failed"] == ["run_1"]
        assert "not in the index" in by["unknown"]["notes"]
        ds = drift_summary(rows)
        assert ds["n"] == 2 and ds["w_per_c"] > 0 and ds["fps_spread_pct"] < 0.2
        json.dumps(rows)
        print("chip_read ok: parse, repeats and spread, derived values, context check, failed steps, index join, drift")
    print("all passed")


if __name__ == "__main__":
    main()
