"""
Edge prerequisites (C1, C2, C3, C5 of claude/remaining_work_plan_2026-12-05.org):

    C1  DFC optional: a venv target without runtime.dfc_bin loads; run_one.sh passes --dfc-bin only when set;
        HostSettings(dfc_bin=None) serializes as null
    C2  probe() tags a host with a Hailo-8 PCI device and a /dev/hailo* node as "hailo8"
    C3  targets extend a base (edge_base.yaml); the edge launcher refuses a venv other than edge-<ID>
    C5  kpt_probe's cut-layout functions live in pipekit.eval.cut_layout (same objects re-exported)

Run from setup/:  python -m pytest tests/test_edge_prereqs.py -q
"""
from __future__ import annotations

import inspect
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pipekit.core import bundle as bd
from pipekit.core.capabilities import _accelerator_tags
from pipekit.models.settings import HostSettings

TARGETS = Path(__file__).resolve().parents[1] / "pipekit" / "targets"


def _yaml(p: Path, text: str) -> Path:
    p.write_text(text)
    return p


# ------------------------------------------------------------------ C3: extends

def test_extends_merges_and_records_chain(tmp_path):
    _yaml(tmp_path / "base.yaml", """
profile: {platform: linux-x86_64, gpus: [], tags: [hailo8]}
runtime: {kind: venv, python: /venv/edge-abc/bin/python, environment_id: abc}
launch: {kind: local, parallel: 1}
edge: {hard: {hailort: "4.24.0"}, soft: {}, observers: [self]}
""")
    child = _yaml(tmp_path / "child.yaml", """
extends: base.yaml
name: child
profile: {cpus: 4, mem_gb: 7, disk_gb: 40}
launch: {scratch: /s}
edge: {soft: {pcie: x2}, observers: [self, proxmox_host]}
""")
    t = bd.load_target(child)
    assert t.name == "child" and t.profile.cpus == 4 and t.profile.tags == frozenset({"hailo8"})
    assert t.launch == {"kind": "local", "parallel": 1, "scratch": "/s"}
    assert t.raw["edge"]["hard"] == {"hailort": "4.24.0"} and t.raw["edge"]["soft"] == {"pcie": "x2"}
    assert t.raw["edge"]["observers"] == ["self", "proxmox_host"]              # lists replace, not append
    assert t.raw["extends"] == ["base.yaml", "child.yaml"]
    assert "dfc_bin" not in t.runtime                                          # C1: allowed for venv


def test_extends_cycle_and_missing_name(tmp_path):
    _yaml(tmp_path / "a.yaml", "extends: b.yaml\n")
    _yaml(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        bd.read_target_yaml(tmp_path / "a.yaml")
    base = _yaml(tmp_path / "base.yaml", "profile: {cpus: 1, mem_gb: 1}\nruntime: {python: p}\nlaunch: {kind: local}\n")
    with pytest.raises(ValueError, match="name"):
        bd.load_target(base)


def test_apptainer_still_needs_dfc_bin(tmp_path):
    t = _yaml(tmp_path / "t.yaml", """
name: t
profile: {cpus: 1, mem_gb: 1}
runtime: {kind: apptainer, python: /opt/dfc/bin/python, image: x.sif, image_sha256: ab}
launch: {kind: local}
""")
    with pytest.raises(ValueError, match="dfc_bin"):
        bd.load_target(t)


def test_repository_edge_targets_load():
    t = bd.load_target(TARGETS / "edgesim.yaml")
    assert t.name == "edgesim" and t.raw["extends"] == ["edge_base.yaml", "edgesim.yaml"]
    assert "hailo8" in t.profile.tags and t.launch["parallel"] == 1 and "dfc_bin" not in t.runtime
    assert t.runtime["python"].endswith(f"edge-{t.runtime['environment_id']}/bin/python")
    assert t.raw["edge"]["observers"] == ["self", "proxmox_host"]
    assert t.raw["edge"]["hard"]["hailort"] == "4.24.0" and t.raw["edge"]["soft"]["module_serial"]
    for name in ("local.yaml", "hpc.yaml"):                                    # existing targets unchanged
        if (TARGETS / name).is_file():
            assert bd.read_target_yaml(TARGETS / name)["extends"] == [name]


# ------------------------------------------------------------------ C1 / C3: rendered scripts

def _render(tmp_path, target_text: str) -> Path:
    t = bd.load_target(_yaml(tmp_path / "t.yaml", target_text))
    out = tmp_path / "b"
    out.mkdir()
    bd._render(out, t, {"path": "setup/pipekit"}, 3, "t-20261207T000000Z-abcdef")
    return out


EDGE = """
name: e
profile: {cpus: 4, mem_gb: 7}
runtime: {kind: venv, python: /home/max/envs/edge-abc123/bin/python, environment_id: abc123}
launch: {kind: local, parallel: 1, scratch: /s}
"""


def test_run_one_passes_dfc_only_when_set(tmp_path):
    out = _render(tmp_path, EDGE)
    run_one = (out / "run_one.sh").read_text()
    assert '${DFC_BIN:+--dfc-bin "$DFC_BIN"}' in run_one and "DFC_BIN:?" not in run_one
    launch = (out / "launch.sh").read_text()
    assert "DFC_BIN=''" in launch and "*-abc123)" in launch
    # the shell expansion itself: empty -> no argument; set -> two arguments
    for value, expected in (("", []), ("/d/bin", ["--dfc-bin", "/d/bin"])):
        got = subprocess.run(["bash", "-c", 'DFC_BIN="$1"; printf "%s\\n" ${DFC_BIN:+--dfc-bin "$DFC_BIN"}', "_", value],
                             capture_output=True, text=True, check=True).stdout.split()
        assert got == expected


def test_environment_check_refuses_another_venv(tmp_path):
    out = _render(tmp_path, EDGE)
    launch = (out / "launch.sh").read_text()
    check = launch[launch.index("case "):launch.index("esac") + 4]
    fake = tmp_path / "py"
    for prefix, rc in (("/home/max/envs/edge-abc123", 0), ("/home/max/envs/edge-94f7f312f9c9", 1)):
        fake.write_text(f"#!/bin/sh\necho {prefix}\n")
        fake.chmod(0o755)
        r = subprocess.run(["bash", "-c", f'PIPEKIT_PYTHON={fake}\n{check}'], capture_output=True, text=True)
        assert r.returncode == rc


def test_no_environment_id_no_check(tmp_path):
    out = _render(tmp_path, EDGE.replace(", environment_id: abc123", ""))
    assert "case " not in (out / "launch.sh").read_text()


def test_settings_without_dfc():
    d = HostSettings(artifact_root=Path("/a"), model_cache=Path("/m"), dfc_bin=None).to_dict()
    assert d == {"artifact_root": "/a", "model_cache": "/m", "dfc_bin": None}


def test_task_run_dfc_optional():
    from pipekit.core.task import task_run
    assert inspect.signature(task_run).parameters["dfc_bin"].default is None


# ------------------------------------------------------------------ C2: accelerator tags

def _fake_host(tmp_path, devices: dict[str, tuple[str, str]], dev_nodes: list[str]):
    pci, dev = tmp_path / "pci", tmp_path / "dev"
    pci.mkdir()
    dev.mkdir()
    for bdf, (vendor, device) in devices.items():
        (pci / bdf).mkdir()
        (pci / bdf / "vendor").write_text(vendor + "\n")
        (pci / bdf / "device").write_text(device + "\n")
    for n in dev_nodes:
        (dev / n).write_text("")
    return pci, dev


def test_hailo8_detected(tmp_path):
    pci, dev = _fake_host(tmp_path, {"0000:00:02.0": ("0x8086", "0x1234"), "0000:01:00.0": ("0x1e60", "0x2864")},
                          ["hailo0"])
    assert _accelerator_tags(pci, dev) == frozenset({"hailo8"})


def test_no_device_node_no_tag(tmp_path):
    pci, dev = _fake_host(tmp_path, {"0000:01:00.0": ("0x1e60", "0x2864")}, [])          # driver not loaded
    assert _accelerator_tags(pci, dev) == frozenset()


def test_unknown_hailo_device(tmp_path):
    pci, dev = _fake_host(tmp_path, {"0000:01:00.0": ("0x1e60", "0x45c4")}, ["hailo0"])
    assert _accelerator_tags(pci, dev) == frozenset({"hailo"})


# ------------------------------------------------------------------ C5: cut layout

def test_cut_layout_moved_not_copied():
    from pipekit.eval import cut_layout as cl
    kp = pytest.importorskip("capstone_tools.kpt_probe")
    for name in ("dfc_to_cut", "dfc_to_nchw", "to_cut_layout", "match_outputs", "split_cuts", "check_cuts"):
        assert getattr(kp, name) is getattr(cl, name)


def test_cut_layout_behaviour():
    from pipekit.eval.cut_layout import dfc_to_cut, dfc_to_nchw, match_outputs, rows, split_cuts
    a = np.arange(2 * 1 * 4 * 3, dtype=np.float32).reshape(2, 1, 4, 3)        # (N, 1, C, R)
    assert dfc_to_cut(a, [1, 3, 4]).shape == (2, 3, 4)
    y = np.zeros((2, 80, 80, 64), np.float32)                                    # (N, H, W, C)
    assert dfc_to_nchw(y, [1, 64, 80, 80]).shape == (2, 64, 80, 80)
    m = match_outputs({"o0": np.zeros((1, 1, 384, 26)), "o1": np.zeros((1, 1, 512, 26))},
                      {"x": [1, 26, 384], "y": [1, 26, 512]})
    assert m["x"].shape == (1, 26, 384) and m["y"].shape == (1, 26, 512)
    assert rows(np.zeros((1, 64, 2, 3))).shape == (1, 6, 64)
    assert split_cuts({"cut_tensors": [{"tensor": "t", "shape": [1, 26, 48]}]}) == {"t": (1, 26, 48)}
