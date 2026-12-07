"""
pipekit.edge.identity from fixture /proc, /sys and /etc trees; edge spec checks; the host observer's syntax.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from pipekit.edge import identity as ident

ROOT = Path(__file__).resolve().parents[1]               # setup/


@pytest.fixture
def tree(tmp_path):
    proc, sys_, etc = tmp_path / "proc", tmp_path / "sys", tmp_path / "etc"
    for d in (proc / "self", etc, sys_ / "bus/pci/devices/0000:00:10.0", sys_ / "bus/pci/devices/0000:00:01.0",
              sys_ / "class/thermal/thermal_zone0", sys_ / "class/powercap/intel-rapl:0", sys_ / "module/hailo_pci"):
        d.mkdir(parents=True)
    (proc / "cpuinfo").write_text("processor\t: 0\nmodel name\t: Intel Core Processor (Westmere)\n"
                                  "flags\t\t: fpu sse4_2 popcnt\nprocessor\t: 1\nmodel name\t: x\nflags\t: fpu\n")
    (proc / "meminfo").write_text("MemTotal:        8000000 kB\n")
    (proc / "stat").write_text("cpu  100 0 50 1000 5 1 2 7 0 0\ncpu0 1 2 3\n")
    (proc / "self" / "stat").write_text("123 (python (x)) R 1 2 3 4 5 6 7 8 9 10 300 40 0 0\n")
    (proc / "interrupts").write_text("           CPU0       CPU1\n 45:        10         5   PCI-MSI 1  hailo\n"
                                     " 46:         1         1   PCI-MSI 2  eth0\n")
    (etc / "os-release").write_text('ID=ubuntu\nVERSION_ID="22.04"\nPRETTY_NAME="Ubuntu 22.04.5 LTS"\n')
    h = sys_ / "bus/pci/devices/0000:00:10.0"
    for k, v in {"vendor": "0x1e60", "device": "0x2864", "current_link_speed": "8.0 GT/s PCIe",
                 "current_link_width": "2"}.items():
        (h / k).write_text(v + "\n")
    (sys_ / "bus/pci/devices/0000:00:01.0/vendor").write_text("0x8086\n")
    (sys_ / "class/thermal/thermal_zone0/type").write_text("acpitz\n")
    (sys_ / "class/powercap/intel-rapl:0/name").write_text("package-0\n")
    (sys_ / "module/hailo_pci/version").write_text("4.24.0\n")
    return proc, sys_, etc


def test_identity_readers(tree):
    proc, sys_, etc = tree
    c = ident.cpu(proc)
    assert c["cores"] == 2 and c["avx"] == [] and c["sse4_2"] and c["model"].endswith("(Westmere)")
    assert ident.memory_gb(proc) == pytest.approx(7.63, abs=0.01)
    assert ident.os_release(etc)["version_id"] == "22.04"
    [dev] = ident.pcie(sys_ / "bus/pci/devices")
    assert dev["bdf"] == "0000:00:10.0" and dev["device"] == "0x2864" and dev["link_width"] == "2"
    s = ident.sensors(sys_)
    assert s["rapl"][0]["name"] == "package-0" and s["thermal_zones"][0]["type"] == "acpitz"
    assert s["cpufreq"] is False


def test_counters_and_delta(tree):
    proc, _, _ = tree
    a = ident.counters(proc)
    assert a["cpu"]["steal"] == 7 and a["self_utime"] == 300 and a["self_stime"] == 40
    assert a["hailo_irq"] == {"hailo": 15}
    b = {**a, "cpu": {**a["cpu"], "user": 160, "steal": 9}, "self_utime": 310, "hailo_irq": {"hailo": 3}}
    d = ident.counter_delta(a, b)
    assert d["busy"] == 60 and d["steal"] == 2 and d["self_cpu"] == 10
    assert d["hailo_irq"] == {"hailo": 3}                  # dropped: the device was reopened, count from 0


def test_parse_identify_and_version():
    text = ("Executing on device: 0000:00:10.0\nIdentifying board\nControl Protocol Version: 2\n"
            "Firmware Version: 4.24.0 (release,app,extended context switch buffer)\n"
            "Serial Number: HLLWMB0214600100\nPart Number: HM218B1C2LA\nProduct Name: HAILO-8 AI ACC M.2 M KEY\n")
    d = ident.parse_identify(text)
    assert d["serial_number"] == "HLLWMB0214600100" and d["firmware_version"].startswith("4.24.0")
    assert ident.parse_version("HailoRT-CLI version 4.24.0") == "4.24.0"


def test_check_spec():
    facts = {"os": {"version_id": "22.04"}, "python": "3.10.12", "virtualization": "kvm",
             "hailo": {"cli_version": "4.24.0", "firmware_version": "4.24.0", "serial_number": "S1"},
             "pcie": [{"vendor": "0x1e60", "device": "0x2864", "link_speed": "8.0 GT/s PCIe", "link_width": "2"}]}
    spec = {"hard": {"os_release": "22.04", "python": "3.10", "hailort": "4.24.0", "firmware": "4.24.0",
                     "device": {"vendor": "0x1e60", "device": "0x2864"}},
            "soft": {"pcie": "8.0 GT/s PCIe x2", "module_serial": "OTHER", "virtualized": True, "colour": "x"}}
    res = {c["key"]: c["result"] for c in ident.check_spec(spec, facts)}
    assert all(res[k] == "pass" for k in ("os_release", "python", "hailort", "firmware", "device", "pcie", "virtualized"))
    assert res["module_serial"] == "warn" and res["colour"] == "warn"
    res = {c["key"]: c["result"] for c in ident.check_spec({"hard": {"hailort": "4.23.0"}}, facts)}
    assert res["hailort"] == "fail"


def test_environment_id():
    assert ident.environment_id("/home/max/envs/edge-ce7b1688306e") == "ce7b1688306e"
    assert ident.environment_id("/home/max/envs/torch-cuda") is None


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_host_observer_syntax():
    script = ROOT / "pve" / "host_observer.sh"
    if not script.exists():
        pytest.skip(f"{script} not in this checkout")
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
