"""Module: network_probe.py

Separation of Concerns: Network Layer-2 / Layer-3 diagnostics. Checks ping
reachability, dynamic ARP table parsing, and Darwin kernel ARP management.
"""

import re
import subprocess
from typing import Dict, Tuple
from capstone_tools.config import CAMERAS, VLAN_INTERFACE, IS_LINUX

def ping(ip, count=3, timeout_sec=2):
  w = str(timeout_sec) if IS_LINUX else str(timeout_sec * 1000)
  res = subprocess.run(["ping", "-c", str(count), "-W", w, ip],
                       capture_output=True, text=True)
  if res.returncode != 0:
    return False, 0.0, 100.0
  loss = re.search(r"([\d\.]+)% packet loss", res.stdout)
  rtt = re.search(r"(?:round-trip|rtt) [^=]+ = [\d\.]+/([\d\.]+)/", res.stdout)
  pl = float(loss.group(1)) if loss else 0.0
  return pl < 100.0, float(rtt.group(1)) if rtt else 0.0, pl

def flush_arp(ip, interface=VLAN_INTERFACE):
  cmd = (["sudo", "ip", "neigh", "del", ip, "dev", interface] if IS_LINUX
         else ["sudo", "arp", "-d", ip])
  return subprocess.run(cmd, capture_output=True).returncode == 0

def set_static_arp(ip, mac, interface=VLAN_INTERFACE):
  cmd = (["sudo", "ip", "neigh", "replace", ip, "lladdr", mac,
          "dev", interface, "nud", "permanent"] if IS_LINUX
         else ["sudo", "arp", "-s", ip, mac, "-i", interface])
  return subprocess.run(cmd, capture_output=True).returncode == 0

def get_arp_table(interface=VLAN_INTERFACE):
  if IS_LINUX:
    out = subprocess.run(["ip", "neigh", "show", "dev", interface],
                         capture_output=True, text=True).stdout
    pat = r"^([\d\.]+) lladdr ([0-9a-fA-F:]+)"
  else:
    out = subprocess.run(["arp", "-an", "-i", interface],
                         capture_output=True, text=True).stdout
    pat = r"\(([\d\.]+)\) at ([0-9a-fA-F:]+)"
  return {m.group(1): m.group(2).lower()
          for line in out.splitlines() if (m := re.search(pat, line))}

def diagnose_all() -> None:
  """Runs a complete network diagnostics report across configured cameras."""
  print("=" * 60)
  print(f"Network Diagnostics on Interface '{VLAN_INTERFACE}'")
  print("=" * 60)
  arp_entries = get_arp_table(VLAN_INTERFACE)

  for key, cam in CAMERAS.items():
    alive, rtt, loss = ping(cam.target_ip, count=2)
    arp_mac = arp_entries.get(cam.target_ip, "NOT RESOLVED")
    status_str = f"ONLINE ({rtt:.2f} ms)" if alive else "OFFLINE"
    print(f"[{key.upper()}] {cam.name}")
    print(f"  Target IP  : {cam.target_ip} ({status_str})")
    print(f"  Expected MAC: {cam.mac_str}")
    print(f"  ARP Table  : {arp_mac}")
    print(f"  Switch Port: {cam.switch_port}")
    print("-" * 60)


if __name__ == "__main__":
  diagnose_all()
