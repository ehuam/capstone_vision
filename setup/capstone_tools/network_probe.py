"""Module: network_probe.py

Separation of Concerns: Network Layer-2 / Layer-3 diagnostics. Checks ping
reachability, dynamic ARP table parsing, and Darwin kernel ARP management.
"""

import re
import subprocess
from typing import Dict, Tuple
from capstone_tools.config import CAMERAS, VLAN_INTERFACE


def ping(
    ip: str, count: int = 3, timeout_sec: int = 2
) -> Tuple[bool, float, float]:
  """Pings an IP address using system ping.

  Returns: (is_reachable, avg_rtt_ms, packet_loss_pct)
  """
  cmd = ["ping", "-c", str(count), "-W", str(timeout_sec * 1000), ip]
  res = subprocess.run(
      cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
  )
  if res.returncode != 0:
    return False, 0.0, 100.0

  loss_match = re.search(r"([\d\.]+)% packet loss", res.stdout)
  packet_loss = float(loss_match.group(1)) if loss_match else 0.0

  rtt_match = re.search(r"round-trip [^=]+ = [\d\.]+/([\d\.]+)/", res.stdout)
  avg_rtt = float(rtt_match.group(1)) if rtt_match else 0.0

  return packet_loss < 100.0, avg_rtt, packet_loss


def flush_arp(ip: str) -> bool:
  """Deletes an IP entry from Darwin ARP cache."""
  cmd = ["sudo", "arp", "-d", ip]
  res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
  return res.returncode == 0


def set_static_arp(ip: str, mac: str, interface: str = VLAN_INTERFACE) -> bool:
  """Sets a static ARP entry for immediate L2 reachability without broadcast delays."""
  cmd = ["sudo", "arp", "-s", ip, mac, "-i", interface]
  res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
  return res.returncode == 0


def get_arp_table(interface: str = VLAN_INTERFACE) -> Dict[str, str]:
  """Reads system ARP cache filtered by interface. Returns mapping of {ip: mac}."""
  cmd = ["arp", "-an", "-i", interface]
  res = subprocess.run(
      cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
  )
  table = {}
  for line in res.stdout.splitlines():
    match = re.search(r"\(([\d\.]+)\) at ([0-9a-fA-F:]+)", line)
    if match:
      table[match.group(1)] = match.group(2).lower()
  return table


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
