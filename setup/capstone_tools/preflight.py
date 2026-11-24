"""
Checks that run before record.py opens any camera.
Network layer only: reachable, adn the expected MAC on the IP.
The real-load stream check runs inside record.py on the recording's
own pipeline, because a separate test session reboots the camera,
and a reboot is when a camera can come back on a 100 Mbit/s link.
"""
import time
from typing import Any, Dict, List

from capstone_tools.config import CAMERAS, VLAN_INTERFACE
from capstone_tools.network_probe import get_arp_table, ping


def wait_online(ip: str, timeout_s : int = 30) -> bool:
    """
    Wait for an OAK PoE device to come online.
    OAK PoE devices reboot to the bootloader after a session closes (~5-15 s offline).
    """
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if ping(ip, count=1, timeout_sec=1)[0]:
            return True
        time.sleep(0.5)
    return False

def check_network(keys: List[str], timeout_s: int=30) -> List[Dict[str, Any]]:
    results = []
    for k in keys:
        cam = CAMERAS[k]
        online = wait_online(cam.target_ip, timeout_s)
        rtt = ping(cam.target_ip, count=1, timeout_sec=1)[1] if online else 0.0
        arp = get_arp_table(VLAN_INTERFACE).get(cam.target_ip)              # read after the pings
        if not online:
            status, detail = "fail", f"offline after {timeout_s} s"
        elif arp is None:
            status, detail = "warn", "ARP unresolved"
        elif arp != cam.mac_str.lower():
            status, detail = "fail", f"MAC {arp} != expected {cam.mac_str} (wrong camera on the IP?)"
        else:
            status, detail = "pass", ""
        results.append({
            "camera": k,
            "ip": cam.target_ip,
            "online": online,
            "rtt_ms": round(rtt, 2),
            "arp_mac": arp,
            "expected_mac": cam.mac_str,
            "status": status,
            "detail": detail
        })
    return results