"""Configuration constants and hardware mappings for OAK-D PoE setup on VLAN 85.

Host-specific values (VLAN interface, local IP) are chosen by hostname so the
same file works on the Mac Studio, VM 102 (capstone-ws) and VM 103
(capstone-edgesim). Override either value with OAK_IFACE / OAK_LOCAL_IP.
"""
import os
import socket
import sys
from dataclasses import dataclass
from typing import Dict

IS_LINUX = sys.platform.startswith("linux")

# hostname -> (VLAN 85 interface, this host's VLAN 85 IP)
_HOSTS = {
    "capstone-ws":      ("enp6s19", "192.168.85.20"),
    "capstone-edgesim": ("enp6s19", "192.168.85.30"),
}
# Mac Studio (any hostname on macOS) falls back to vlan0 / .10.
# An unknown Linux host gets no IP, so bootstrap refuses to run rather than guess.
_DEFAULT = ("enp6s19", None) if IS_LINUX else ("vlan0", "192.168.85.10")

_hostname = socket.gethostname().split(".")[0]
VLAN_INTERFACE, LOCAL_IP = _HOSTS.get(_hostname, _DEFAULT)
VLAN_INTERFACE = os.environ.get("OAK_IFACE", VLAN_INTERFACE)
LOCAL_IP = os.environ.get("OAK_LOCAL_IP", LOCAL_IP)

NETMASK = "255.255.255.0"
GATEWAY = "192.168.85.1"          # placeholder flashed to cameras; never assign
BROADCAST_IP = "255.255.255.255"
SUBNET_BROADCAST = "192.168.85.255"


@dataclass(frozen=True)
class CameraEndpoint:
  name: str
  target_ip: str
  mac_bytes: bytes
  mac_str: str
  switch_port: str


CAMERAS: Dict[str, CameraEndpoint] = {
    "front": CameraEndpoint(
        name="OAK-D Front (S1)",
        target_ip="192.168.85.101",
        mac_bytes=b"\x44\xa9\x2c\x3e\x35\x1c",
        mac_str="44:a9:2c:3e:35:1c",
        switch_port="1/0/2",
    ),
    "side": CameraEndpoint(
        name="OAK-D Side (S2)",
        target_ip="192.168.85.102",
        mac_bytes=b"\x44\xa9\x2c\x3f\x30\x8f",
        mac_str="44:a9:2c:3f:30:8f",
        switch_port="1/0/1",
   ),
        "side2": CameraEndpoint(
        name="OAK-D Side 2 (S2-New)",
        target_ip="192.168.85.103",
        mac_bytes=b"\x44\xa9\x2c\x3e\xfd\xad",
        mac_str="44:a9:2c:3e:fd:ad",
        switch_port="1/0/3",
    ),
}

MAC_TO_IP = {cam.mac_bytes: cam.target_ip for cam in CAMERAS.values()}
