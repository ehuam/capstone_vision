"""Configuration constants and hardware mappings for OAK-D PoE setup on VLAN 85."""
from dataclasses import dataclass
from typing import Dict

VLAN_INTERFACE = "vlan0"
LOCAL_IP = "192.168.85.10"
NETMASK = "255.255.255.0"
GATEWAY = "192.168.85.1"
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
        switch_port="gi15",
    ),
    "side": CameraEndpoint(
        name="OAK-D Side (S2)",
        target_ip="192.168.85.102",
        mac_bytes=b"\x44\xa9\x2c\x3f\x30\x8f",
        mac_str="44:a9:2c:3f:30:8f",
        switch_port="gi16",
    ),
}

MAC_TO_IP = {cam.mac_bytes: cam.target_ip for cam in CAMERAS.values()}
