"""Module: device_eeprom.py

Separation of Concerns: Hardware Bootloader & Non-Volatile EEPROM Persistence.
Writes static IP, Netmask, and Gateway directly to camera flash storage using
DepthAI's exact positional arguments.
"""

from typing import Tuple
from capstone_tools.config import CAMERAS, GATEWAY, NETMASK


def flash_static_ip(
    target_ip: str, netmask: str = NETMASK, gateway: str = GATEWAY
) -> Tuple[bool, str]:
  """Connects to an OAK-D device via DepthAI bootloader and writes permanent static IPv4.

  DepthAI C++ binding requires exactly 3 positional string arguments:
    conf.setStaticIPv4(ip, mask, gateway)
  """
  try:
    import depthai as dai
  except ImportError:
    return False, "DepthAI library not found in Python environment."

  try:
    dev_info = dai.DeviceInfo(target_ip)
    bl = dai.DeviceBootloader(dev_info)

    conf = dai.DeviceBootloader.Config()
    # Exactly 3 positional string parameters required by pybind11
    conf.setStaticIPv4(target_ip, netmask, gateway)

    success, err_msg = bl.flashConfig(conf)
    if success:
      return True, f"Successfully persisted {target_ip} to EEPROM."
    else:
      return False, f"Bootloader flash error: {err_msg}"
  except Exception as e:
    return False, f"Exception during EEPROM flash: {e}"


def flash_all_configured_devices() -> None:
  print("=" * 60)
  print("Flashing Static IP Configuration to EEPROM")
  print("=" * 60)
  for key, cam in CAMERAS.items():
    print(f"Connecting to {cam.name} at {cam.target_ip}...")
    ok, msg = flash_static_ip(cam.target_ip)
    prefix = "[SUCCESS]" if ok else "[FAILED]"
    print(f"  {prefix} {msg}")


if __name__ == "__main__":
  flash_all_configured_devices()
