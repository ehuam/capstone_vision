"""Module: device_scanner.py

Separation of Concerns: DepthAI device discovery and hardware property
inspection. Handles differences between DeviceBootloader discovery
(unbooted/standby) and Device discovery (active pipelines), inspecting
properties via 'deviceId'.
"""

from typing import Any, Dict, List


def scan_depthai_devices() -> List[Dict[str, Any]]:
  """Scans for all OAK devices across network subnets.

  Checks both dai.Device.getAllAvailableDevices() and
  dai.DeviceBootloader.getAllAvailableDevices().
  """
  try:
    import depthai as dai
  except ImportError:
    print("[!] depthai module is not installed.")
    return []

  results = []
  seen_ids = set()

  for method_name, method in [
      ("dai.Device.getAllAvailableDevices", dai.Device.getAllAvailableDevices),
      (
          "dai.DeviceBootloader.getAllAvailableDevices",
          dai.DeviceBootloader.getAllAvailableDevices,
      ),
  ]:
    try:
      devs = method()
      for d in devs:
        dev_id = getattr(d, "deviceId", None) or getattr(
            d, "getDeviceId", lambda: "Unknown"
        )()
        if dev_id in seen_ids:
          continue
        seen_ids.add(dev_id)
        results.append({
            "name_ip": d.name,
            "device_id": dev_id,
            "protocol": str(d.protocol),
            "state": str(d.state),
            "raw_desc": str(d),
            "discovery_source": method_name,
        })
    except Exception:
      pass

  return results


def print_device_report() -> None:
  print("=" * 60)
  print("DepthAI Subnet Hardware Scanner")
  print("=" * 60)
  devs = scan_depthai_devices()
  print(f"Total OAK-D Devices Found: {len(devs)}\n")
  for i, d in enumerate(devs):
    print(f"[Device #{i+1}]")
    print(f"  IP / Name     : {d['name_ip']}")
    print(f"  Hardware ID   : {d['device_id']}")
    print(f"  Protocol      : {d['protocol']}")
    print(f"  Current State : {d['state']}")
    print(f"  Discovered via: {d['discovery_source']}")
    print("-" * 60)


if __name__ == "__main__":
  print_device_report()
