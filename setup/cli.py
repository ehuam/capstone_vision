"""Interactive & Friendly CLI for OAK-D PoE Network & Hardware Management.

Provides colored status badges, formatted tables, auto-detection, and clear
guidance.
"""

import argparse
import sys


class Style:
  RESET = "\033[0m"
  BOLD = "\033[1m"
  DIM = "\033[2m"
  RED = "\033[91m"
  GREEN = "\033[92m"
  YELLOW = "\033[93m"
  BLUE = "\033[94m"
  MAGENTA = "\033[95m"
  CYAN = "\033[96m"


def banner():
  print(f"""{Style.CYAN}{Style.BOLD}
 ╔═══════════════════════════════════════════════════════════════════╗
 ║        OAK-D PoE Vision Rig Manager  |  VLAN 85 Toolkit          ║
 ║        Capstone Vision Infrastructure - Automation Suite          ║
 ╚═══════════════════════════════════════════════════════════════════╝{Style.RESET}""")


def badge(text: str, color: str = Style.GREEN) -> str:
  return f"{color}{Style.BOLD}[ {text} ]{Style.RESET}"


def status_tag(online: bool) -> str:
  return (
      f"{Style.GREEN}{Style.BOLD}ONLINE{Style.RESET}"
      if online
      else f"{Style.RED}{Style.BOLD}OFFLINE{Style.RESET}"
  )


def cmd_probe(args):
  """Run ping reachability and ARP analysis with clean ASCII table output."""
  from capstone_tools.config import CAMERAS, LOCAL_IP, VLAN_INTERFACE
  from capstone_tools.network_probe import get_arp_table, ping

  print(
      f"\n{badge('PROBE', Style.BLUE)} Scanning Layer-2 / Layer-3 Network Path"
      f" on interface {Style.BOLD}'{VLAN_INTERFACE}'{Style.RESET}..."
  )
  print(f"{Style.DIM}Host Interface: {LOCAL_IP} on {VLAN_INTERFACE}{Style.RESET}\n")

  header = (
      f"{'Device Name':<22} | {'Switch Port':<11} | {'Target IP':<15} |"
      f" {'State':<9} | {'Latency':<9} | {'ARP Resolution':<18}"
  )
  print(Style.BOLD + header + Style.RESET)
  print("-" * len(header))

  all_online = True
  for key, cam in CAMERAS.items():
    online, rtt, loss = ping(cam.target_ip, count=2, timeout_sec=1)
    if not online:
      all_online = False
    resolved_mac = get_arp_table(VLAN_INTERFACE).get(cam.target_ip, "unresolved")
    mac_display = (
        resolved_mac
        if resolved_mac != "unresolved"
        else f"{Style.YELLOW}incomplete{Style.RESET}"
    )
    rtt_str = f"{rtt:.1f} ms" if online else "---"

    print(
        f"{cam.name:<22} | {cam.switch_port:<11} | {cam.target_ip:<15} |"
        f" {status_tag(online):<18} | {rtt_str:<9} | {mac_display:<18}"
    )

  print("-" * len(header))
  if all_online:
    print(
        f"\n{badge('SUCCESS', Style.GREEN)} Both cameras are reachable and"
        " responding to ICMP!"
    )
  else:
    print(
        f"\n{badge('WARNING', Style.YELLOW)} One or more cameras did not reply."
        " Check PoE switch port states or run"
        f" {Style.BOLD}'./oak scan'{Style.RESET}."
    )


def cmd_scan(args):
  """Scan DepthAI hardware devices and inspect bootloader / pipeline states."""
  from capstone_tools.device_scanner import scan_depthai_devices

  print(
      f"\n{badge('SCAN', Style.MAGENTA)} Querying DepthAI across VLAN 85 (XLink"
      " protocol)..."
  )
  devs = scan_depthai_devices()

  if not devs:
    print(f"\n{badge('EMPTY', Style.YELLOW)} No DepthAI devices responded.")
    print(
        "Tip: If cameras are newly connected or unbooted, run"
        f" {Style.BOLD}'sudo ./oak bootstrap'{Style.RESET} to assign temporary"
        " DHCP leases."
    )
    return

  print(f"\nDiscovered {Style.BOLD}{len(devs)}{Style.RESET} active OAK device(s):\n")
  for i, d in enumerate(devs):
    state_color = Style.YELLOW if "BOOTLOADER" in d["state"] else Style.GREEN
    print(f"  {Style.CYAN}{Style.BOLD}Device #{i+1}:{Style.RESET} {d['name_ip']}")
    print(f"    ├─ Hardware ID (MxId) : {Style.BOLD}{d['device_id']}{Style.RESET}")
    print(f"    ├─ Runtime State      : {state_color}{d['state']}{Style.RESET}")
    print(f"    ├─ Protocol           : {d['protocol']}")
    print(f"    └─ Discovery Source   : {d['discovery_source']}\n")


def cmd_flash(args):
  """Flash persistent static IPv4 parameters into device EEPROM."""
  from capstone_tools.config import CAMERAS, GATEWAY, NETMASK
  from capstone_tools.device_eeprom import flash_all_configured_devices, flash_static_ip

  target_ip = args.ip
  print(
      f"\n{badge('EEPROM FLASH', Style.YELLOW)} Writing Static Network Config"
      " to Hardware Non-Volatile Storage"
  )
  print(f"{Style.DIM}Target Subnet: {NETMASK} | Gateway: {GATEWAY}{Style.RESET}\n")

  if target_ip:
    print(f"Connecting to device at {Style.BOLD}{target_ip}{Style.RESET}...")
    ok, msg = flash_static_ip(target_ip, NETMASK, GATEWAY)
    if ok:
      print(f"  {badge('SUCCESS', Style.GREEN)} {msg}")
      print(
          f"  Device at {target_ip} will now retain this address across hard"
          " cold reboots."
      )
    else:
      print(f"  {badge('FAILED', Style.RED)} {msg}")
  else:
    print(f"Flashing all {len(CAMERAS)} configured cameras in sequence:")
    flash_all_configured_devices()
    print(
        f"\n{badge('DONE', Style.GREEN)} Completed EEPROM write cycle. Run"
        f" {Style.BOLD}'./oak probe'{Style.RESET} to verify."
    )


def cmd_bootstrap(args):
  """Run the 4-way RFC-compliant DHCP responder."""
  from capstone_tools.config import VLAN_INTERFACE
  from capstone_tools.dhcp_bootstrap import DhcpBootstrapper

  timeout = args.timeout
  count = args.count

  print(
      f"\n{badge('BOOTSTRAP', Style.CYAN)} Launching Temporary DHCP Bootstrap"
      " Server"
  )
  print(f"Bound to Interface: {Style.BOLD}{VLAN_INTERFACE}{Style.RESET} (Port 67 UDP)")
  print(f"Targeting: {count} unconfigured device(s) within {timeout}s window\n")

  try:
    srv = DhcpBootstrapper(interface=VLAN_INTERFACE)
    bound = srv.run_until_bound(expected_count=count, timeout_sec=timeout)
    if len(bound) >= count:
      print(
          f"\n{badge('SUCCESS', Style.GREEN)} All {len(bound)} device(s)"
          f" completed handshake: {bound}"
      )
      print(
          "Next Step: Flash their static IPs permanently so you won't need DHCP"
          " again:"
      )
      print(f"  {Style.BOLD}./oak flash{Style.RESET}\n")
    else:
      print(
          f"\n{badge('PARTIAL', Style.YELLOW)} Handshake finished with"
          f" {len(bound)}/{count} device(s) bound: {bound}"
      )
  except PermissionError:
    print(
        f"\n{badge('ERROR', Style.RED)} Permission Denied! Binding to UDP port"
        " 67 requires root privileges."
    )
    print(
        "Please re-run with sudo:"
        f" {Style.BOLD}sudo ./oak bootstrap{Style.RESET}\n"
    )


def cmd_set_arp(args):
  """Manually insert static ARP mapping."""
  from capstone_tools.config import VLAN_INTERFACE
  from capstone_tools.network_probe import ping, set_static_arp

  ip = args.ip
  mac = args.mac
  print(
      f"\n{badge('ARP INJECT', Style.BLUE)} Binding {ip} -> {mac} on"
      f" {VLAN_INTERFACE}..."
  )

  ok = set_static_arp(ip, mac, VLAN_INTERFACE)
  if ok:
    print(f"  {badge('SUCCESS', Style.GREEN)} Static ARP entry committed.")
    alive, rtt, _ = ping(ip, count=2)
    if alive:
      print(
          f"  {badge('VERIFIED', Style.GREEN)} Host is actively responding"
          f" ({rtt:.2f} ms)."
      )
    else:
      print(
          f"  {badge('PENDING', Style.YELLOW)} Host entry mapped, but host has"
          " not answered ICMP ping yet."
      )
  else:
    print(
        f"  {badge('ERROR', Style.RED)} Failed to set ARP entry. Ensure command"
        " is executed with sudo."
    )

def cmd_stream(args):
  """Concurrent live-pipeline test: fps, dropped frames, link bandwidth."""
  from capstone_tools.config import CAMERAS
  from capstone_tools.stream_test import run_concurrent

  keys = (list(CAMERAS) if args.cam == "both"
          else [k.strip() for k in args.cam.split(",")])
  missing = [k for k in keys if k not in CAMERAS]
  if missing:
    raise SystemExit(f"Unknown camera key(s): {missing}")
  w, h = (int(x) for x in args.rgb.lower().split("x"))
  depth = not args.no_depth

  print(
      f"\n{badge('STREAM', Style.CYAN)} Live pipeline test on"
      f" {Style.BOLD}{', '.join(keys)}{Style.RESET}"
  )
  print(
      f"{Style.DIM}RGB {w}x{h} @ {args.fps} fps | Depth:"
      f" {'aligned, ' + str(w // 2) + 'x' + str(h // 2) if depth else 'off'}"
      f" | Window: {args.seconds}s"
      f" ({'H.265 @ ' + str(args.kbps) + ' kbps, depth raw' if args.encoded else 'raw frames, uncompressed'})"
      f"{Style.RESET}\n"
  )

  results = run_concurrent(keys, args.seconds, (w, h), args.fps, depth,
                           encoded=args.encoded, kbps=args.kbps)

  header = (
      f"{'Device Name':<22} | {'Target IP':<15} | {'FPS':<6} | {'Dropped':<7} |"
      f" {'Mbps':<7} | {'RGB':<10} | {'Depth':<10}"
  )
  print(Style.BOLD + header + Style.RESET)
  print("-" * len(header))

  all_ok = True
  total_mbps = 0.0
  for r in results:
    if r.error:
      all_ok = False
      print(f"{r.name:<22} | {r.ip:<15} | {Style.RED}ERROR: {r.error}{Style.RESET}")
      continue
    ok = r.fps >= 0.95 * args.fps and r.dropped == 0
    all_ok &= ok
    total_mbps += r.mbps
    fps_col = Style.GREEN if ok else Style.YELLOW
    rgb = f"{r.rgb_shape[0]}x{r.rgb_shape[1]}" if r.rgb_shape else "---"
    dep = f"{r.depth_shape[0]}x{r.depth_shape[1]}" if r.depth_shape else "---"
    print(
        f"{r.name:<22} | {r.ip:<15} | {fps_col}{r.fps:<6.1f}{Style.RESET} |"
        f" {r.dropped:<7} | {r.mbps:<7.0f} | {rgb:<10} | {dep:<10}"
    )

  print("-" * len(header))
  print(f"Aggregate link load: {Style.BOLD}{total_mbps:.0f} Mbps{Style.RESET}")
  if all_ok:
    print(f"\n{badge('PASS', Style.GREEN)} All cameras held target fps with zero drops.")
  else:
    print(
        f"\n{badge('DEGRADED', Style.YELLOW)} Below 95% target fps, dropped"
        " frames, or errors. Try lower --rgb, --no-depth, or a single --cam."
    )
    
def main():
  banner()
  parser = argparse.ArgumentParser(
      description=(
          "Friendly Management CLI for OAK-D PoE Network & Vision Rig (VLAN 85)"
      ),
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  subparsers = parser.add_subparsers(
      dest="subcommand", help="Available subcommands"
  )

  subparsers.add_parser(
      "probe", help="Perform L2/L3 reachability, latency check, and ARP audit."
  )
  subparsers.add_parser(
      "scan",
      help=(
          "Scan DepthAI devices, bootloader states, and hardware identity"
          " (MxId)."
      ),
  )

  p_flash = subparsers.add_parser(
      "flash", help="Flash static IP configuration permanently into EEPROM."
  )
  p_flash.add_argument(
      "--ip",
      type=str,
      default=None,
      help="Target specific IP (e.g. 192.168.85.102). Omit to flash all.",
  )

  p_boot = subparsers.add_parser(
      "bootstrap",
      help="Run temporary 4-way DHCP server for unconfigured cameras.",
  )
  p_boot.add_argument(
      "--timeout",
      type=int,
      default=60,
      help="Server timeout in seconds (default: 60).",
  )
  p_boot.add_argument(
      "--count",
      type=int,
      default=2,
      help="Number of devices expected to bind (default: 2).",
  )

  p_arp = subparsers.add_parser(
      "set-arp", help="Inject static ARP mapping into Darwin kernel cache."
  )
  p_arp.add_argument(
      "--ip", type=str, required=True, help="Target IPv4 address."
  )
  p_arp.add_argument(
      "--mac",
      type=str,
      required=True,
      help="Target MAC address (e.g. 44:a9:2c:3f:30:8f).",
  )

  p_stream = subparsers.add_parser(
      "stream", help="Concurrent live-pipeline test: fps, drops, bandwidth."
  )
  p_stream.add_argument("--cam", default="front, side",
                        help="both (all configured), or comma list, e.g. front,side")
  p_stream.add_argument("--seconds", type=int, default=10)
  p_stream.add_argument("--rgb", type=str, default="1280x720",
                        help="RGB resolution WxH (default: 1280x720).")
  p_stream.add_argument("--fps", type=int, default=30)
  p_stream.add_argument("--no-depth", action="store_true",
                        help="RGB only; skip stereo depth.")
  p_stream.add_argument("--encoded", action="store_true",
                        help="H.265 RGB like record.py (real capture load).")
  p_stream.add_argument("--kbps", type=int, default=20000,
                        help="H.265 bitrate with --encoded (default: 20000).")

  if len(sys.argv) == 1:
    parser.print_help(sys.stderr)
    sys.exit(1)

  args = parser.parse_args()
  dispatch = {
      "probe": cmd_probe,
      "scan": cmd_scan,
      "flash": cmd_flash,
      "bootstrap": cmd_bootstrap,
      "set-arp": cmd_set_arp,
      "stream": cmd_stream,
  }

  if args.subcommand in dispatch:
    dispatch[args.subcommand](args)
  else:
    parser.print_help()


if __name__ == "__main__":
  main()
