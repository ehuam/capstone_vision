"""Module: dhcp_bootstrap.py

Separation of Concerns: RFC 2131-compliant bootstrap responder. Used ONLY when
cameras boot unconfigured in factory DHCP mode. Correctly assigns offered IP
into yiaddr (bytes 16..20) and binds to Darwin IP_BOUND_IF.
"""

import sys
import socket
import struct
import time
from typing import Set
from capstone_tools.config import (
    BROADCAST_IP,
    GATEWAY,
    LOCAL_IP,
    MAC_TO_IP,
    NETMASK,
    SUBNET_BROADCAST,
    VLAN_INTERFACE,
)


class DhcpBootstrapper:
  def __init__(
      self, interface: str = VLAN_INTERFACE, local_ip: str = LOCAL_IP
  ):
    if not local_ip:
      raise SystemExit(
          f"[!] No VLAN 85 IP known for this host — set OAK_LOCAL_IP or add it to config._HOSTS."
      )
    self.interface = interface
    self.local_ip = local_ip
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    # Force every packet (incl. 255.255.255.255 broadcasts) out the VLAN 85 interface.
    # Fail hard if binding fails: an unbound socket follows the default route
    # (VLAN 86 on the VMs, VLAN 20 on the Mac) and answers DHCP on the wrong segment.
    try:
      if sys.platform.startswith("linux"):
        self.sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_BINDTODEVICE,
            self.interface.encode() + b"\0",
        )
      else:  # macOS / Darwin: IP_BOUND_IF = 25
        if_idx = socket.if_nametoindex(self.interface)
        self.sock.setsockopt(socket.IPPROTO_IP, 25, struct.pack("I", if_idx))
    except Exception as e:
      self.sock.close()
      raise SystemExit(f"[!] Refusing to run: could not bind to {self.interface}: {e}")

    self.sock.bind(("0.0.0.0", 67))

  def _build_packet(
      self, msg_type: int, xid: bytes, mac: bytes, client_ip: str
  ) -> bytearray:
    pkt = bytearray(240)
    pkt[0] = 2  # BOOTREPLY
    pkt[1] = 1  # Ethernet
    pkt[2] = 6  # 6-byte MAC
    pkt[4:8] = xid
    # Crucial RFC 2131 fix: yiaddr is 16:20 (NOT ciaddr at 12:16)
    pkt[16:20] = socket.inet_aton(client_ip)
    pkt[20:24] = socket.inet_aton(self.local_ip)
    pkt[28:34] = mac
    pkt[236:240] = b"\x63\x82\x53\x63"  # Magic Cookie

    options = (
        b"\x35\x01"
        + bytes([msg_type])
        + b"\x01\x04"
        + socket.inet_aton(NETMASK)
        + b"\x03\x04"
        + socket.inet_aton(GATEWAY)
        + b"\x36\x04"
        + socket.inet_aton(self.local_ip)
        + b"\x33\x04\x00\x00\x07\x08"  # 1800s lease
        + b"\xff"
    )
    pkt.extend(options)
    return pkt

  def run_until_bound(
      self, expected_count: int = 2, timeout_sec: int = 60
  ) -> Set[str]:
    """Runs the handshake loop until all target cameras have completed REQUEST -> ACK."""
    print(
        f"[*] DHCP Bootstrapper listening on '{self.interface}' (waiting for"
        f" {expected_count} devices)..."
    )
    bound_ips = set()
    self.sock.settimeout(2.0)
    start_time = time.time()

    while len(bound_ips) < expected_count and (
        time.time() - start_time
    ) < timeout_sec:
      try:
        data, addr = self.sock.recvfrom(1024)
      except socket.timeout:
        continue

      if len(data) < 240:
        continue

      mac = bytes(data[28:34])
      xid = data[4:8]

      if mac not in MAC_TO_IP:
        continue

      assigned_ip = MAC_TO_IP[mac]
      mac_str = ":".join(f"{b:02x}" for b in mac)

      # Parse Option 53
      msg_type = None
      if len(data) > 240 and data[236:240] == b"\x63\x82\x53\x63":
        idx = 240
        while idx < len(data):
          opt = data[idx]
          if opt == 0xFF:
            break
          if opt == 0x00:
            idx += 1
            continue
          length = data[idx + 1]
          if opt == 53 and length >= 1:
            msg_type = data[idx + 2]
            break
          idx += 2 + length

      if msg_type == 1:  # DISCOVER -> OFFER
        offer = self._build_packet(2, xid, mac, assigned_ip)
        self.sock.sendto(offer, (BROADCAST_IP, 68))
        self.sock.sendto(offer, (SUBNET_BROADCAST, 68))
        print(f"[1/4] DISCOVER from {mac_str} -> Sent OFFER for {assigned_ip}")

      elif msg_type == 3:  # REQUEST -> ACK
        ack = self._build_packet(5, xid, mac, assigned_ip)
        self.sock.sendto(ack, (BROADCAST_IP, 68))
        self.sock.sendto(ack, (SUBNET_BROADCAST, 68))
        bound_ips.add(assigned_ip)
        print(
            f"[3/4] REQUEST from {mac_str} -> Sent ACK for {assigned_ip}"
            f" ({len(bound_ips)}/{expected_count} bound)"
        )

    return bound_ips


if __name__ == "__main__":
  srv = DhcpBootstrapper()
  res = srv.run_until_bound(expected_count=2, timeout_sec=45)
  print(f"Bootstrap complete. Bound devices: {res}")
