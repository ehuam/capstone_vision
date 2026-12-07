#!/usr/bin/env bash
# host_observer.sh: read-only observer of VM 103 from the Proxmox host (observer C, edge plan 3.9).
# Runs from a tmux pane on the Mac; the script travels on stdin and nothing is written on the host:
#
#   ssh pve 'VMID=103 BDF=0000:01:00.0 INTERVAL=1 bash -s' < setup/pve/host_observer.sh > obs_$(date -u +%Y%m%dT%H%M%SZ).csv
#
# One CSV row per INTERVAL s to stdout; Ctrl-C (or the VM stopping) ends it. Lines starting with # are metadata.
# Reads /proc and /sys only; uses bash builtins, awk, date and sleep (no packages on the production host).
#
# Columns (all cumulative counters; the analysis takes differences per bench window, joined by UTC):
#   utc, epoch_ns          sample time (host clock, chrony-synced)
#   vcpu_run_ns            sum over the VM's vCPU threads ("CPU n/KVM") of time on a host CPU   (schedstat 1)
#   vcpu_wait_ns           ... of time runnable but waiting for a host CPU (steal, seen from outside) (schedstat 2)
#   vcpu_slices            ... of timeslices run                                                 (schedstat 3)
#   qemu_utime, qemu_stime the whole QEMU process, clock ticks (/proc/<pid>/stat 14, 15)
#   vfio_irq               interrupts of the passed-through Hailo-8 (vfio lines naming BDF), all CPUs; the lines
#                          exist only while the device is open and restart with each opening: a drop is a restart
#   rapl_uj                host package energy (intel-rapl:0), microjoules, wraps; empty if not readable
#   load1                  host 1-minute load average
set -u
VMID=${VMID:-103}
BDF=${BDF:-0000:01:00.0}
INTERVAL=${INTERVAL:-1}
PIDF=/var/run/qemu-server/$VMID.pid
RAPL=/sys/class/powercap/intel-rapl:0/energy_uj

read -r pid < "$PIDF" || { echo "# no pid file $PIDF (VM $VMID not running?)" >&2; exit 1; }
[ -r "$RAPL" ] || RAPL=""
utc() { date -u +%Y-%m-%dT%H:%M:%S.%3NZ; }

echo "# host_observer vmid=$VMID pid=$pid bdf=$BDF interval=$INTERVAL host=$(hostname) kernel=$(uname -r) start=$(utc) rapl=${RAPL:-none}"
echo "utc,epoch_ns,vcpu_run_ns,vcpu_wait_ns,vcpu_slices,qemu_utime,qemu_stime,vfio_irq,rapl_uj,load1"
trap 'echo "# end $(utc)"; exit 0' INT TERM

while [ -d "/proc/$pid" ]; do
  ts=$(utc); ns=$(date +%s%N)
  run=0; wait=0; slices=0
  for t in /proc/$pid/task/*; do
    read -r comm < "$t/comm" 2>/dev/null || continue
    case $comm in
      CPU*/KVM)
        read -r a b c < "$t/schedstat" 2>/dev/null || continue
        run=$((run + a)); wait=$((wait + b)); slices=$((slices + c)) ;;
    esac
  done
  read -r line < "/proc/$pid/stat" 2>/dev/null || break
  rest=${line##*) }
  set -- $rest                                        # $1 = field 3 (state); utime = field 14, stime = field 15
  ut=${12}; st=${13}
  irq=$(awk -v b="$BDF" 'index($0, b) && /vfio/ { for (i = 2; i <= NF; i++) { if ($i ~ /^[0-9]+$/) s += $i; else break } } END { print s + 0 }' /proc/interrupts)
  e=""; [ -n "$RAPL" ] && read -r e < "$RAPL"
  read -r l1 _ < /proc/loadavg
  echo "$ts,$ns,$run,$wait,$slices,$ut,$st,$irq,$e,$l1"
  sleep "$INTERVAL"
done
echo "# VM $VMID (pid $pid) gone $(utc)"
