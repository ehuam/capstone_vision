#!/usr/bin/env bash
# Read-only facts for the bench cpu design. 
# Usage: bash bench/edge_facts.sh > bench/edge_facts_$(date -u +%Y%m%dT%H%M%SZ).txt 2>&1
set -u
V=${1:-$HOME/envs/edge-94f7f312f9c9}
sec() { printf '\n## %s\n' "$1"; }

sec "host";      hostname; uname -r; grep PRETTY_NAME /etc/os-release
sec "cpu";       grep -m1 'model name' /proc/cpuinfo; nproc
                 for f in sse4_2 ssse3 avx avx2 avx512f fma; do
                   printf '%-8s %s\n' "$f" "$(grep -m1 -ow "$f" /proc/cpuinfo || echo absent)"; done
sec "cpufreq";   ls /sys/devices/system/cpu/cpu0/cpufreq 2>&1 | head -3
sec "cgroup";    cat /proc/self/cgroup; cat /sys/fs/cgroup/cpu.max 2>&1; cat /sys/fs/cgroup/memory.max 2>&1
sec "memory";    free -m
sec "proc/stat"; head -1 /proc/stat          # expect 10 fields after 'cpu' (8th = steal)
sec "VmHWM";     grep -E 'VmHWM|VmRSS' /proc/self/status
sec "disks";     df -h "$HOME" /tmp; findmnt -T "$HOME" -o TARGET,SOURCE,FSTYPE; findmnt -T /tmp -o TARGET,SOURCE,FSTYPE
sec "tools";     for t in python3 sha256sum rsync setsid nohup; do printf '%-10s %s\n' "$t" "$(command -v $t || echo MISSING)"; done
                 python3 --version
sec "venv";      ls -d "$V" && cat "$V/pyvenv.cfg"
sec "dist-info"; ls -d "$V"/lib/python3*/site-packages/*.dist-info | xargs -n1 basename | sort
sec "cv2";       ls -d "$V"/lib/python3*/site-packages/cv2 2>&1
sec "bench dirs"; ls -la "$HOME/bench" "$HOME/bundles" 2>&1
sec "sweep";     ls -d "$HOME"/bench/sweep/out_* 2>&1; for d in "$HOME"/bench/sweep/out_*; do
                   echo "$d: $(ls -d "$d"/*/ 2>/dev/null | wc -l) HEF dirs"; tail -n 2 "$d"/*/steps.tsv 2>/dev/null | tail -n 3; done
