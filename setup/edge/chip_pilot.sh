#!/usr/bin/env bash
# chip_pilot.sh: chip-mode protocol (D9) by hand, for the VM 103 pilot (route B of
# vm103_chip_sweep_test_plan_2026-12-06.org). Superseded by pipekit's bench chip mode (route A).
#
#   bash chip_pilot.sh LIST OUTDIR
#
# LIST: one HEF per line, whitespace separated:  <label> <hef path> <input .bin>   (# starts a comment)
#       the .bin is raw uint8 frames N x H x W x 3 (hef_index --export-probe)
# OUTDIR/<UTC>_<label>/ per HEF:
#   inputs.sha256      sha256 of the HEF and the input file
#   parse_hef.txt      contexts, streams, formats (check against compile.json)
#   cooldown.txt       COOL s of nothing, so heat from the previous HEF does not carry over
#   idle_power.txt     measure-power, IDLE s, before the HEF is loaded
#   warmup.csv         run, WARM s, discarded as a measurement; its temperature = the HEF's starting temperature
#   benchmark_<r>.csv  benchmark: hw_only, streaming, latency modes, T s each; FPS, chip latency, power
#   run_<r>.csv        run: chip and overall latency, power, temperature, T s
#   *.txt              each tool's console output (errors land here)
#   steps.tsv          step, UTC start, UTC end, exit code  (the windows, for joining host or PoE logs)
#   counters_{start,end}.txt  /proc/stat cpu line and the hailo interrupt line, read between windows only
# OUTDIR/env.txt: HailoRT version, module identity, PCIe link, CPU, kernel, settings.
#
# Settings (environment variables): T=15 REPS=3 COOL=120 IDLE=20 WARM=5 SP=1100 AF=256 PM=performance
# Power rises with chip temperature (pilot 2026-12-06: +0.2 W over about 20 C at the same FPS), so every HEF
# starts after the same cool-down, and the list order should be randomized (hef_index --run-list).
# Nothing samples during a timed window; the tools' own power and temperature sampling is part of the
# measurement. Each hailortcli call ends its own power measurement; Ctrl-C stops the current call and the
# script, and the next call starts clean.
set -uo pipefail

LIST=${1:?usage: chip_pilot.sh LIST OUTDIR}
OUT=${2:?usage: chip_pilot.sh LIST OUTDIR}
T=${T:-15}; REPS=${REPS:-3}; COOL=${COOL:-120}; IDLE=${IDLE:-20}; WARM=${WARM:-5}
SP=${SP:-1100}; AF=${AF:-256}; PM=${PM:-performance}
mkdir -p "$OUT"
trap 'echo "[chip_pilot] interrupted"; exit 130' INT TERM

utc() { date -u +%Y-%m-%dT%H:%M:%S.%3NZ; }

counters() {          # $1 file: cpu totals and hailo interrupts, read between windows only
  { echo "utc $(utc)"; head -1 /proc/stat; grep -i hailo /proc/interrupts || echo "hailo: no line"; } > "$1"
}

step() {              # step DIR NAME CMD...: console to DIR/NAME.txt, window and exit code to DIR/steps.tsv
  local dir=$1 name=$2; shift 2
  local s e rc
  s=$(utc); "$@" > "$dir/$name.txt" 2>&1; rc=$?; e=$(utc)
  printf '%s\t%s\t%s\t%s\n' "$name" "$s" "$e" "$rc" >> "$dir/steps.tsv"
  [ "$rc" -eq 0 ] || echo "[chip_pilot]   $name exit $rc (see $dir/$name.txt)"
  return 0
}

{
  echo "utc_start $(utc)"; echo "host $(hostname)"; uname -r
  echo "settings T=$T REPS=$REPS COOL=$COOL IDLE=$IDLE WARM=$WARM SP=$SP AF=$AF PM=$PM"
  hailortcli --version
  hailortcli fw-control identify
  for d in /sys/bus/pci/devices/*; do
    if [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1e60" ]; then
      echo "pcie $(basename "$d") $(cat "$d/current_link_speed") x$(cat "$d/current_link_width")"
    fi
  done
  grep -m1 "model name" /proc/cpuinfo; nproc
  echo "avx_flags $(grep -m1 -o -w 'avx[0-9a-z_]*' /proc/cpuinfo | sort -u | tr '\n' ' ')"
} > "$OUT/env.txt" 2>&1

n=0; done_n=0
while read -r label hef bin _rest; do
  [ -z "${label:-}" ] && continue
  case "$label" in \#*) continue ;; esac
  n=$((n + 1))
  if [ ! -f "$hef" ] || [ ! -f "$bin" ]; then
    echo "[chip_pilot] $label: missing $( [ -f "$hef" ] || echo "$hef " )$( [ -f "$bin" ] || echo "$bin")"; continue
  fi
  d="$OUT/$(date -u +%Y%m%dT%H%M%SZ)_$label"
  mkdir -p "$d"
  printf 'step\tutc_start\tutc_end\trc\n' > "$d/steps.tsv"
  echo "[chip_pilot] $(utc) $n $label"
  sha256sum "$hef" "$bin" > "$d/inputs.sha256"
  counters "$d/counters_start.txt"
  step "$d" parse_hef  hailortcli parse-hef "$hef"
  step "$d" cooldown   sleep "$COOL"
  step "$d" idle_power hailortcli measure-power --duration "$IDLE" --sampling-period "$SP" --averaging-factor "$AF"
  step "$d" warmup     hailortcli run "$hef" -t "$WARM" --input-files "$bin" --power-mode "$PM" \
       --measure-temp --dont-show-progress --csv "$d/warmup.csv"
  for r in $(seq 1 "$REPS"); do
    step "$d" "benchmark_$r" hailortcli benchmark "$hef" -t "$T" --input-files "$bin" --power-mode "$PM" \
         --sampling-period "$SP" --averaging-factor "$AF" --csv "$d/benchmark_$r.csv"
    step "$d" "run_$r" hailortcli run "$hef" -t "$T" --input-files "$bin" --power-mode "$PM" \
         --measure-latency --measure-overall-latency --measure-power --measure-temp \
         --sampling-period "$SP" --averaging-factor "$AF" --dont-show-progress --csv "$d/run_$r.csv"
  done
  counters "$d/counters_end.txt"
  done_n=$((done_n + 1))
done < "$LIST"
echo "utc_end $(utc)" >> "$OUT/env.txt"
echo "[chip_pilot] done: $done_n of $n HEF(s) measured -> $OUT"
