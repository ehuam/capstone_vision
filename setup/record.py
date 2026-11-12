#!/usr/bin/env python3
"""record.py — dual OAK-D corpus recorder.

Per camera: H.265 RGB (on-device encode), lossless raw uint16 depth (zstd stream),
per-frame CSVs (seq + host-synced + device timestamps), factory calibration JSON.
Per session: manifest.json. Pair RGB<->depth offline by ts_dev.
ts_host is host CLOCK_MONOTONIC; utc ~= ts_host + manifest.mono_to_utc_offset_s.
"""
import argparse, csv, hashlib, json, subprocess, threading, time, datetime as dt
from pathlib import Path

import depthai as dai
import zstandard as zstd

from capstone_tools.config import CAMERAS

RGB_SIZE = (1280, 720)
STEREO_SIZE = (640, 400)
DEPTH_SIZE = (640, 360)          # aligned to CAM_A, half RGB → keypoint (x,y) * 0.5
FPS = 30
QUEUE = 120                      # ~4 s buffer at 30 fps


def build_pipeline(p, a):
  cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
  ctl = cam.initialControl
  ctl.setManualExposure(a.exposure_us, a.iso)
  ctl.setManualFocus(a.focus)
  ctl.setManualWhiteBalance(a.wb)

  rgb = cam.requestOutput(RGB_SIZE, dai.ImgFrame.Type.NV12, fps=FPS)
  enc = p.create(dai.node.VideoEncoder).build(
      rgb, frameRate=FPS, profile=dai.VideoEncoderProperties.Profile.H265_MAIN)
  enc.setBitrateKbps(a.kbps)
  enc.setRateControlMode(dai.VideoEncoderProperties.RateControlMode.VBR)
  enc.setKeyframeFrequency(FPS)  # 1 s GOP
  enc.setNumBFrames(0)           # [3] decode order == capture order

  left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
  right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
  stereo = p.create(dai.node.StereoDepth)
  left.requestOutput(STEREO_SIZE, fps=FPS).link(stereo.left)
  right.requestOutput(STEREO_SIZE, fps=FPS).link(stereo.right)
  stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
  stereo.setOutputSize(*DEPTH_SIZE)

  q_rgb = enc.out.createOutputQueue(maxSize=QUEUE, blocking=False)
  q_dep = stereo.depth.createOutputQueue(maxSize=QUEUE, blocking=False)
  return q_rgb, q_dep


def ts(f):
  return (round(f.getTimestamp().total_seconds(), 6),
          round(f.getTimestampDevice().total_seconds(), 6))


def gaps(seqs):
  return sum(b - a - 1 for a, b in zip(seqs, seqs[1:]) if b - a > 1)


def sha256(path, bufsize=1 << 20):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    while chunk := f.read(bufsize):
      h.update(chunk)
  return h.hexdigest()

def wait_online(ip, timeout_s=30):
  """OAK PoE devices reboot to the bootloader after a session closes (~5-15 s offline)."""
  t0 = time.monotonic()
  while time.monotonic() - t0 < timeout_s:
    if subprocess.run(["ping", "-c", "1", "-W", "1", ip],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
      return True
    time.sleep(0.5)
  return False

def run_camera(key, outdir, a, barrier, stop, summary):
  cam = CAMERAS[key]
  d = outdir / key
  d.mkdir(parents=True)
  s = summary[key] = {"ip": cam.target_ip, "error": None, "rgb_skipped_to_I": 0}
  try:
    with dai.Pipeline(dai.Device(dai.DeviceInfo(cam.target_ip))) as p:
      dev = p.getDefaultDevice()
      dev.readCalibration().eepromToJsonFile(str(d / "calib.json"))
      s["mxid"] = dev.getDeviceId()
      q_rgb, q_dep = build_pipeline(p, a)
      p.start()

      # warm-up: let exposure/stereo settle, then sync start across cameras
      for _ in range(15):
        q_rgb.get(); q_dep.get()
      barrier.wait(timeout=60)
      q_rgb.tryGetAll(); q_dep.tryGetAll()

      rseq, dseq = [], []
      with open(d / "rgb.h265", "wb") as frgb, \
           open(d / "depth.u16.zst", "wb") as raw_dep, \
           open(d / "rgb.csv", "w", newline="") as crgb, \
           open(d / "depth.csv", "w", newline="") as cdep:
        fdep = zstd.ZstdCompressor(level=3, threads=2).stream_writer(raw_dep)
        wr, wd = csv.writer(crgb), csv.writer(cdep)
        wr.writerow(["idx", "seq", "ts_host", "ts_dev", "bytes", "frame_type"])
        wd.writerow(["idx", "seq", "ts_host", "ts_dev"])

        started = False                                   # [1]
        t0 = time.monotonic()                             # [2]
        while (not stop.is_set() and p.isRunning()
               and time.monotonic() - t0 < a.seconds):    # [2]
          got = False
          for f in q_rgb.tryGetAll():
            if not started:                               # [1] first frame must be an I-frame
              if f.getFrameType() != dai.EncodedFrame.FrameType.I:
                s["rgb_skipped_to_I"] += 1
                continue
              started = True
            b = f.getData()
            frgb.write(b)
            wr.writerow([len(rseq), f.getSequenceNum(), *ts(f), len(b), str(f.getFrameType())])
            rseq.append(f.getSequenceNum()); got = True
          for f in q_dep.tryGetAll():
            fr = f.getFrame()
            if not dseq:
              s["depth_shape"], s["depth_dtype"] = list(fr.shape), str(fr.dtype)
            fdep.write(fr.tobytes())
            wd.writerow([len(dseq), f.getSequenceNum(), *ts(f)])
            dseq.append(f.getSequenceNum()); got = True
          if not got:
            time.sleep(0.002)
        fdep.flush(zstd.FLUSH_FRAME)

      s.update(rgb_frames=len(rseq), depth_frames=len(dseq),
               rgb_gaps=gaps(rseq), depth_gaps=gaps(dseq))
  except threading.BrokenBarrierError:
    s["error"] = "aborted: other camera failed during startup"
  except Exception as e:
    s["error"] = str(e)
    barrier.abort()
    stop.set()


def main():
  ap = argparse.ArgumentParser(allow_abbrev=False)
  ap.add_argument("--session", required=True)                 # S001, P000 ...
  ap.add_argument("--kind", choices=["pilot", "calibration", "evaluation"], required=True)
  ap.add_argument("--subject", required=True)                 # code only: P01
  ap.add_argument("--move", required=True)                    # bachata_basic, salsa_on2_basic, suzy_q ...
  ap.add_argument("--lighting", required=True)
  ap.add_argument("--orientation", required=True)
  ap.add_argument("--seconds", type=int, default=60)
  ap.add_argument("--cam", default="side,side2", help="front, side, side2, both, or comma-separated list (e.g. side,side2)")
  ap.add_argument("--take", type=int, default=1)
  ap.add_argument("--bpm", type=int, help="track/metronome tempo, for beat-aligned segmentation")
  ap.add_argument("--lux", type=float, help="Sekonic reading at subject position")
  ap.add_argument("--notes", default="")
  ap.add_argument("--exposure-us", type=int, default=5_000)
  ap.add_argument("--iso", type=int, default=200)
  ap.add_argument("--focus", type=int, default=118)
  ap.add_argument("--wb", type=int, default=5600)
  ap.add_argument("--kbps", type=int, default=20000)
  ap.add_argument("--root", default="/data/corpus")
  a = ap.parse_args()

  if a.cam == "both":
    requested_keys = list(CAMERAS.keys())
  elif "," in a.cam:
    requested_keys = [k.strip() for k in a.cam.split(",")]
  else:
    requested_keys = [a.cam]

  keys = []
  for k in requested_keys:
    if k not in CAMERAS:
      print(f"[!] Warning: Camera key '{k}' not found in config.py. Skipping.")
      continue
    ip = CAMERAS[k].target_ip
    res = subprocess.run(["ping", "-c", "1", "-W", "1", ip], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if wait_online(ip):
      keys.append(k)
    else:
      print(f"[!] Warning: Camera '{k}' ({ip}) still offline after 30 s. Skipping.")

  if not keys:
    raise SystemExit("[ERROR] No requested cameras are online.")

  print(f"[*] Active cameras for capture: {keys}")
  start = dt.datetime.now(dt.timezone.utc)
  outdir = Path(a.root) / a.kind / f"{a.session}_T{a.take:02d}_{a.move}_{start:%Y%m%dT%H%M%SZ}"
  outdir.mkdir(parents=True)

  version = Path(__file__).with_name("VERSION")
  manifest = {
      **vars(a), "cameras": keys, "utc_start": start.isoformat(),
      "mono_to_utc_offset_s": time.time() - time.monotonic(),    # [4]
      "rgb": {"size": RGB_SIZE, "fps": FPS, "codec": "H265_MAIN", "kbps": a.kbps,
              "gop": FPS, "b_frames": 0, "rate_control": "VBR"},
      "depth": {"size": DEPTH_SIZE, "stereo_input": STEREO_SIZE, "align": "CAM_A",
                "format": "uint16 mm, raw concatenated frames, zstd"},
      "depthai": dai.__version__,
      "code_version": version.read_text().strip() if version.exists() else "unknown",
      "chrony": subprocess.run(["chronyc", "-c", "tracking"], capture_output=True, text=True).stdout.strip(),
  }

  barrier, stop, summary = threading.Barrier(len(keys)), threading.Event(), {}
  threads = [threading.Thread(target=run_camera, args=(k, outdir, a, barrier, stop, summary))
             for k in keys]
  for t in threads:
    t.start()
  try:                                                         # [2] wait for cameras, not a timer
    for t in threads:
      t.join()
  except KeyboardInterrupt:
    print("\nStopping early...")
    stop.set()
    for t in threads:
      t.join(timeout=30)

  manifest["utc_end"] = dt.datetime.now(dt.timezone.utc).isoformat()
  manifest["summary"] = summary
  (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
  manifest["files"] = {str(f.relative_to(outdir)): {"bytes": f.stat().st_size, "sha256": sha256(f)}
                       for f in sorted(outdir.rglob("*")) if f.is_file()}


  print(f"\n{outdir}")
  for k, s in summary.items():
    if s.get("error"):
      print(f"  {k:<6} ERROR: {s['error']}")
    else:
      print(f"  {k:<6} rgb {s['rgb_frames']} (gaps {s['rgb_gaps']}, skipped-to-I {s['rgb_skipped_to_I']})  "
            f"depth {s['depth_frames']} (gaps {s['depth_gaps']})")


if __name__ == "__main__":
  main()
