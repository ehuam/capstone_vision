#!/usr/bin/env python3
"""record.py — dual OAK-D corpus recorder.

Per camera: H.265 RGB (on-device encode), lossless raw uint16 depth (zstd stream),
per-frame CSVs (seq + host-synced + device timestamps), factory calibration JSON,
device telemetry (~1 Hz).
Per take: manifest.json (written last), session.yaml copy.
Pair RGB <-> depth offline by ts_dev.
ts_host is host CLOCK_MONOTONIC; utc ~= ts_host + manifest.mono_to_utc_offset_s.

python record.py --write-template sessions/calib_01.yaml
python record.py --config sessions/calib_01.yaml --take 1 [--seconds 30 ...]
"""
import argparse, csv, hashlib, json, os, sys, platform, shutil, socket, subprocess, threading, time, datetime as dt
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import depthai as dai
import zstandard as zstd

from capstone_tools import session as sess
from capstone_tools.config import CAMERAS
from capstone_tools.models.session import KINDS, SessionConfig
from capstone_tools.preflight import check_network
from capstone_tools.take_status import CRITERIA, take_status
from pipekit.models.stage import Telemetry

RGB_SIZE = (1280, 720)
STEREO_SIZE = (640, 400)
DEPTH_SIZE = (640, 360)  # aligned to CAM_A, half RGB → keypoint (x,y) * 0.5
FPS = 30
QUEUE = 120  # ~4 s buffer at 30 fps
LINK_CHECK_S = 3.0
MIN_FPS = 0.95 * FPS
TELEMETRY_S = 1.0
TELEMETRY_FIELDS = ("temp_avc_c", "css_cpu_pct", "mss_cpu_pct", "ddr_used_mb")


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
    enc.setNumBFrames(0)  # [3] decode order == capture order
    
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


def link_check(q_rgb, q_dep, seconds):
    """
    fps and gaps over 'seconds' on the live pipeline (catches a 100 Mbit/s link.)
    """
    rs, ds, first, last = [], [], None, None
    t0 = time.monotonic()
    
    while time.monotonic() - t0 < seconds:
        got = False
        for f in q_rgb.tryGetAll():
            t = f.getTimestampDevice().total_seconds()
            first = t if first is None else first
            last = t
            rs.append(f.getSequenceNum());
            got = True
        for f in q_dep.tryGetAll():
            ds.append(f.getSequenceNum());
            got = True
        if not got:
            time.sleep(0.002)
    span = (last - first) if first is not None and last is not None else 0.0
    fps = (len(rs) - 1) / span if span > 0 else 0.0
    return {
        "seconds": seconds,
        "fps": round(fps, 2),
        "rgb_frames": len(rs),
        "depth_frames": len(ds),
        "rgb_gaps": gaps(rs),
        "depth_gaps": gaps(ds),
        "passed": fps >= MIN_FPS and gaps(rs) == 0 and gaps(ds) == 0
    }

def device_facts(dev):
    out = dict()
    for name, fn in (("device_name", getattr(dev, "getDeviceName", None)),
                     ("bootloader", getattr(dev, "getBootloaderVersion", None))):
        try:
            v = fn() if fn else None
            out[name] = str(v) if v is not None else None
        except Exception:
            out[name] = None
    return out
    

def sample_telemetry(dev):
    """
    One row of device health;
    a value this DepthAI version cannot report is left blank.
    """
    probes = (
        lambda: dev.getChipTemperature().average,
        lambda: dev.getLeonCssCpuUsage().average * 100,
        lambda: dev.getLeonMssCpuUsage().average * 100,
        lambda: dev.getDdrMemoryUsage().used / 2 ** 20)
    row = []
    for fn in probes:
        try:
            row.append(round(float(fn()), 2))
        except Exception:
            row.append("")
    return row


def git_info(repo):
    def run(*cmd):
        r = subprocess.run(
            ["git", "-C", str(repo), *cmd],
            capture_output=True,
            text=True
        )
        return r.stdout.strip() if r.returncode == 0 else None
    
    commit = run("rev-parse", "HEAD")
    return {
        "commit": commit,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run(
            "status", "--porcelain", "--untracked-files=no"
        )) if commit else None
    }


def run_camera(key, outdir, a, barrier, stop, summary):
    cam = CAMERAS[key]
    d = outdir / key
    d.mkdir(parents=True)
    s = summary[key] = {
        "ip": cam.target_ip,
        "error": None,
        "rgb_skipped_to_I": 0,
        "requested_s": a.seconds,
        "stop_reason": None    
    }
    try:
        with dai.Pipeline(dai.Device(dai.DeviceInfo(cam.target_ip))) as p:
            dev = p.getDefaultDevice()
            dev.readCalibration().eepromToJsonFile(str(d / "calib.json"))
            s["mxid"] = dev.getDeviceId()
            s.update(device_facts(dev))
            q_rgb, q_dep = build_pipeline(p, a)
            p.start()
            
            # warm-up: let exposure/stereo settle, then sync start across cameras
            for _ in range(15):
                q_rgb.get();
                q_dep.get()
            s["link_check"] = link_check(q_rgb, q_dep, LINK_CHECK_S)
            if not s["link_check"]["passed"]:
                raise RuntimeError(f"link check failed (slow link?) : {s['link_check']}")
            barrier.wait(timeout=60)
            q_rgb.tryGetAll();
            q_dep.tryGetAll()
            
            rseq, dseq = [], []
            rfirst = rlast = dfirst = dlast = rhost0 = None             # timestamps of written frames
            with open(d / "rgb.h265", "wb") as frgb, \
                    open(d / "depth.u16.zst", "wb") as raw_dep, \
                    open(d / "rgb.csv", "w", newline="") as crgb, \
                    open(d / "depth.csv", "w", newline="") as cdep, \
                    open(d / "telemetry.csv", "w", newline="") as ctel:
                fdep = zstd.ZstdCompressor(level=3, threads=2).stream_writer(raw_dep)
                wr, wd, wt = csv.writer(crgb), csv.writer(cdep), csv.writer(ctel)
                wr.writerow(["idx", "seq", "ts_host", "ts_dev", "bytes", "frame_type"])
                wd.writerow(["idx", "seq", "ts_host", "ts_dev"])
                wt.writerow(["ts_host", "rgb_frames", "depth_frames", *TELEMETRY_FIELDS])
                
                started = False  # wait for first I-frame to start writing, so we can decode from the start
                t0 = time.monotonic()
                next_tel = t0
                while (not stop.is_set() and p.isRunning()
                       and time.monotonic() - t0 < a.seconds):
                    if time.monotonic() >= next_tel:                # ~1 Hz device health
                        wt.writerow([
                            round(time.monotonic(), 3),
                            len(rseq),
                            len(dseq),
                            *sample_telemetry(dev)
                        ])
                        next_tel += TELEMETRY_S
                    got = False
                    for f in q_rgb.tryGetAll():
                        if not started:
                            if f.getFrameType() != dai.EncodedFrame.FrameType.I:
                                s["rgb_skipped_to_I"] += 1
                                continue
                            started = True
                        b = f.getData()
                        frgb.write(b)
                        t_host, t_dev = ts(f)
                        wr.writerow([
                            len(rseq), 
                            f.getSequenceNum(),
                            t_host,
                            t_dev, 
                            len(b),
                            str(f.getFrameType())
                        ])
                        rfirst = t_dev if rfirst is None else rfirst
                        rhost0 = t_host if rhost0 is None else rhost0
                        rlast = t_dev
                        rseq.append(f.getSequenceNum())
                        got = True
                    for f in q_dep.tryGetAll():
                        fr = f.getFrame()
                        if not dseq:
                            s["depth_shape"], s["depth_dtype"] = list(fr.shape), str(fr.dtype)
                        fdep.write(fr.tobytes())
                        t_host_, t_dev = ts(f)
                        wd.writerow([len(dseq), f.getSequenceNum(), t_host_, t_dev])
                        dfirst = t_dev if dfirst is None else dfirst
                        dlast = t_dev
                        dseq.append(f.getSequenceNum())
                        got = True
                    if not got:
                        time.sleep(0.002)
                # why the loop ended; only 'duration' is a normal end
                s["stop_reason"] = ("stopped" if stop.is_set() 
                                    else "pipeline_stopped" if not p.isRunning() else "duration")
                fdep.flush(zstd.FLUSH_FRAME)
        
        rspan = (rlast - rfirst) if rfirst is not None else 0.0
        dspan = (dlast - dfirst) if dfirst is not None else 0.0
        s.update(rgb_frames=len(rseq), depth_frames=len(dseq),
                 rgb_gaps=gaps(rseq), depth_gaps=gaps(dseq),
                 rgb_span_s=round(rspan, 3), depth_span_s=round(dspan, 3),
                 rgb_fps=round((len(rseq) - 1) / rspan, 2) if rspan > 0 else 0.0,
                 depth_fps=round((len(dseq) - 1) / dspan, 2) if dspan > 0 else 0.0,
                 rgb_first_ts_host=rhost0)


    except threading.BrokenBarrierError:
        s["error"] = "aborted: other camera failed during startup"
    except Exception as e:
        s["error"] = str(e)
        barrier.abort()
        stop.set()


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--config", help="session YAML (see --write-template)")
    ap.add_argument("--write-template", metavar="PATH", help="write an example session YAML and exit")
    ap.add_argument("--take", type=int, default=1)
    
    # everything below can come from --config; a flag given here overrides it.
    ap.add_argument("--session")                            # calib_01, eval01..
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--subject")
    ap.add_argument("--move")
    ap.add_argument("--lighting")
    ap.add_argument("--orientation")
    ap.add_argument("--seconds", type=int)
    ap.add_argument("--cam", default=None, help="comma list of camera keys; default; the session's file's cameras, else front,side")
    ap.add_argument("--bpm", type=int, help="track/metronome tempo, for beat-aligned segmentation")
    ap.add_argument("--lux", type=float, help="Sekonic reading at subject position")
    ap.add_argument("--notes")
    ap.add_argument("--exposure-us", type=int)
    ap.add_argument("--iso", type=int)
    ap.add_argument("--focus", type=int)
    ap.add_argument("--wb", type=int)
    ap.add_argument("--kbps", type=int)
    ap.add_argument("--root")
    a = ap.parse_args()


    if a.write_template:
        sess.write_template(Path(a.write_template))
        print(f"[*] wrote {a.write_template}")
        return
        
    cfg, cfg_sha = sess.load(Path(a.config)) if a.config else (SessionConfig(), None)
    cli = {k: v for k, v in vars(a).items() if k not in ("config", "write_template", "take", "cam")}
    settings, take = sess.resolve(cli, cfg, a.take)
    
    keys, rotation = sess.cameras(",".join(CAMERAS) if a.cam == "both" else a.cam, cfg)
    unknown = [k for k in keys if k not in CAMERAS]
    if unknown:
        raise SystemExit(f"[ERROR] unknown camera key(s) {unknown}; configured: {list(CAMERAS)}")
    
    print(f"[*] preflight: {keys}")
    pre = check_network(keys)
    for r in pre:
        print(f"  {r['camera']:<6} {r['status'].upper():<4} {r['ip']}  arp {r['arp_mac']}  {r['detail']}")
    if any(r["status"] == "fail" for r in pre):
        raise SystemExit("[ERROR] preflight failed; nothing recorded. Fix the camera(s) above or pass --cam explicitly.")

    start = dt.datetime.now(dt.timezone.utc)
    outdir = (
        Path(settings.root) / settings.kind / 
        f"{settings.session}_T{settings.take:02d}_{settings.move}_{start:%Y%m%dT%H%M%SZ}"
    )
    outdir.mkdir(parents=True)
    if a.config:
        shutil.copy2(a.config, outdir / "session.yaml")
    
    repo = Path(__file__).resolve().parent
    git = git_info(repo)
    version = repo / "VERSION"
    manifest = {
        **asdict(settings), "cam": ",".join(keys), "cameras": keys, "rotation": rotation,
        "utc_start": start.isoformat(),
        "mono_to_utc_offset_s": time.time() - time.monotonic(),
        "session_file": {"path": a.config, "sha256": cfg_sha, "copy": "session.yaml" if a.config else None},
        "take_entry": asdict(take) if take else None, "rig": cfg.rig, "session_notes": cfg.notes,
        "preflight": pre, "git": git,
        "host": {
            "hostname": socket.gethostname(), "python": platform.python_version(), "kernel": platform.release()
        },
        "rgb": {"size": RGB_SIZE, "fps": FPS, "codec": "H265_MAIN", "kbps": settings.kbps,
                "gop": FPS, "b_frames": 0, "rate_control": "VBR"},
        "depth": {"size": DEPTH_SIZE, "stereo_input": STEREO_SIZE, "align": "CAM_A",
                  "format": "uint16 mm, raw concatenated frames, zstd"},
        "depthai": dai.__version__,
        "code_version": git['commit'] or (version.read_text().strip() if version.exists() else "unknown"),
        "chrony": subprocess.run(["chronyc", "-c", "tracking"], capture_output=True, text=True).stdout.strip(),
    }
    
    a = settings              # resolved values drive the pipeline
    barrier, stop, summary = threading.Barrier(len(keys)), threading.Event(), {}
    threads = [threading.Thread(target=run_camera, args=(k, outdir, a, barrier, stop, summary))
               for k in keys]
    for t in threads:
        t.start()
    interrupted = False
    try:  # wait for cameras, not a timer
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        interrupted = True
        print("\nStopping early...")
        stop.set()
        for t in threads:
            t.join(timeout=30)
    for k, t in zip(keys, threads):
        if t.is_alive():
            summary.setdefault(k, {})["error"] = "camera thread did not finish within 30 s"
            
    
    manifest["utc_end"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest["summary"] = summary
    status, reasons = take_status(summary, keys, a.seconds, interrupted)
    firsts = [s["rgb_first_ts_host"] for s in summary.values() if s.get("rgb_first_ts_host") is not None]
    manifest.update(
        status=status,
        reasons=reasons,
        interrupted=interrupted,
        criteria=CRITERIA,
        start_offset_ms=round((max(firsts) - min(firsts)) * 1000, 1) if len(firsts) > 1 else None,
    )
    if sys.stdin.isatty() and status != "failed":               # no note prompot for a take to be re-run
        try:
            manifest["post_note"] = input("Note for this take (Enter to skip): ").strip()
        except EOFError:
            manifest["post_note"] = ""
    manifest["files"] = {str(f.relative_to(outdir)): {"bytes": f.stat().st_size, "sha256": sha256(f)}
                         for f in sorted(outdir.rglob("*")) if f.is_file()}        
    tmp = outdir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, outdir / "manifest.json")               # last: a folder without it is considered incomplete
    
    print(f"\n{outdir}")
    for k, s in summary.items():
        if s.get("error"):
            print(f"  {k:<6} ERROR: {s['error']}")
        else:
            print(f"  {k:<6} rgb {s['rgb_frames']} (gaps {s['rgb_gaps']}, skipped-to-I {s['rgb_skipped_to_I']})  "
                  f"depth {s['depth_frames']} (gaps {s['depth_gaps']})")
    print(f"  status: {status}" + (f"  start offset {manifest['start_offset_ms']} ms" if manifest["start_offset_ms"] is not None else ""))
    for r in reasons:
        print(f"    - {r}")
    if status == "failed":
        raise SystemExit(f"[ERROR] take failed ({len(reasons)} reason(s)). Re-run the take")
    if status == "degraded":
        print("[WARN] take degraded: kept, but calibration builders skip it unless --allow-degraded")
        raise SystemExit(2)    


if __name__ == "__main__":
    main()
