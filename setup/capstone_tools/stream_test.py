"""Module: stream_test.py

Separation of Concerns: Live pipeline validation. Opens a DepthAI v3 pipeline
per camera (RGB, optionally stereo depth aligned to RGB), pulls frames for a
fixed window, and reports throughput, dropped frames, and link bandwidth.
Cameras run concurrently (one thread each, barrier-synced start) to reproduce
the real dual-camera workload.
"""

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from capstone_tools.config import CAMERAS, CameraEndpoint

WARMUP_FRAMES = 15
STEREO_SIZE = (640, 400)


@dataclass
class StreamResult:
  key: str
  name: str
  ip: str
  frames: int = 0
  dropped: int = 0
  fps: float = 0.0
  mbps: float = 0.0
  rgb_shape: Optional[Tuple[int, int]] = None
  depth_shape: Optional[Tuple[int, int]] = None
  error: Optional[str] = None


def _build_pipeline(p, dai, rgb_size, fps, depth, encoded=False, kbps=20000):
  cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
+  if encoded:
    # Mirror record.py: on-device H.265, VBR, 1 s GOP, no B-frames
    rgb = cam.requestOutput(rgb_size, dai.ImgFrame.Type.NV12, fps=fps)
    enc = p.create(dai.node.VideoEncoder).build(
        rgb, frameRate=fps, profile=dai.VideoEncoderProperties.Profile.H265_MAIN)
    enc.setBitrateKbps(kbps)
    enc.setRateControlMode(dai.VideoEncoderProperties.RateControlMode.VBR)
    enc.setKeyframeFrequency(fps)
    enc.setNumBFrames(0)
    rgb_q = enc.out.createOutputQueue(maxSize=64, blocking=False)
  else:
    rgb_q = cam.requestOutput(rgb_size, fps=fps).createOutputQueue(maxSize=64, blocking=False)
 

  depth_q = None
  if depth:
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = p.create(dai.node.StereoDepth)
    left.requestOutput(STEREO_SIZE, fps=fps).link(stereo.left)
    right.requestOutput(STEREO_SIZE, fps=fps).link(stereo.right)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    # Depth at half the RGB resolution; keypoint (x, y) scales by 0.5 to sample z
    stereo.setOutputSize(rgb_size[0] // 2, rgb_size[1] // 2)
    depth_q = stereo.depth.createOutputQueue(maxSize=64, blocking=False)

  return rgb_q, depth_q


def run_stream(key: str, cam: CameraEndpoint, seconds: int, rgb_size, fps: int,
               depth: bool, barrier: threading.Barrier,
               out: Dict[str, StreamResult],
               encoded: bool = False, kbps: int = 20000) -> None:
  res = StreamResult(key=key, name=cam.name, ip=cam.target_ip)
  out[key] = res
  try:
    import depthai as dai

    with dai.Pipeline(dai.Device(dai.DeviceInfo(cam.target_ip))) as p:
      rgb_q, depth_q = _build_pipeline(p, dai, rgb_size, fps, depth, encoded, kbps)
      p.start()

      for _ in range(WARMUP_FRAMES):
        rgb_q.get()
        if depth_q:
          depth_q.get()
          
      barrier.wait(timeout=60)  # start measuring on both cameras together

      # Discard frames that queued up while waiting at the barrier
      rgb_q.tryGetAll()
      if depth_q:
        depth_q.tryGetAll()

      first_seq = last_seq = None
      first_ts = last_ts = None
      nbytes = 0
      t0 = time.monotonic()
      while time.monotonic() - t0 < seconds and p.isRunning():
        f = rgb_q.get()
        seq = f.getSequenceNum()
        ts = f.getTimestampDevice().total_seconds()  # device clock
        if first_seq is None:
          first_seq, first_ts = seq, ts
        last_seq, last_ts = seq, ts
        res.frames += 1
        res.rgb_shape = tuple(rgb_size) if encoded else (f.getWidth(), f.getHeight())
        nbytes += f.getData().nbytes
        if depth_q:
          d = depth_q.get()
          res.depth_shape = (d.getWidth(), d.getHeight())
          nbytes += d.getData().nbytes

      span = (last_ts - first_ts) if res.frames > 1 else 0.0
      if span > 0:
        res.fps = (res.frames - 1) / span   # intervals / device-time span
        res.mbps = nbytes * 8 / span / 1e6
      res.dropped = (last_seq - first_seq + 1) - res.frames if first_seq is not None else 0

  except threading.BrokenBarrierError:
    res.error = "aborted: other camera failed during startup"
  except Exception as e:
    res.error = str(e)
    barrier.abort()


def run_concurrent(keys: List[str], seconds: int = 10,
                   rgb_size=(1280, 720), fps: int = 30,
                   depth: bool = True, encoded: bool = False,
                   kbps: int = 20000) -> List[StreamResult]:
  results: Dict[str, StreamResult] = {}
  barrier = threading.Barrier(len(keys))
  threads = [
      threading.Thread(
          target=run_stream,
          args=(k, CAMERAS[k], seconds, rgb_size, fps, depth, barrier, results,
                encoded, kbps),
          daemon=True,
      )
      for k in keys
  ]
  for t in threads:
    t.start()
  for t in threads:
    t.join(timeout=seconds + 120)
  return [results[k] for k in keys if k in results]


if __name__ == "__main__":
  for r in run_concurrent(list(CAMERAS)):
    print(r)
