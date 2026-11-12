#!/usr/bin/env python3
"""pose_smoke.py MODEL VIDEO OUT_PREFIX — FP32 RTMPose/RTMW on a video, whole frame as bbox."""
import sys, csv
import numpy as np, cv2, onnxruntime as ort

model, video, out = sys.argv[1:4]
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
_, _, H, W = sess.get_inputs()[0].shape
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
FEET_BY_K = {26: {20, 21, 22, 23, 24, 25},    # Halpe26: big toe, small toe, heel (L/R)
             133: {17, 18, 19, 20, 21, 22}}   # COCO-WholeBody: big toe, small toe, heel (L/R)


cap = cv2.VideoCapture(video)
fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
s = min(W / fw, H / fh); nw, nh = round(fw * s), round(fh * s)
ox, oy = (W - nw) // 2, (H - nh) // 2      # letterbox offsets into model input

vw = cv2.VideoWriter(out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (fw, fh))
f = open(out + ".csv", "w", newline=""); wr = csv.writer(f)
wr.writerow(["frame", "kpt", "x", "y", "score"])

i = 0
while True:
    ok, bgr = cap.read()
    if not ok:
        break
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x = ((canvas[..., ::-1].astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    sx, sy = sess.run(None, {"input": x})
    feet = FEET_BY_K.get(sx.shape[1], set())
    px, py = sx[0].argmax(-1) / 2.0, sy[0].argmax(-1) / 2.0   # bins are 2x pixels
    score = np.minimum(sx[0].max(-1), sy[0].max(-1))
    kx, ky = (px - ox) / s, (py - oy) / s                     # back to frame pixels
    for k, (a, b, c) in enumerate(zip(kx, ky, score)):
        wr.writerow([i, k, f"{a:.1f}", f"{b:.1f}", f"{c:.3f}"])
        if c > 0.3:
            cv2.circle(bgr, (int(a), int(b)), 6 if k in feet else 4,
                       (0, 255, 255) if k in feet else (0, 255, 0), -1)
    
    vw.write(bgr)
    i += 1

vw.release(); f.close()
print(f"{i} frames -> {out}.mp4, {out}.csv")
