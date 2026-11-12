import sys, numpy as np, depthai as dai
ip = sys.argv[1]; exp_us = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
iso = int(sys.argv[3]) if len(sys.argv) > 3 else 400
W, H, N = 1280, 720, 300                      # 10 s at 30 fps
with dai.Pipeline(dai.Device(dai.DeviceInfo(ip))) as p:
    cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    cam.initialControl.setManualExposure(exp_us, iso)
    cam.initialControl.setManualWhiteBalance(5600)
    q = cam.requestOutput((W, H), dai.ImgFrame.Type.NV12, fps=30).createOutputQueue(maxSize=64, blocking=False)
    p.start()
    for _ in range(30):
        q.get()                                # settle
    y, seq = [], []
    while len(y) < N:
        f = q.get(); y.append(float(f.getData()[: W * H].mean())); seq.append(f.getSequenceNum())
y = np.array(y); cv = y.std() / y.mean() * 100
spec = np.abs(np.fft.rfft(y - y.mean())); fr = np.fft.rfftfreq(N, 1 / 30); k = spec[1:].argmax() + 1
print(f"luma {y.mean():.1f}  CV {cv:.2f}%  range {y.min():.1f}-{y.max():.1f}  "
      f"peak {fr[k]:.2f} Hz  gaps {seq[-1] - seq[0] + 1 - N}")
