import sys, time, depthai as dai
ip = sys.argv[1] if len(sys.argv) > 1 else "192.168.85.101"
W, H = 1280, 720
with dai.Pipeline(dai.Device(dai.DeviceInfo(ip))) as p:
    cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    q = cam.requestOutput((W, H), dai.ImgFrame.Type.NV12, fps=30).createOutputQueue(maxSize=8, blocking=False)
    p.start()
    t0 = time.time()
    while time.time() - t0 < 8:
        f = q.get()
        if f.getSequenceNum() % 15 == 0:
            luma = f.getData()[: W * H].mean()
            print(f"seq {f.getSequenceNum():4d}  exp {f.getExposureTime().total_seconds()*1e6:6.0f} us  "
                  f"iso {f.getSensitivity():4d}  wb {f.getColorTemperature()} K  lens {f.getLensPosition()}  luma {luma:5.1f}")
