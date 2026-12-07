"""
HailoRT 4.24 (hailo_platform) behind the small interface the bench runner uses. Edge only; hailo_platform is
imported when a function runs, never at module import, so VM 102 can import pipekit without it.

    HailoChip     one HEF on one VDevice: input UINT8 (normalization is inside the HEF), outputs dequantized
                  FLOAT32; infer() (one frame in flight), submit() / collect() (async, a pool of `depth` bindings).
                  Scheduler NONE and the network activated by the runner: VM 103 (2026-12-07) showed async requests
                  fail with HAILO_STREAM_NOT_ACTIVATED under the default params (scheduling 0 = NONE, not
                  activated); ROUND_ROBIN or NONE + activate() both work. One model on the chip needs no scheduler.
                  Every request is checked: the first value of each output is set to NaN before it and must be
                  overwritten after it, so a request that returns without running cannot be timed as one.
    PowerMeter    chip power on the module's sensor (OVERCURRENT_PROTECTION on the M.2 module): start / read /
                  stop. Measuring switches the protection off until stop(): callers stop in a finally (design 10)
    temperature   chip temperature (two sensors)
    idle_power    power with no network loaded, through a plain Device (the same as hailortcli measure-power)

API confirmed on VM 103 (2026-12-07): VDevice.create_infer_model, configure, create_bindings, run, run_async,
wait_for_async_ready; control.{start,get,stop}_power_measurement, get_chip_temperature. The enum names used
for the power settings (SamplingPeriod.PERIOD_1100us, AveragingFactor.AVERAGE_256,
MeasurementBufferIndex.MEASUREMENT_BUFFER_INDEX_0, DvmTypes.AUTO, PowerMeasurementTypes.POWER) are checked by
edgecheck's power probe before any bench runs.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

SAMPLING_PERIODS = {140: "PERIOD_140us", 204: "PERIOD_204us", 332: "PERIOD_332us", 588: "PERIOD_588us",
                    1100: "PERIOD_1100us", 2116: "PERIOD_2116us", 4156: "PERIOD_4156us", 8244: "PERIOD_8244us"}
AVERAGING = {1: "AVERAGE_1", 4: "AVERAGE_4", 16: "AVERAGE_16", 64: "AVERAGE_64", 128: "AVERAGE_128",
             256: "AVERAGE_256", 512: "AVERAGE_512", 1024: "AVERAGE_1024"}


def _hp():
    import hailo_platform
    return hailo_platform


def _enum(name: str):
    hp = _hp()
    obj = getattr(hp, name, None)
    if obj is None:
        from hailo_platform.pyhailort import pyhailort
        obj = getattr(pyhailort, name)
    return obj


def temperature(control) -> Dict[str, Any]:
    try:
        t = control.get_chip_temperature()
        return {"ts0_c": round(float(t.ts0_temperature), 2), "ts1_c": round(float(t.ts1_temperature), 2)}
    except Exception as e:                                           # recorded, never fatal
        return {"error": f"{type(e).__name__}: {e}"}


class PowerMeter:
    def __init__(self, control, sampling_period_us: int = 1100, averaging: int = 256):
        if sampling_period_us not in SAMPLING_PERIODS:
            raise ValueError(f"sampling period {sampling_period_us} us not in {sorted(SAMPLING_PERIODS)}")
        if averaging not in AVERAGING:
            raise ValueError(f"averaging factor {averaging} not in {sorted(AVERAGING)}")
        self.control, self.sp, self.av = control, sampling_period_us, averaging
        self.running = False

    def _buffer(self):
        return _enum("MeasurementBufferIndex").MEASUREMENT_BUFFER_INDEX_0

    def start(self) -> None:
        c = self.control
        c.stop_power_measurement()                                   # clean state; harmless when idle
        c.set_power_measurement(self._buffer(), _enum("DvmTypes").AUTO, _enum("PowerMeasurementTypes").POWER)
        self.running = True                                          # from here on, stop() must run
        c.start_power_measurement(averaging_factor=getattr(_enum("AveragingFactor"), AVERAGING[self.av]),
                                  sampling_period=getattr(_enum("SamplingPeriod"), SAMPLING_PERIODS[self.sp]))

    def read(self) -> Dict[str, Any]:
        m = self.control.get_power_measurement(self._buffer(), should_clear=True)
        return {"avg_w": float(m.average_value), "min_w": float(m.min_value), "max_w": float(m.max_value),
                "samples": int(m.total_number_of_samples),
                "sampling_period_us": self.sp, "averaging": self.av, "sensor": "AUTO"}

    def stop(self) -> None:
        if self.running:
            self.running = False
            self.control.stop_power_measurement()


def idle_power(seconds: float, sampling_period_us: int = 1100, averaging: int = 256) -> Dict[str, Any]:
    """chip power with no network loaded, `seconds` long, then the temperature"""
    dev = _hp().Device()
    meter = PowerMeter(dev.control, sampling_period_us, averaging)
    try:
        start = time.monotonic()
        meter.start()
        time.sleep(seconds)
        out = meter.read()
        out["seconds"] = round(time.monotonic() - start, 3)
    finally:
        try:
            meter.stop()
        finally:
            out_t = temperature(dev.control)
            dev.release()
    return {**out, "temperature": out_t}


class HailoChip:
    """
    One HEF, configured once; used as a context manager. Not thread safe: infer() and submit() are not mixed
    inside one window.
    """

    def __init__(self, hef: Path, depth: int = 4, power_mode: str = "performance",
                 sampling_period_us: int = 1100, averaging: int = 256, timeout_ms: int = 10000):
        self.hef, self.depth, self.power_mode = Path(hef), int(depth), power_mode
        self.sp, self.av, self.timeout_ms = sampling_period_us, averaging, timeout_ms
        self.vdevice = self.cfg = self._cfg_cm = self.device = self.model = None
        self._active = False
        self.meter: Optional[PowerMeter] = None

    # ----- lifecycle -----
    def __enter__(self) -> "HailoChip":
        hp = _hp()
        params = hp.VDevice.create_params()
        params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.NONE
        self.vdevice = hp.VDevice(params)
        try:
            model = self.model = self.vdevice.create_infer_model(str(self.hef))
            model.set_batch_size(1)
            self.power_mode_set = self._set_power_mode(model)
            model.input().set_format_type(hp.FormatType.UINT8)
            self.input_name = model.input().name
            self.input_shape = tuple(int(v) for v in model.input().shape)
            self.output_names = list(model.output_names)
            for n in self.output_names:
                model.output(n).set_format_type(hp.FormatType.FLOAT32)
            self.output_shapes = {n: tuple(int(v) for v in model.output(n).shape) for n in self.output_names}
            self._cfg_cm = model.configure()
            self.cfg = self._cfg_cm.__enter__()
            self.cfg.activate()                                     # scheduler NONE: the runner activates
            self._active = True
            self._slots = [self._bindings() for _ in range(self.depth)]
            self._free = deque(range(self.depth))
            self.device = self.vdevice.get_physical_devices()[0]    # keep it: a dropped Device is released,
            self.control = self.device.control                      # and its control with it
            self.meter = PowerMeter(self.control, self.sp, self.av)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        try:
            if self.meter is not None:
                self.meter.stop()
        finally:
            try:
                if self._active:
                    self._active = False
                    self.cfg.deactivate()
            finally:
                try:
                    if self._cfg_cm is not None:
                        self._cfg_cm.__exit__(None, None, None)
                finally:
                    if self.vdevice is not None:
                        self.vdevice.release()
                    self.vdevice = self.cfg = self._cfg_cm = self.device = self.model = None

    def _set_power_mode(self, model) -> str:
        hp = _hp()
        enum = getattr(hp, "HailoPowerMode", None) or getattr(hp, "PowerMode", None)
        if enum is None or not hasattr(model, "set_power_mode"):
            return "default (no power-mode API)"
        for name in (self.power_mode.upper(), f"HAILO_POWER_MODE_{self.power_mode.upper()}"):
            if hasattr(enum, name):
                model.set_power_mode(getattr(enum, name))
                return name
        return f"default ({self.power_mode!r} not in {enum.__name__})"

    def _bindings(self) -> Tuple[Any, Dict[str, np.ndarray]]:
        b = self.cfg.create_bindings()
        outs = {n: np.empty(self.output_shapes[n], np.float32) for n in self.output_names}
        for n, buf in outs.items():
            b.output(n).set_buffer(buf)
        return b, outs

    # ----- inference -----
    @staticmethod
    def _arm(outs: Dict[str, np.ndarray]) -> None:
        for o in outs.values():
            o.flat[0] = np.nan

    @staticmethod
    def _check(outs: Dict[str, np.ndarray]) -> None:
        if missed := [n for n, o in outs.items() if np.isnan(o.flat[0])]:
            raise RuntimeError(f"request returned without writing outputs {missed}")

    def infer(self, frame: np.ndarray) -> Dict[str, np.ndarray]:
        b, outs = self._slots[0]
        b.input().set_buffer(np.ascontiguousarray(frame))
        self._arm(outs)
        self.cfg.run([b], self.timeout_ms)
        self._check(outs)
        return {n: o.copy() for n, o in outs.items()}

    def submit(self, frame: np.ndarray) -> Any:
        if not self._free:
            raise RuntimeError(f"submit with {self.depth} frames in flight: collect one first")
        slot = self._free.popleft()
        b, outs = self._slots[slot]
        b.input().set_buffer(np.ascontiguousarray(frame))
        self._arm(outs)
        self.cfg.wait_for_async_ready(timeout_ms=self.timeout_ms)
        state: Dict[str, Any] = {"done_ns": 0, "error": None}

        def done(completion_info=None, state=state, **_):
            # runs on HailoRT's thread: an exception here aborts the whole process, so nothing may escape
            try:
                state["done_ns"] = time.monotonic_ns()
                exc = getattr(completion_info, "exception", None)
                if exc is not None:
                    state["error"] = exc
            except BaseException as e:
                state["error"] = e

        job = self.cfg.run_async([b], done)
        return slot, job, state

    def collect(self, token: Any) -> Tuple[Dict[str, np.ndarray], int]:
        slot, job, state = token
        try:
            job.wait(self.timeout_ms)
            if state["error"] is not None:
                raise RuntimeError(f"async inference failed: {state['error']}")
            self._check(self._slots[slot][1])
            outs = {n: o.copy() for n, o in self._slots[slot][1].items()}
        finally:
            self._free.append(slot)
        return outs, state["done_ns"] or time.monotonic_ns()

    def temperature(self) -> Dict[str, Any]:
        return temperature(self.control)

    def describe(self) -> Dict[str, Any]:
        return {"input": {"name": self.input_name, "shape": list(self.input_shape), "format": "UINT8"},
                "outputs": {n: {"shape": list(s), "format": "FLOAT32 (dequantized)"}
                            for n, s in self.output_shapes.items()},
                "batch_size": 1, "depth": self.depth, "power_mode": self.power_mode_set,
                "scheduling": "NONE, network activated by the runner"}
