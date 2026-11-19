"""Order-independent work runs off the critical path:
   - AsyncSink: one writer thread appends JSONL records (events, metrics, artifacts)
   - hash_files: artifact hashing in a thread pool
   - Heartbeat: keeps the queue lease alive
The engine calls sink.close() as a barrier before writing _COMPLETE."""
from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

_STOP = object()


class AsyncSink:
    """Single consumer thread -> appends to <dir>/<table>.<source>.jsonl. Writes never block steps.
    One file per writer process (source), so the orchestrator and the DFC worker never share a file."""

    def __init__(self, out_dir: Path, source: str = "orch"):
        self.out_dir = out_dir
        self.source = source
        self._q: "queue.Queue" = queue.Queue()
        self._errors: list[BaseException] = []
        self._t = threading.Thread(target=self._run, name="sink", daemon=True)
        self._t.start()

    def put(self, table: str, record: dict) -> None:
        self._q.put((table, record))

    def _run(self) -> None:
        handles: dict[str, object] = {}
        try:
            while True:
                item = self._q.get()
                if item is _STOP:
                    break
                table, record = item
                fh = handles.get(table)
                if fh is None:
                    fh = handles[table] = (self.out_dir / f"{table}.{self.source}.jsonl").open("a")
                fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
                fh.flush()
        except BaseException as e:        # surfaced at close()
            self._errors.append(e)
        finally:
            for fh in handles.values():
                fh.close()

    def close(self) -> None:
        """Barrier: drains the queue, joins the thread, re-raises writer errors."""
        self._q.put(_STOP)
        self._t.join()
        if self._errors:
            raise RuntimeError("sink writer failed") from self._errors[0]


def make_recorder(sink: AsyncSink, attempt_id: str) -> tuple[Callable, Callable]:
    """Closure: captures attempt_id, start time and a sequence counter.
    record(step, status, **facts) -> step_events; metric(name, value, unit, source) -> metrics."""
    t0 = time.monotonic()
    seq = 0
    lock = threading.Lock()

    def record(step: str, status: str, **facts) -> None:
        nonlocal seq
        with lock:
            seq += 1
            n = seq
        sink.put("step_events", {"attempt_id": attempt_id, "writer": sink.source, "seq": n, "step": step,
                                 "status": status, "t_offset_s": round(time.monotonic() - t0, 3),
                                 "facts": facts})

    def metric(name: str, value: float, unit: str = "", source: str = "") -> None:
        sink.put("metrics", {"attempt_id": attempt_id, "writer": sink.source, "name": name, "value": value,
                             "unit": unit, "source": source})

    return record, metric


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def hash_files(base: Path, paths: Iterable[Path], workers: int = 4) -> list[dict]:
    """Parallel hashing; returns artifact rows with paths relative to the bundle."""
    paths = [p for p in paths if p.is_file()]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        digests = list(ex.map(sha256_file, paths))
    return [{"path": str(p.relative_to(base)), "sha256": d, "bytes": p.stat().st_size,
             "kind": p.suffix.lstrip(".") or "file"} for p, d in zip(paths, digests)]


class Heartbeat:
    """Calls beat() every `interval` seconds until stopped (context manager)."""

    def __init__(self, beat: Callable[[], None], interval: float):
        self._beat, self._interval = beat, interval
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="heartbeat", daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._beat()
            except Exception:
                pass   # a missed beat only shortens the lease; next one retries

    def __enter__(self):
        self._t.start(); return self

    def __exit__(self, *exc):
        self._stop.set(); self._t.join()
