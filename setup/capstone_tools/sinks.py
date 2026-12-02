"""
Output sinks for capstone_tools utilities: a tool computes result objects, a sink writes them.
Adding an output format means adding a sink; the tool does not change.

    sink.open(header)     once, before the first result (tool, arguments, time)
    sink.write(result)    once per result, as soon as it exists (streaming)
    sink.close()          once, at the end (JsonSink writes its file here)

A result is anything with to_dict() (a dataclass record) or a plain mapping.

    TableSink   fixed-width rows on a text stream (stdout by default); columns are given by the tool
    JsonlSink   one JSON object per line, flushed per result; a file, or a stream for pipes (jq)
    JsonSink    one JSON document {"header": ..., "results": [...]}, written atomically on close
    MultiSink   fan-out to several sinks
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Union


def as_dict(result: Any) -> Dict[str, Any]:
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if isinstance(result, Mapping):
        return dict(result)
    raise TypeError(f"cannot write {type(result).__name__}: needs to_dict() or a mapping")


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "item"):                 # numpy scalar
        return o.item()
    if hasattr(o, "tolist"):               # numpy array
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def dumps(obj: Any, indent: Optional[int] = None) -> str:
    return json.dumps(obj, default=_json_default, sort_keys=True, indent=indent, allow_nan=False)


def dig(d: Any, path: str) -> Any:
    """d["a"]["b"] for path "a.b"; "." is the whole result; None when any step is missing."""
    if path == ".":
        return d
    for part in path.split("."):
        if not isinstance(d, Mapping) or part not in d:
            return None
        d = d[part]
    return d


class Sink:
    def open(self, header: Mapping[str, Any]) -> None:
        pass

    def write(self, result: Any) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "Sink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass(frozen=True)
class Column:
    header: str
    path: str                                          # dotted path into the result dict ("." = all)
    width: int = 8
    fmt: Union[str, Callable[[Any], str]] = "{}"       # format string or function; None prints "-"
    align: str = ">"                                   # ">" right, "<" left


class TableSink(Sink):
    def __init__(self, columns: Sequence[Column], stream: Optional[TextIO] = None):
        self.columns = list(columns)
        self.stream = stream

    def _out(self) -> TextIO:
        return self.stream or sys.stdout

    def _cell(self, col: Column, value: Any) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            text = "-"
        elif callable(col.fmt):
            text = col.fmt(value)
        else:
            text = col.fmt.format(value)
        if len(text) > col.width:
            text = text[: col.width - 1] + "~"
        return f"{text:{col.align}{col.width}}"

    def open(self, header: Mapping[str, Any]) -> None:
        line = " ".join(f"{c.header[:c.width]:{c.align}{c.width}}" for c in self.columns)
        print(line, file=self._out())
        print("-" * len(line), file=self._out())

    def write(self, result: Any) -> None:
        d = as_dict(result)
        print(" ".join(self._cell(c, dig(d, c.path)) for c in self.columns), file=self._out(), flush=True)


class JsonlSink(Sink):
    """path=None writes to the stream (stdout by default); a path is opened for writing, or appending."""

    def __init__(self, path: Optional[Path] = None, stream: Optional[TextIO] = None, append: bool = False):
        self.path, self.stream, self.append = (Path(path) if path else None), stream, append
        self._fh: Optional[TextIO] = None

    def open(self, header: Mapping[str, Any]) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a" if self.append else "w")

    def write(self, result: Any) -> None:
        out = self._fh or self.stream or sys.stdout
        out.write(dumps(as_dict(result)) + "\n")
        out.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class JsonSink(Sink):
    def __init__(self, path: Path):
        self.path = Path(path)
        self._header: Dict[str, Any] = {}
        self._results: List[Dict[str, Any]] = []
        self._closed = False

    def open(self, header: Mapping[str, Any]) -> None:
        self._header = dict(header)

    def write(self, result: Any) -> None:
        self._results.append(as_dict(result))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(dumps({"header": self._header, "results": self._results}, indent=2) + "\n")
        os.replace(tmp, self.path)


class MultiSink(Sink):
    def __init__(self, sinks: Sequence[Sink]):
        self.sinks = list(sinks)

    def open(self, header: Mapping[str, Any]) -> None:
        for s in self.sinks:
            s.open(header)

    def write(self, result: Any) -> None:
        for s in self.sinks:
            s.write(result)

    def close(self) -> None:
        for s in self.sinks:
            s.close()


def make_sink(kind: str, path: Optional[Path], columns: Sequence[Column], also_table: bool = False) -> Sink:
    """
    kind: table | jsonl | json. json needs a path; jsonl without a path streams to stdout, and then
    a table on stdout as well would interleave, so that combination is refused.
    """
    if kind == "table":
        main: Sink = TableSink(columns)
        also_table = False
    elif kind == "jsonl":
        if path is None and also_table:
            raise ValueError("jsonl to stdout and a table on stdout would mix; give --out-path")
        main = JsonlSink(path)
    elif kind == "json":
        if path is None:
            raise ValueError("--out json needs --out-path")
        main = JsonSink(path)
    else:
        raise ValueError(f"unknown output {kind!r} (table, jsonl, json)")
    return MultiSink([main, TableSink(columns)]) if also_table else main
