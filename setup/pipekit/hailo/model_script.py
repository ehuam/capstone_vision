"""
model_script: read a DFC model script (.alls), the text stored as =script= in optimize.json (and as
model_script.alls next to it), and say what it sets and what it changes.

The script is the truth about a configuration: a tag can be missing or partial, the script is what DFC ran.
One parser for the optimize reader, the catalog's v_config, kpt_probe and later reports.

    parse_script(text)          every command line: optional variable, command name, raw arguments
    script_extra(text)          the lines beyond pipekit's base script (the experiment's script_extra)
    base_settings(text)         what the base script sets: optimization / compression level, 4-bit ratio,
                                calibration set size, normalization mean and std
    precision_overrides(text)   the quantization_param lines that set a precision_mode
    summarize(text)             all of the above plus flags (dw16, conv16, any 16-bit, normalization)

The base script is the one pipekit.workflows.optimize.stages.render_script writes: normalization,
model_optimization_flavor, and two model_optimization_config lines, then OptimizeParams.script_extra.
BASE_COMMANDS names those commands once; tests/test_model_script.py renders a script with render_script and
reads it back, so a change to either side fails a test instead of drifting.

base_settings lets the catalog check a record against its own script (opt_level, ratio_requested,
calibset_size, normalization): the "configuration drift" the provenance tooling exists to rule out.

Grammar handled (DFC 3.34 model scripts as pipekit writes them): one command per line, `name(args)` or
`var = name(args)`, `#` comments, blank lines. Arguments are kept as text; quantization_param's first
argument (the layer selector) and precision_mode, and the base commands' keyword values, are read. Lines that
are not commands are kept under "unparsed" so a pattern miss is visible. Pure standard library.

Flags are conveniences derived from selector text, named for the experiments of 2026-12-01 to -03 (E2 "dw16",
E1 "conv16"); the override list is the record. A selector names depthwise layers when it contains "dw" as a
word start (e.g. {dw*}), plain convolutions when it contains "conv" (e.g. {conv*}, [conv1, conv18]).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Optional

MODEL_SCRIPT_VERSION = "1.1.0"

# pipekit's base model script (render_script): these commands are configuration, not an experiment's extra
BASE_COMMANDS = ("normalization", "model_optimization_flavor", "model_optimization_config")

_COMMAND = re.compile(r"^(?:(?P<var>[A-Za-z_]\w*)\s*=\s*)?(?P<cmd>[A-Za-z_]\w*)\s*\((?P<args>.*)\)\s*$")
_CMD_NAME = re.compile(r"^(?:\w+\s*=\s*)?(\w+)\s*\(")          # kpt_probe 0.3.1's rule, kept exactly
_MODE = re.compile(r"precision_mode\s*=\s*([A-Za-z0-9_]+)")
_KW = re.compile(r"(\w+)\s*=\s*([-+0-9.eE]+)")
_OPEN, _CLOSE = "([{", ")]}"
_BASE_KEYS = {"optimization_level": int, "compression_level": int, "auto_4bit_weights_ratio": float,
              "calibset_size": int}


@dataclass(frozen=True)
class ScriptCommand:
    lineno: int                 # 1-based line number in the script
    var: Optional[str]          # left-hand side of `var = cmd(...)`, else None
    cmd: str                    # command name, e.g. quantization_param, normalization, model_optimization_flavor
    args: str                   # the text between the outer parentheses
    line: str                   # the line as written (comment removed, stripped)


def _strip_comment(line: str) -> str:
    return line.split("#", 1)[0].strip()


def parse_script(text: Optional[str]) -> tuple[list[ScriptCommand], list[str]]:
    """(commands in order, lines that are not commands)."""
    commands, unparsed = [], []
    for i, raw in enumerate((text or "").splitlines(), start=1):
        line = _strip_comment(raw)
        if not line:
            continue
        if m := _COMMAND.match(line):
            commands.append(ScriptCommand(i, m.group("var"), m.group("cmd"), m.group("args").strip(), line))
        else:
            unparsed.append(line)
    return commands, unparsed


def script_extra(text: Optional[str]) -> tuple[str, ...]:
    """
    Model-script lines beyond pipekit's base script (the experiment's script_extra), in order. Moved from
    capstone_tools.kpt_probe 0.3.1 unchanged: whole-line comments and blank lines dropped, a line whose
    command is a BASE_COMMANDS entry dropped, every other line kept as written (stripped).
    """
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _CMD_NAME.match(line)
        if m and m.group(1) in BASE_COMMANDS:
            continue
        out.append(line)
    return tuple(out)


def split_top_level(args: str) -> list[str]:
    """Split an argument string at commas outside (), [] and {}: '{dw*}, precision_mode=a16_w16' -> 2 parts."""
    parts, depth, cur = [], 0, []
    for ch in args:
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def base_settings(text: Optional[str]) -> dict[str, Any]:
    """
    What the base commands set: optimization_level, compression_level, auto_4bit_weights_ratio, calibset_size
    (None when absent) and normalization {mean, std} (None when absent or not two literal lists). A key set
    twice keeps the last value, as DFC applies commands in order.
    """
    out: dict[str, Any] = {k: None for k in _BASE_KEYS}
    out["normalization"] = None
    for c in parse_script(text)[0]:
        if c.cmd == "normalization":
            parts = split_top_level(c.args)
            try:
                mean, std = (ast.literal_eval(p) for p in parts[:2])
                out["normalization"] = {"mean": [float(v) for v in mean], "std": [float(v) for v in std]}
            except (ValueError, SyntaxError, TypeError):
                out["normalization"] = None
        elif c.cmd in BASE_COMMANDS:
            for k, v in _KW.findall(c.args):
                if k in _BASE_KEYS:
                    try:
                        out[k] = _BASE_KEYS[k](float(v)) if _BASE_KEYS[k] is int else float(v)
                    except ValueError:
                        pass
    return out


def precision_overrides(text: Optional[str]) -> list[dict[str, Any]]:
    """
    quantization_param commands that set precision_mode, in script order:
    {selector, precision_mode, bits_activation, bits_weight, line, lineno}. bits come from modes of the form
    a<N>_w<M> (a16_w16 -> 16, 16); other modes leave them None.
    """
    out = []
    for c in parse_script(text)[0]:
        if c.cmd != "quantization_param" or not (m := _MODE.search(c.args)):
            continue
        parts = split_top_level(c.args)
        selector = parts[0] if parts and "=" not in parts[0] else None
        mode = m.group(1)
        bits = re.fullmatch(r"a(\d+)_w(\d+)", mode)
        out.append({"selector": selector, "precision_mode": mode,
                    "bits_activation": int(bits.group(1)) if bits else None,
                    "bits_weight": int(bits.group(2)) if bits else None,
                    "line": c.line, "lineno": c.lineno})
    return out


def _is_16(o: dict) -> bool:
    return 16 in (o["bits_activation"], o["bits_weight"])


def _names(selector: Optional[str], word: str) -> bool:
    """True when the selector names layers starting with `word` (dw, conv) as a word, not inside another name."""
    return bool(selector) and re.search(rf"(?<![A-Za-z0-9_]){word}", selector) is not None


def summarize(text: Optional[str]) -> dict[str, Any]:
    """
    One record row's view of a script: commands (names in order), base settings, script_extra lines,
    precision overrides, flags sixteen_bit (any 16-bit override), dw16 / conv16 (a 16-bit override naming
    dw* / conv* layers), normalization (a normalization command present), and unparsed lines.
    """
    commands, unparsed = parse_script(text)
    overrides = precision_overrides(text)
    sixteen = [o for o in overrides if _is_16(o)]
    return {
        "model_script_version": MODEL_SCRIPT_VERSION,
        "commands": [c.cmd for c in commands],
        "base": base_settings(text),
        "script_extra": list(script_extra(text)),
        "precision_overrides": overrides,
        "sixteen_bit": bool(sixteen),
        "dw16": any(_names(o["selector"], "dw") for o in sixteen),
        "conv16": any(_names(o["selector"], "conv") for o in sixteen),
        "normalization": any(c.cmd == "normalization" for c in commands),
        "unparsed": unparsed,
    }


def check_against_record(text: Optional[str], record: dict) -> list[str]:
    """
    Differences between a script's base settings and the optimize record that carries it (opt_level,
    ratio_requested, calibset_size, normalization). An empty list means the record says what the script did.
    """
    b, problems = base_settings(text), []
    pairs = (("optimization_level", "opt_level"), ("auto_4bit_weights_ratio", "ratio_requested"),
             ("calibset_size", "calibset_size"))
    for skey, rkey in pairs:
        if rkey in record and b[skey] is not None and record[rkey] is not None and float(b[skey]) != float(record[rkey]):
            problems.append(f"{skey}={b[skey]} in script, {rkey}={record[rkey]} in record")
    norm = record.get("normalization")
    if b["normalization"] and isinstance(norm, dict) and "mean" in norm and "std" in norm:
        if [float(v) for v in norm["mean"]] != b["normalization"]["mean"] or \
           [float(v) for v in norm["std"]] != b["normalization"]["std"]:
            problems.append(f"normalization {b['normalization']} in script, {norm} in record")
    return problems
