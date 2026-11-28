"""
Facts from hailo_sdk.client.log (DFC 3.34), and which algorithms each level must start.
Patterns come from Phase 0 tests 1-5. Levels 3/4 (Adaround) are not yet confirmed on a GPU host.
Everything matched is also kept as raw lines, so a pattern miss is visible in telemetry.
"""
import re

_MSG = re.compile(r"\]\s*|\s-\s")               # strip "[info] " / "... - " prefixes
_START = re.compile(r"^Starting (?P<name>[A-Z][\w\- ]*?)[\s.:]*$")
_SKIP = re.compile(r"^(?P<name>[A-Z][\w\- ]*?) skipped\b")
_RATIO = re.compile(r"Ratio of weights in 4bit is (?P<r>\d+(?:\.\d+)?)")
_FOURBIT = re.compile(r"Assigning 4bit", re.IGNORECASE)
_LAYER = re.compile(r"\blayers?\s+['\"]?(?P<name>[\w./-]+)")
_REDUCED = re.compile(r"reduc\w*.{0,40}optimization level|optimization level.{0,40}reduc\w*", re.IGNORECASE)
_SNR = re.compile(r"(?P<layer>output_layer\d+)\D{0,40}?(?P<snr>-?\d+\.\d+)")
_SCRATCH = re.compile(r"The algorithm (?P<alg>.+?) will use up to (?P<gb>\d+(?:\.\d+)?) GB of storage space")
_CTX_SELECTED = re.compile(r"Applying selected partition to (\d+) contexts?")
_CTX_MAP = re.compile(r"Context:\d+/(\d+)")                       # "Context:0/2" = index 0 of last index 2
_PART_DONE = re.compile(r"Partitioner finished after (\d+) iterations, Time it took: (.+)$")
_LIMITS = re.compile(r"(max_[a-z0-9_]+_utilization(?: \(weights\))?)=(\d+)%")



BC, QFT, ADAROUND = "Bias Correction", "Quantization-Aware Fine-Tuning", "Adaround"

LEVEL_RULES: dict[int, dict[str, tuple[str, ...]]] = {
    0: {"must": (),           "must_not": (BC, QFT, ADAROUND)},   # tests 1, 5
    1: {"must": (BC,),        "must_not": (QFT, ADAROUND)},       # test 2
    2: {"must": (QFT,),       "must_not": (ADAROUND,)},           # test 3
    3: {"must": (ADAROUND,),  "must_not": ()},                    # DFC docs; confirm on GPU host
    4: {"must": (ADAROUND,),  "must_not": ()},                    # DFC docs; confirm on GPU host
}

def _unique(seq) -> list:
    return list(dict.fromkeys(seq))

def parse_compile_log(text: str) -> dict:
    """
    Patterns checked on the first real compile (rtmpose_m L0, 2026-11-28). Raw lines are kept.
    contexts: "Applying selected partition to N contexts"; fallback: highest N in "Context:i/N" + 1.
    """
    single, util, bw, ctx_lines = [], [], [], []
    selected, map_last, iters, part_time, limits = None, None, None, None, dict()
    for line in text.splitlines():
        s = line.strip()
        low = s.lower()
        if "single context" in low and ("error" in low or "fail" in low):
            single.append(s)
        if m:= _CTX_SELECTED.search(s):
            selected = int(m.group(1))
        if m:= _CTX_MAP.search(s):
            map_last = max(map_last or 0, int(m.group(1)))
        if m:= _PART_DONE.search(s):
            iters, part_time = int(m.group(1)), m.group(2).strip()
        for k,v in _LIMITS.findall(s):
            limits[k] = int(v)
        if "context" in low and "_to_" not in low and "Trying parallel" not in s:
            ctx_lines.append(s)                     # skip the per-edge "Pass" and mapping-retry noise.
        if "%" in s and any(k in low for k in ("control", "compute", "memory")) and not _LIMITS.search(s):
            util.append(s)
        if "mbps" in low or "bandwidth" in low:
            bw.append(s)
        
    return {
        "contexts": selected if selected is not None else(map_last + 1 if map_last is not None else None),
        "single_context_failed": bool(single),
        "single_context_lines": single[:20],
        "partition_iterations": iters,
        "partition_time": part_time,   
        "resource_limits_pct": limits,                       # the 60% caps the compiler used
        "utilization_lines": util[:100],
        "bandwidth_lines": bw[:50],
        "context_lines": ctx_lines[:200],
    }

def parse_optimize_log(text:str) -> dict:
    started, skipped, four_bit, reduced, snr_lines = [], [], [], [], []
    scratch: dict[str, float] = dict()
    ratio = None
    for line in text.splitlines():
        msg = _MSG.split(line)[-1].strip()
        if m := _START.match(msg):
            started.append(m["name"].strip())
        if m := _SKIP.match(msg):
            skipped.append(m["name"].strip())
        if m := _RATIO.search(line):
            ratio = float(m["r"])
        if _FOURBIT.search(line):
            four_bit.append(line.strip())
        if _REDUCED.search(line):
            reduced.append(line.strip())
        if "SNR" in line or "snr" in line:
            snr_lines.append(line.strip())
        if m:= _SCRATCH.search(line):
            scratch[m["alg"].strip() ] = float(m["gb"])
    snr = {m["layer"]: float(m["snr"]) for l in snr_lines if (m := _SNR.search(l))}
    layers = _unique(m["name"] for l in four_bit if (m := _LAYER.search(l)))
    return {
        "started": _unique(started),
        "skipped": _unique(skipped),
        "ratio_achieved": ratio,
        "four_bit_layers": layers,
        "four_bit_lines": four_bit[:200],
        "level_reduced": reduced,
        "dfc_snr": snr,
        "snr_lines": snr_lines[:200],
        "scratch_gb_announced": scratch,            # DFC's upper bound per algorithm note - 18.45 announced, ~11 seen.
    }
  
def level_ok(level:int, facts: dict) -> tuple[bool, str]:
    rule, started = LEVEL_RULES[level], set(facts["started"])
    missing = [a for a in rule["must"] if a not in started]
    forbidden = [a for a in rule["must_not"] if a in started]
    ok = not missing and not forbidden and not facts["level_reduced"]
    return ok, f"missing={missing} forbidden={forbidden} reduced_lines={len(facts['level_reduced'])}"
