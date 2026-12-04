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
# --- compile log (hailo compiler CLI, DFC 3.34); patterns from rtmpose_m L0, 2026-11-28 ---
_CTX_SELECTED = re.compile(r"Applying selected partition to (\d+) contexts?")
_CTX_MAP = re.compile(r"Context:\d+/(\d+)")                        # "Context:0/2" = index 0 of last index 2
_PART_DONE = re.compile(r"Partitioner finished after (\d+) iterations, Time it took: (.+)$")
_LIMITS = re.compile(r"(max_[a-z0-9_]+_utilization(?: \(weights\))?)=(\d+)%")
_UTIL_HDR = re.compile(r"_context_(\d+) utilization:")
_UTIL_ROW = re.compile(r"\|\s*(cluster_\d+|Total)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%\s*\|")
_BW_IO = re.compile(r"Bandwidth of model inputs: ([\d.]+) Mbps, outputs: ([\d.]+) Mbps")
_BW_DDR = re.compile(r"Bandwidth of DDR buffers: ([\d.]+) Mbps")
_BW_IC = re.compile(r"Bandwidth of inter context tensors: ([\d.]+) Mbps")
_ALLOC = re.compile(r"Successful Mapping \(allocation time: (.+?)\)")
_COMPILED = re.compile(r"Successful Compilation \(compilation time: (.+?)\)")
_KERNELS = re.compile(r"Compiling kernels of \S+?_context_(\d+)")   # only for the HEF actually built
_DUR = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)\b")
_UNIT_S = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}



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

def _seconds(text: str):
    """'4m 33s 845ms' -> 273.845; None if nothing parses"""
    parts = _DUR.findall(text)
    return round(sum(float(v) * _UNIT_S[u] for v, u in parts), 3) if parts else None


def _pct_row(m) -> dict:
    return {"control": float(m.group(2)), "compute": float(m.group(3)), "memory": float(m.group(4))}

def parse_compile_log(text: str) -> dict:
    """
    Facts from `hailo compiler` output. Bandwidth is per frame, as DFC prints it.
    utilization: one entry per context, its Total row plus every cluster row (Hailo-8: up to 8 clusters).
    A compile can take several passes (DFC retries with lower resource limits after a mapping
    failure): each "Applying selected partition" starts a new mapping, so per-pass state is reset
    there, and the final context count comes from the contexts whose kernels were compiled (printed
    only for the HEF that was built). Mapping may split a context, so it can exceed the last
    selected partition (RTMW E2 cmax, 2026-12-03: selected 7, built 8).
    """
    single, util_lines, limits, partitions, kernels = [], [], {}, [], set()
    selected = map_last = iters = part_time = alloc = comp = None
    bandwidth: dict = {}
    util: dict[int, dict] = {}
    cur = None
    for line in text.splitlines():
        s = line.strip()
        low = s.lower()
        if "single context" in low and ("error" in low or "fail" in low):
            single.append(s)
        if m := _CTX_SELECTED.search(s):
            selected = int(m.group(1))
            partitions.append(selected)
            util, cur, map_last = {}, None, None                   # a new pass maps a new partition
        if m := _KERNELS.search(s):
            kernels.add(int(m.group(1)))
        if m := _CTX_MAP.search(s):
            map_last = max(map_last or 0, int(m.group(1)))
        if m := _PART_DONE.search(s):
            iters, part_time = int(m.group(1)), m.group(2).strip()
        for k, v in _LIMITS.findall(s):
            limits[k] = int(v)
        if m := _UTIL_HDR.search(s):
            cur = int(m.group(1))
            util[cur] = {"context": cur, "total": None, "clusters": {}}
        elif cur is not None and (m := _UTIL_ROW.search(s)):
            util_lines.append(s)
            if m.group(1) == "Total":
                util[cur]["total"] = _pct_row(m)
                cur = None                                             # table ends at its Total row
            else:
                util[cur]["clusters"][m.group(1)] = _pct_row(m)
        if m := _BW_IO.search(s):
            bandwidth["inputs_mbps"], bandwidth["outputs_mbps"] = float(m.group(1)), float(m.group(2))
        if m := _BW_DDR.search(s):
            bandwidth["ddr_mbps"] = float(m.group(1))
        if m := _BW_IC.search(s):
            bandwidth["inter_context_mbps"] = float(m.group(1))
        if m := _ALLOC.search(s):
            alloc = m.group(1)
        if m := _COMPILED.search(s):
            comp = m.group(1)

    if kernels:
        contexts = max(kernels) + 1                                # the HEF that was built
    else:
        contexts = selected if selected is not None else (map_last + 1 if map_last is not None else None)
    tables = [util[k] for k in sorted(util)]
    return {
        "contexts": contexts,
        "contexts_consistent": contexts is not None and contexts == len(tables),   # final count vs final tables
        "contexts_source": "kernels" if kernels else ("partition" if selected is not None else "mapping"),
        "partitions_selected": partitions,                          # every pass's selected partition, in order
        "single_context_failed": bool(single),
        "single_context_lines": single[:20],
        "partition_iterations": iters,
        "partition_s": _seconds(part_time) if part_time else None,
        "allocation_s": _seconds(alloc) if alloc else None,
        "compilation_s": _seconds(comp) if comp else None,
        "resource_limits_pct": limits,
        "utilization": tables,
        "utilization_lines": util_lines[:100],
        "bandwidth": bandwidth,                                         # Mbps, single frame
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
