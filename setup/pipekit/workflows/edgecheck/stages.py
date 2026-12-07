"""
Edgecheck workflow (edge): PROBE -> RECORD   (edge plan section 10; the first task on any edge host)

PROBE   identity (D10), sensors (D11), and a short HailoRT power and temperature probe: it proves the power API
        and its enum names before any bench run depends on them. A missing sensor is recorded, not an error.
RECORD  edgecheck/<platform>/<record_key>/edgecheck.json (marker last), outputs.json; then the target's
        edge.hard checks decide: any hard failure fails the contract after the record is written, so the
        reasons travel back with the result.
"""
import json
import os
import time

from pipekit.core.hashing import sha256_json
from pipekit.core.outputs import write_outputs
from pipekit.core.stage import Stage
from pipekit.edge.identity import check_spec, collect, sensors, utc_ms
from pipekit.models.contract import Contract
from pipekit.models.edgecheck import (
    EDGECHECK_SCHEMA,
    EdgecheckFacts,
    EdgecheckParams,
    EdgecheckProbeTelemetry,
    EdgecheckRecord,
    EdgecheckRecordTelemetry,
)
from pipekit.models.stage import StageContext

STABLE = ("os", "kernel", "python", "environment_id", "virtualization", "dmi", "cpu", "memory_gb", "pcie",
          "packages")                                       # identity parts that define the record key


def telemetry_levels(sens: dict, power_ok: bool, observers) -> list:
    levels = ["T0", "T1"] + (["T2"] if power_ok else [])
    if any(r.get("energy_readable") for r in sens.get("rapl") or []):
        levels.append("rapl")
    return levels + [f"observer:{o}" for o in observers if o != "self"]


class ProbeEdge(Stage):
    name = "edgecheck_probe"
    telemetry_type = EdgecheckProbeTelemetry

    def run(self, ctx: StageContext, data: Contract) -> EdgecheckFacts:
        t0, tel = time.monotonic(), self.telemetry
        p = EdgecheckParams.from_params(data.params)
        ident = collect(ctx.work_dir)
        sens = sensors()
        probe = {"skipped": True}
        if p.power_probe_s > 0:
            try:
                from pipekit.hailo.hailort import idle_power
                probe = idle_power(p.power_probe_s)
            except Exception as e:                           # recorded; the T2 level is then unavailable
                probe = {"error": f"{type(e).__name__}: {e}"}
        tel.hostname, tel.module_serial = ident["hostname"], ident["hailo"].get("serial_number")
        tel.power_probe_ok = "avg_w" in probe
        tel.seconds = round(time.monotonic() - t0, 2)
        return EdgecheckFacts(p, ident, sens, probe)


class RecordEdge(Stage):
    name = "edgecheck_record"
    telemetry_type = EdgecheckRecordTelemetry

    def run(self, ctx: StageContext, data: EdgecheckFacts) -> EdgecheckRecord:
        p, tel, root = data.params, self.telemetry, ctx.settings.artifact_root
        checks = check_spec(p.edge, data.identity)
        if p.power_probe_s > 0:
            ok = "avg_w" in data.power_probe
            checks.append({"key": "power_probe", "level": "hard", "expected": "HailoRT power reading",
                           "got": data.power_probe.get("avg_w", data.power_probe.get("error")),
                           "ok": ok, "result": "pass" if ok else "fail"})
        failed = [c for c in checks if c["result"] == "fail"]
        warned = [c for c in checks if c["result"] == "warn"]
        verdict = "fail" if failed else ("warn" if warned else "pass")
        key_inputs = {"platform": p.platform, "module_serial": data.identity["hailo"].get("serial_number"),
                      **{k: data.identity.get(k) for k in STABLE}}
        observers = list(p.edge.get("observers") or ["self"])
        record = EdgecheckRecord(
            schema=EDGECHECK_SCHEMA,
            record_key=sha256_json(key_inputs)[:16],
            contract_key=ctx.contract.key,
            platform=p.platform,
            verdict=verdict,
            checks=checks,
            identity=data.identity,
            sensors=data.sensors,
            power_probe=data.power_probe,
            telemetry_levels=telemetry_levels(data.sensors, "avg_w" in data.power_probe, observers),
            created_on={"host": vars(ctx.host), "bundle_id": os.environ.get("PIPEKIT_BUNDLE_ID"), "utc": utc_ms()},
            observers=observers,
        )
        dest = root / "edgecheck" / p.platform / record.record_key
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / "edgecheck.json.tmp"
        tmp.write_text(json.dumps(record.to_dict(), indent=2, default=str))
        os.replace(tmp, dest / "edgecheck.json")
        write_outputs(ctx, dest)
        tel.verdict, tel.failed, tel.warned = verdict, len(failed), len(warned)
        tel.record_key, tel.record_path = record.record_key, str(dest / "edgecheck.json")
        if failed:
            raise RuntimeError("edgecheck failed: " + "; ".join(
                f"{c['key']} expected {c['expected']!r}, got {c['got']!r}" for c in failed))
        return record
