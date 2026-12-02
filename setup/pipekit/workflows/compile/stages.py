"""
Compile workflow: RESOLVE -> RUN -> PARSE -> RECORD (CPU; DFC CLI 'hailo compiler', as in Phase 0 test 4)

RESOLVE DFC version; optimize record complete and HAR hash; split's tail.onnx (host side of the HEF)
RUN     hailo compiler <optimized.har> --hw-arch hailo8 --output-dir dfc/ via dfc_env
PARSE   contexts, single-context outcome, utilization / bandwidth lines (best effort, never fails)
RECORD  compiled/<model>/<record_key>/ ... compile.json last; outputs.json
"""
import json, os, resource, shutil, time
from pathlib import Path
from typing import Optional


from pipekit.core.hashing import file_fact, sha256_json
from pipekit.core.outputs import place, write_outputs
from pipekit.core.proc import run_logged
from pipekit.core.stage import Stage
from pipekit.hailo.dfc import dfc_env, dfc_version
from pipekit.hailo.dfc_log import parse_compile_log
from pipekit.models.compile import (
    COMPILE_RECORD_SCHEMA,
    CmpParseTelemetry,
    CmpRecordTelemetry,
    CmpResolveTelemetry,
    CmpRunTelemetry,
    CompileInputs,
    CompileParams,
    CompileRecord,
    CompileRun,
    ParsedCompile
)
from pipekit.models.contract import Contract
from pipekit.models.stage import StageContext

OPTIMIZE_SCHEMAS = (1,2,3)              # 3: key fields only (worker sha, worker scheme, TF); nothing compile reads changed
DEADLINE_MARGIN_S = 300
SCRATCH_GLOB = "*_cache_*"

def _dir_bytes(d: Path) -> int:
    return sum(
        f.stat().st_size
        for f in d.rglob("*") if f.is_file()) if d.exists() else 0


class ResolveCompile(Stage):
    name = "compile_resolve"
    telemetry_type = CmpResolveTelemetry
    
    def run(self, ctx: StageContext, data: Contract) -> CompileInputs:
        t0, p, tel = time.monotonic(), CompileParams.from_params(data.params), self.telemetry
        if ctx.profile is not None and (why := data.requires.unmet(ctx.profile)):
            raise RuntimeError(f"host does not meet requirements: {why}")
        tel.work_free_gb = round(shutil.disk_usage(ctx.work_dir).free / 2 ** 30, 1)
        if data.requires.disk_gb and tel.work_free_gb < data.requires.disk_gb:
            raise RuntimeError(f"work dir: {tel.work_free_gb} GB free < {data.requires.disk_gb} GB required")
        
        tel.dfc_version = dfc_version(ctx.settings.dfc_bin)
        if tel.dfc_version != p.dfc_version:
            raise RuntimeError(f"DFC {tel.dfc_version} != contract {p.dfc_version}")
        
        root = ctx.settings.artifact_root
        odir = root / "optimized" / p.model_name / p.optimize_key
        opt = json.loads((odir / "optimize.json").read_text())
        if opt.get("schema") not in OPTIMIZE_SCHEMAS or opt["record_key"] != p.optimize_key:
            raise ValueError(f"{odir}/optimize.json: schema {opt.get('schema')} / key mismatch")
        har = file_fact(odir / "optimized.har")
        if har.sha256 != opt["files"]["optimized.har"]["sha256"]:
            raise ValueError(f"{har.path}: sha256 differs from optimize.json")
        tel.har_sha256, tel.synthetic = har.sha256, opt["synthetic"]
        
        sdir = root / "splits" / p.model_name / opt["inputs"]["split_key"]
        split = json.loads((sdir / "split.json").read_text())
        tail = file_fact(sdir / "tail.onnx")
        if tail.sha256 != split["tail"]["sha256"]:
            raise ValueError(f"{tail.path}: sha256 differs from split.json")
        
        dfc_dir = ctx.work_dir / "dfc"
        dfc_dir.mkdir(parents=True, exist_ok=True)
        tel.seconds = round(time.monotonic() - t0, 2)
        return CompileInputs(
            p,
            opt,
            har,
            split,
            tail,
            dfc_dir,
            tel.dfc_version
        )


class RunCompile(Stage):
    name = "compile_run"
    telemetry_type = CmpRunTelemetry
    
    
    @staticmethod
    def _timeout(ctx: StageContext) -> Optional[float]:
        left = ctx.profile.seconds_left() if ctx.profile is not None else None
        return None if left is None else max(60.0, left - DEADLINE_MARGIN_S)
    
    def run(self, ctx: StageContext, data: CompileInputs) -> CompileRun:
        t0, tel, p = time.monotonic(), self.telemetry, data.params
        tmp = data.dfc_dir / "tmp"
        tmp.mkdir(exist_ok=True)
        script_args: tuple[str, ...] = ()
        if p.compiler_script:                       # the contract holds the lines; the path is this host's
            script = data.dfc_dir / "compile_script.alls"
            script.write_text("\n".join(p.compiler_script) + "\n")
            script_args = ("--model-script", str(script))        
        cmd = (
            str(ctx.settings.dfc_bin / "hailo"),
            "compiler",
            str(data.har.path),
            "--hw-arch", p.hw_arch,
            "--output-dir", str(data.dfc_dir),
            *script_args,
            *p.compiler_extra
        )
        tel.timeout_s = self._timeout(ctx)
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            rc, _ = run_logged(cmd, data.dfc_dir, data.dfc_dir / "compile.log",
                               env=dfc_env(ctx, tmpdir=tmp), timeout=tel.timeout_s)
        finally:
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            shutil.rmtree(tmp, ignore_errors=True)
            for d in data.dfc_dir.glob(SCRATCH_GLOB):
                if d.is_dir():
                    tel.scratch_left_bytes += _dir_bytes(d)
                    shutil.rmtree(d, ignore_errors=True)
        tel.rc, tel.seconds = rc, round(time.monotonic() - t0, 2)
        tel.user_s = round(after.ru_utime - before.ru_utime)
        tel.sys_s = round(after.ru_stime - before.ru_stime, 1)
        tel.peak_rss_gb_children = round(after.ru_maxrss / 2**20, 2) # largest child so far (upper bound)
        if rc != 0:
            raise RuntimeError(f"hailo compiler rc={rc}: see dfc/compile.log")
        net = data.split["net_name"]
        hef_path = data.dfc_dir / f"{net}.hef"
        if not hef_path.exists():
            found = sorted(data.dfc_dir.glob("*.hef"))
            if len(found) != 1:
                raise RuntimeError(f"expected {hef_path.name}, found {[f.name for f in found]}")
            hef_path = found[0]
        hef = file_fact(hef_path)
        tel.hef_bytes = hef.bytes
        if hef.bytes == 0:
            raise RuntimeError(f"{hef_path} is empty")
        ch = data.dfc_dir / f"{net}_compiled.har"
        return CompileRun(
            data,
            hef,
            file_fact(ch) if ch.exists() else None,
            data.dfc_dir / "compile.log",
            cmd,
            rc,
            tel.seconds,
            {"user_s": tel.user_s, "sys_s": tel.sys_s,
             "peak_rss_gb_children": tel.peak_rss_gb_children},
             tel.scratch_left_bytes
        )
    
    
class ParseCompile(Stage):
    name = "compile_parse"
    telemetry_type = CmpParseTelemetry
    
    def run(self, ctx: StageContext, data: CompileRun) -> ParsedCompile:
        facts = parse_compile_log(data.log.read_text(errors="replace"))
        t = self.telemetry
        t.contexts, t.single_context_failed = facts["contexts"], facts["single_context_failed"]
        t.partition_iterations, t.utilization_lines = facts["partition_iterations"],len(facts["utilization_lines"])
        return ParsedCompile(data, facts)

class RecordCompile(Stage):
    name = "compile_record"
    telemetry_type = CmpRecordTelemetry

    def run(self, ctx: StageContext, data: ParsedCompile) -> CompileRecord:
        run, inp = data.run, data.run.inputs
        p, opt, root = inp.params, inp.optimize, ctx.settings.artifact_root
        files = {run.hef.path.name: run.hef.path, "compile.log": run.log}
        if run.compiled_har is not None:
            files[run.compiled_har.path.name] = run.compiled_har.path
        if (cl := inp.dfc_dir / "hailo_sdk.client.log").exists():
            files["hailo_sdk.client.log"] = cl
        if (cs := inp.dfc_dir / "compile_script.alls").exists():
            files["compile_script.alls"] = cs            
        facts = {n: file_fact(f) for n, f in files.items()}
        inputs = {
            "optimize_key": p.optimize_key,
            "har_sha256": inp.har.sha256,
            "hw_arch": p.hw_arch,
            "compiler_extra": list(p.compiler_extra),
            "dfc": inp.dfc_version,
        }
        if p.compiler_script:                       # absent when empty: default record keys unchanged
            inputs["compiler_script"] = list(p.compiler_script)        
        profile = ctx.profile
        record = CompileRecord(
            schema=COMPILE_RECORD_SCHEMA,
            record_key=sha256_json(inputs)[:16],
            contract_key=ctx.contract.key,
            tag=ctx.contract.tag,
            model_name=p.model_name,
            optimize_key=p.optimize_key,
            opt_level=opt["opt_level"],
            ratio_requested=opt["ratio_requested"],
            ratio_achieved=opt["ratio_achieved"],
            synthetic=opt["synthetic"],
            hw_arch=p.hw_arch,
            compiler_command=[Path(run.command[0]).name, *run.command[1:]],
            contexts=data.facts["contexts"],
            single_context_failed=data.facts["single_context_failed"],
            facts=data.facts,
            tail={"path": str(inp.tail.path.relative_to(root)), "sha256": inp.tail.sha256},
            inputs=inputs,
            timings_s={"compile": run.seconds},
            resources={**run.cpu, "scratch_left_bytes": run.scratch_left_bytes},
            tools={"hailo-dataflow-compiler": inp.dfc_version},
            files={n: {"sha256": f.sha256, "bytes": f.bytes} for n, f in facts.items()},
            created_on={
                "host": vars(ctx.host),
                "cpus": profile.cpus if profile else None,
                "bundle_id": os.environ.get("PIPEKIT_BUNDLE_ID"),
            },
        )
        dest = root / "compiled" / p.model_name / record.record_key
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / "compile.json"
        marker.unlink(missing_ok=True)
        for n, f in files.items():
            place(f, dest / n)
        tmp = dest / "compile.json.tmp"
        tmp.write_text(json.dumps(record.to_dict(), indent=2))
        os.replace(tmp, marker)
        write_outputs(ctx, dest)
        self.telemetry.record_key, self.telemetry.record_path = record.record_key, str(marker)
        return record            
            

