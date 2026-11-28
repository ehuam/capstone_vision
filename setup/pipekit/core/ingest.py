"""
ingest: bring a bundle's results back into ARTIFACT_ROOT, the work root and the main ledger.
For each results/<key>/ with DONE: SHA256SUMS check -> record dirs -> work dir -> ledger.
Installing hardlinks when results/ and the destination share a filesystem (VM 102), else copies.
"""
import json
import os
import shutil
import uuid
from pathlib import Path

from pipekit.core.bundle import verify_sha256sums
from pipekit.core.ledger import Ledger
from pipekit.core.logging_config import get_logger
from pipekit.models.contract import HostInfo, Status

logger = get_logger(None, __name__)


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _install_dir(src: Path, dst: Path) -> None:
    """
    dst ends up equal to src; an existing dst is replaced (same rule as a local re-run)
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".ingest-{dst.name}-{uuid.uuid4().hex[:6]}"
    shutil.copytree(src, tmp, copy_function=_link_or_copy)
    if dst.exists():
        logger.warning(f"[INGEST] replacing {dst}")
        old = dst.parent / f".replaced-{dst.name}-{uuid.uuid4().hex[:6]}"
        os.rename(dst, old)
        os.rename(tmp, dst)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.rename(tmp, dst)


def ingest(bundle: Path, results: Path, ledger: Ledger, artifact_root: Path, work_root: Path) -> dict[str, int]:
    meta = json.loads((bundle / "bundle.json").read_text())
    expected = {t["contract_key"]: t for t in meta["tasks"]}
    counts: dict[str, int] = {}
    seen: set[str] = set()

    def bump(k: str) -> None:
        counts[k] = counts.get(k, 0) + 1

    for d in sorted(p for p in results.iterdir() if p.is_dir()) if results.exists() else []:
        if d.name.endswith(".partial") or not (d / "DONE").exists():
            bump("incomplete")
            continue
        tr = json.loads((d / "task_result.json").read_text())
        key = tr["contract_key"]
        if tr["bundle_id"] != meta["bundle_id"] or key not in expected or tr["attempt"] != expected[key]["attempt"]:
            logger.warning(f"[INGEST] {d.name}: not a task of {meta['bundle_id']} (or wrong attempt); skipped")
            bump("foreign")
            continue
        if bad := verify_sha256sums(d):
            logger.error(f"[INGEST] {d.name}: {len(bad)} file(s) fail SHA256SUMS, e.g. {bad[:3]}; skipped")
            bump("corrupt")
            continue
        seen.add(key)
        def install(d=d, tr=tr, key=key) -> None:              # runs under the ledger lock, only if still owned
            for rel in tr.get("outputs", []):
                _install_dir(d/"data"/rel, artifact_root / rel)
            if (d / "work").exists():
                _install_dir(d/"work", work_root / key/ f"attempt-{tr['attempt']}")
        if tr["status"] == "ineligible":
            ok = ledger.release(key, tr["attempt"], before=install)
            logger.info(f"[INGEST] {tr['label']}: ineligible on {tr['host']['hostname']}: {tr['ineligible']}")
        else:
            ok = ledger.adopt(key, tr["attempt"], Status(tr["status"]), HostInfo(**tr["host"]),
                              tr["started_at"], tr["finished_at"], tr.get("failed_stage"), tr.get("error"),
                              before=install)
        if not ok:
            logger.warning(f"[INGEST] {tr['label']}: attempt {tr['attempt']} no longer owns the contract."
                           f"(reset, rebundled or already ingested); nothing installed")
        bump(tr["status"] if ok else "already_recorded")
    if missing := set(expected) - seen:
        counts["missing"] = len(missing)
        logger.info(f"[INGEST] {len(missing)} task(s) without a complete result yet; ingest again later")
    return counts