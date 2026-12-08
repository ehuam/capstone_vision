"""
Entry point for the pipekit module.
Importing a workflow registers stages and cli commands.
"""

from typing import Optional

# instantiate a logger that is passed on    
import importlib
import logging

from pipekit.core.logging_config import configure_logging

# importing a workflow registers its stages and cli commands
WORKFLOWS = (
    "pipekit.workflows.split.plan",
    "pipekit.workflows.calib.commands",
    "pipekit.workflows.optimize.plan",
    "pipekit.workflows.compile.plan",
    "pipekit.workflows.edgecheck.plan",
    "pipekit.workflows.bench.plan",
    "pipekit.workflows.video.plan",
    "pipekit.core.bundle_cli",
    "pipekit.catalog.commands",          # catalog-build (duckdb imported only when it runs)
)


def main(
        argv: Optional[list[str]] = None,
        logger: logging.Logger | None = None,
) -> int:
    configure_logging()
    if logger is None:
        logger = logging.getLogger(__name__)
    
    for mod in WORKFLOWS:           # e.g. split needs onnx; the dfc container may not have it
        try: 
            importlib.import_module(mod)
        except ImportError as e:
            logger.warning(f"workflow {mod} not loaded: {e}")
    
    from pipekit.core.cli import main as cli_main
    return cli_main(argv)
