"""
Entry point for the pipekit module.
Importing a workflow registers stages and cli commands.
"""

from typing import Optional

# instantiate a logger that is passed on    
import logging
from pipekit.core.logging_config import configure_logging

def main(
        argv: Optional[list[str]] = None,
        logger: logging.Logger | None = None,
) -> int:
    configure_logging()
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Register workflows here
    import pipekit.workflows.split.plan # registers split-plan
    
    from pipekit.core.cli import main as cli_main
    return cli_main(argv)