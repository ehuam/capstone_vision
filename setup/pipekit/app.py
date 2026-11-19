"""
Entry point for the pipekit module.
Importing a workflow registers stages and cli commands.
"""

from typing import Optional

def main(argv: Optional[list[str]] = None) -> int:
    from pipekit.core.cli import main as cli_main
    
    return cli_main(argv)