"""
CLI module for the pipekit.
Command = one CLI subcommand.
Workflows add commands by subclassing.
main() is the entry point and imports this module to register commands.
"""

import argparse
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Optional


