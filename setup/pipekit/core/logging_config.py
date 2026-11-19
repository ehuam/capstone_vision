"""
Sets up a global logger for the application.
Passed through main.
Can be overridden by workflows to set up a different logger.
"""

import logging
import sys

_LOG_FORMAT =(
    "%(asctime)s %(levelname)-8s "
    "%(name)s %(filename)s:%(lineno)d %(funcName)s - %(message)s"
)

def configure_logging(level: int = logging.INFO) -> None:
    """
    Set a global logger. prevent identical handlers from being added from calling functions
    """
    root = logging.getLogger()
    
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(handler)
        
    root.setLevel(level)
    
def get_logger(logger: logging.Logger | None, module_name: str) -> logging.Logger:
    """
    return a logger for the calling module, or the global logger if none is provided
    """
    return logger if logger is not None else logging.getLogger(module_name)
    
    
    