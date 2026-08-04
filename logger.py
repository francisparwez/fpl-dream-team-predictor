"""
Shared logging setup for the fpl_predictor pipeline.

The original notebook communicated everything via bare `print(...)`
statements and implicit cell output (e.g. `training_data.head()` as the
last line of a cell). That's fine in a notebook, but gives a production
caller no way to control verbosity, ship logs to a file, or distinguish
"informational" output from a warning about e.g. a missing raw-data file.

`get_logger` returns a standard-library `logging.Logger` configured once
per name; every class in this package calls it as
`logger = get_logger(__name__)` at module scope rather than sprinkling
`print()` through business logic.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    Return a configured logger for `name`.

    Safe to call multiple times with the same `name` (e.g. once per
    import of a module): handlers are only attached the first time, so
    repeated calls never produce duplicate log lines.

    Parameters
    ----------
    name: usually `__name__` of the calling module.
    level: standard logging level name ("DEBUG", "INFO", "WARNING", ...).
    log_file: optional path to also mirror log output to a file. Parent
        directories are created automatically if they don't exist.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level.upper())
    formatter = logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
