"""Configure the framework logger for command-line progress messages."""
from __future__ import annotations

import logging
import os
import sys

_HANDLER_MARKER = "_avsectester_command_handler"


class _CurrentStderrHandler(logging.StreamHandler):
    """Write to the stderr active when each record is emitted."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def configure_logging() -> None:
    """Configure one stderr handler from ``AVSECTESTER_LOG_LEVEL``."""
    level = getattr(logging, os.environ.get("AVSECTESTER_LOG_LEVEL", "INFO").upper(), logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO
    package_logger = logging.getLogger("avsectester")
    package_logger.setLevel(level)
    package_logger.propagate = False
    if any(getattr(handler, _HANDLER_MARKER, False) for handler in package_logger.handlers):
        return
    handler = _CurrentStderrHandler()
    handler.setFormatter(logging.Formatter("[avsec %(asctime)s %(levelname)s] %(message)s", "%H:%M:%S"))
    setattr(handler, _HANDLER_MARKER, True)
    package_logger.addHandler(handler)


__all__ = ["configure_logging"]
