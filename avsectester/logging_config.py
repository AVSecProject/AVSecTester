"""Shared logging setup so every entry point streams ``avsectester`` logs the same way."""
from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def configure_logging() -> None:
    """Install one stderr handler on the ``avsectester`` logger (idempotent).

    Scoped to the ``avsectester`` logger so third-party libraries do not flood the output. The
    level follows the ``AVSECTESTER_LOG_LEVEL`` environment variable (default ``INFO``). Every
    entry point calls this -- the CLI ``run``/``evaluate`` commands and the standalone scripts --
    so preparation, execution, evaluation and visualization all log in one consistent format.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True
    level = getattr(logging, os.environ.get("AVSECTESTER_LOG_LEVEL", "INFO").upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[avsec %(asctime)s %(levelname)s] %(message)s", "%H:%M:%S"))
    package_logger = logging.getLogger("avsectester")
    package_logger.setLevel(level)
    package_logger.addHandler(handler)
