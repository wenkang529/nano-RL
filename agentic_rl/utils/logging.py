"""Thin logging wrapper: one format, one place to print device info."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DEFAULT_NAME = "agentic_rl"


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger(_DEFAULT_NAME)
    root.setLevel(level.upper())
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
    root.addHandler(handler)
    root.propagate = False


def get_logger(name: str | None = None) -> logging.Logger:
    if name is None or name == _DEFAULT_NAME:
        return logging.getLogger(_DEFAULT_NAME)
    return logging.getLogger(f"{_DEFAULT_NAME}.{name}")


def log_device_info(logger: logging.Logger | None = None) -> None:
    """Print versions and GPU memory. This is the first thing that ever breaks."""
    import torch

    logger = logger or get_logger()
    logger.info("python %s", sys.version.split()[0])
    logger.info("torch %s | cuda %s | cuda available: %s", torch.__version__, torch.version.cuda, torch.cuda.is_available())
    if not torch.cuda.is_available():
        logger.warning("No CUDA device found; the model will run on CPU and be very slow.")
        return
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        logger.info(
            "gpu %d: %s | %.1f GB total | %.1f GB free",
            i,
            props.name,
            total / 2**30,
            free / 2**30,
        )
