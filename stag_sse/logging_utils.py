"""Logging to the terminal and to ``<log_dir>/<stage>_<timestamp>.log``."""
from __future__ import annotations

import logging
import platform
import sys
import time
from pathlib import Path

FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"stag_sse.{name}")


def setup_logging(log_dir: Path | None = None, stage: str = "run", level: int = logging.INFO) -> Path | None:
    """Configure the ``stag_sse`` logger; returns the log file path (or None)."""
    root = logging.getLogger("stag_sse")
    root.setLevel(level)
    root.handlers.clear()
    root.propagate = False
    fmt = logging.Formatter(FORMAT, DATEFMT)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    log_file = None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{stage}_{time.strftime('%Y%m%d-%H%M%S')}.log"
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    return log_file


def log_environment(log: logging.Logger) -> None:
    """Record software versions and hardware for reproducibility."""
    import numpy
    import pandas
    import torch

    log.info("python %s | numpy %s | pandas %s | torch %s", platform.python_version(),
             numpy.__version__, pandas.__version__, torch.__version__)
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        log.info("CUDA %s | %d GPU(s): %s", torch.version.cuda, len(names), ", ".join(names))
    else:
        log.info("CUDA not available, running on CPU")


class Timer:
    """Context manager that logs the wall time of a block."""

    def __init__(self, log: logging.Logger, label: str):
        self.log, self.label = log, label

    def __enter__(self):
        self.t0 = time.time()
        self.log.info("%s: started", self.label)
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        h, rem = divmod(int(dt), 3600)
        self.log.info("%s: finished in %d:%02d:%02d", self.label, h, rem // 60, rem % 60)
        return False
