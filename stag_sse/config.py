"""Experiment configuration: one YAML file with every path and hyperparameter.

Relative paths resolve against ``root`` if set, else the repository root (the parent of the YAML's directory).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Nested dictionary with attribute access and repository-relative path resolution."""

    def __init__(self, data: dict, root: Path):
        super().__init__({k: Config(v, root) if isinstance(v, dict) else v for k, v in data.items()})
        self._root = root

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def path(self, value: str | os.PathLike) -> Path:
        """Absolute path for a value from the config (absolute paths are returned unchanged)."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self._root / p).resolve()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def work_dir(self) -> Path:
        return self.path(self["work_dir"])

    @property
    def run_dir(self) -> Path:
        return self.path(self["run_dir"])

    def region_dir(self, region: str) -> Path:
        """Directory holding the windows, splits and graphs of one region."""
        return self.work_dir / region


def load_config(path: str | os.PathLike) -> Config:
    path = Path(path).resolve()
    with open(path) as fh:
        data = yaml.safe_load(fh)
    root = data.pop("root", None)
    return Config(data, root=Path(root) if root else path.parent.parent)
