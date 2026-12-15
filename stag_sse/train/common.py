"""Shared training utilities: devices, mixed precision, seeding, model construction, I/O."""
from __future__ import annotations

import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import Config
from ..data.dataset import load_inputs
from ..data.normalization import load_scales, save_scales
from ..logging_utils import get_logger
from ..model import ModelConfig

log = get_logger("train")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device() -> tuple[torch.device, int]:
    """CUDA if available; returns the device and the number of GPUs used by DataParallel."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.device_count()
    return torch.device("cpu"), 1


def wrap_parallel(model: nn.Module, n_gpu: int) -> nn.Module:
    return nn.DataParallel(model) if n_gpu > 1 else model


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def autocast(enabled: bool):
    return torch.autocast("cuda", dtype=torch.float16) if enabled else nullcontext()


def grad_scaler(enabled: bool):
    """fp16 loss scaler (``torch.amp.GradScaler`` exists from PyTorch 2.3 on)."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def model_config(cfg: Config, window_days: int, n_nodes: int, dropout: float,
                 grad_checkpoint: bool) -> ModelConfig:
    m = cfg.model
    return ModelConfig(window_days=window_days, n_nodes=n_nodes,
                       n_components=len(cfg.windows.components),
                       conv_channels=list(m.conv_channels), conv_kernels=list(m.conv_kernels),
                       conv_strides=list(m.conv_strides), hidden=m.hidden, n_layers=m.n_layers,
                       n_heads=m.n_heads, ffn_mult=m.ffn_mult, dropout=dropout,
                       layerscale_init=m.layerscale_init, edge_bias_init=m.edge_bias_init,
                       grad_checkpoint=grad_checkpoint)


def scales_path(cfg: Config) -> Path:
    return cfg.run_dir / "norm_scales.npz"


def _scales_key(cfg: Config) -> dict:
    """Settings the normalization scales depend on; stored next to them and checked on reuse."""
    return {"regions": sorted(cfg.regions), "preprocessing": dict(cfg.preprocessing)}


def training_inputs(cfg: Config, split: str) -> dict:
    """Joint inputs of a split; scales are estimated once on the training split and saved."""
    regions = list(cfg.regions)
    path = scales_path(cfg)
    key_path = path.with_suffix(".json")
    log.info("loading %s inputs for regions %s", split, ", ".join(regions))
    if path.exists():
        if key_path.exists() and json.loads(key_path.read_text()) != _scales_key(cfg):
            raise ValueError(f"{path} was computed with other regions/preprocessing; delete it or use a new run_dir")
        d = load_inputs(cfg, regions, split, load_scales(path))
        log.info("%s: %s graphs, %s positive, scales from %s", split, f"{len(d['label']):,}",
                 f"{int(d['label'].sum()):,}", path)
        return d
    if split != "train":
        raise FileNotFoundError(f"{path} missing: load the training split first")
    d = load_inputs(cfg, regions, "train", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_scales(path, d["scales"])
    write_json(key_path, _scales_key(cfg))
    log.info("normalization scales per channel: displacement %s mm, velocity %s mm/day -> %s",
             np.round(d["scales"]["disp_scale"].ravel(), 4), np.round(d["scales"]["vel_scale"].ravel(), 4), path)
    return d


def write_json(path: str | os.PathLike, obj: dict) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
