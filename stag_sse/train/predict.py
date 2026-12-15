"""Inference per region and split -> ``predictions/<region>_<split>_per_window.csv``.

Columns: station_code, window_start, window_end, Start_preds, End_preds (decimal years), Output_prob, label.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.dataset import GraphDataset, load_inputs
from ..data.normalization import load_scales
from ..model import STAGSSE, ModelConfig, SSEDetector
from ..logging_utils import get_logger
from .common import autocast, resolve_device, scales_path, wrap_parallel

log = get_logger("train.predict")


def load_detector(run_dir, device) -> SSEDetector:
    """Fine-tuned detector from ``best_model.pth`` and ``best_config.json`` (written by finetune)."""
    with open(run_dir / "best_config.json") as fh:
        saved = json.load(fh)
    model = SSEDetector(STAGSSE(ModelConfig(**saved["ModelConfig"])), saved["head_dropout"])
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict_windows(model, d: dict, device, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities (M,) and relative boundaries (M, 2) for prepared inputs."""
    use_amp = device.type == "cuda"
    loader = DataLoader(GraphDataset(d, with_targets=False), batch_size=batch_size, shuffle=False)
    probs, regs = [], []
    for disp, vel, adj, meta in loader:
        with autocast(use_amp):
            p, r = model(disp.to(device), vel.to(device), adj.to(device), meta.to(device))
        probs.append(p.float().cpu().numpy())
        regs.append(r.float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(regs)


def run_predict(cfg: Config, splits=("train", "valid", "test")) -> None:
    device, n_gpu = resolve_device()
    model = wrap_parallel(load_detector(cfg.run_dir, device), n_gpu)
    log.info("loaded %s on %s x%d", cfg.run_dir / "best_model.pth", device.type, n_gpu)
    scales = load_scales(scales_path(cfg))
    out = cfg.run_dir / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    for region in cfg.regions:
        for split in splits:
            d = load_inputs(cfg, [region], split, scales)
            prob, rel = predict_windows(model, d, device, batch_size=128 * n_gpu)
            t = d["table"]
            dur = (t.window_end - t.window_start).to_numpy()
            t = t.assign(Output_prob=prob,
                         Start_preds=t.window_start.to_numpy() + rel[:, 0] * dur,
                         End_preds=t.window_start.to_numpy() + rel[:, 1] * dur)
            cols = ["station_code", "window_start", "window_end", "Start_preds", "End_preds",
                    "Output_prob", "label"]
            path = out / f"{region}_{split}_per_window.csv"
            t[cols].to_csv(path, index=False)
            log.info("%-8s %-5s: %8s windows | mean P(SSE) %.3f | label rate %.3f -> %s", region, split,
                     f"{len(t):,}", prob.mean(), t.label.mean(), path)
