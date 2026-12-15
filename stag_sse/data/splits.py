"""Chronological split by window centre (with ``gap_years`` buffers), labels and boundary targets.

Saves ``<split>.npz``: index, label, boundary (relative start/end, -1 for negatives), window_start, window_end.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger

SPLITS = ("train", "valid", "test")
log = get_logger("data.splits")


def load_catalog(path: str | os.PathLike) -> dict[str, np.ndarray]:
    """Station -> (n_events, 2) array of [start, end] decimal years."""
    cat = pd.read_csv(path)
    cat["site"] = cat["site"].astype(str).str.strip().str.lower()
    s = cat["start_time"].astype(float).to_numpy()
    e = cat["end_time"].astype(float).to_numpy()
    cat["start_time"], cat["end_time"] = np.minimum(s, e), np.maximum(s, e)
    return {site: g[["start_time", "end_time"]].to_numpy(float) for site, g in cat.groupby("site")}


def window_targets(station: str, w0: float, w1: float,
                   catalog: dict[str, np.ndarray]) -> tuple[float, tuple[float, float]]:
    """Label and relative (start, end) of the most-overlapping catalog interval, clipped to [0, 1]."""
    events = catalog.get(station)
    if events is None:
        return 0.0, (-1.0, -1.0)
    overlap = np.minimum(events[:, 1], w1) - np.maximum(events[:, 0], w0)
    hits = (events[:, 0] < w1) & (events[:, 1] > w0)
    if not hits.any():
        return 0.0, (-1.0, -1.0)
    dur = w1 - w0
    best, best_ov = None, 0.0
    for k in np.flatnonzero(hits):
        rs = float(np.clip((events[k, 0] - w0) / dur, 0.0, 1.0))
        re = float(np.clip((events[k, 1] - w0) / dur, 0.0, 1.0))
        if re - rs < 1e-6:
            continue
        if overlap[k] > best_ov:
            best, best_ov = (rs, re), overlap[k]
    # Overlaps below numerical precision keep the label but target the whole window.
    return 1.0, best if best is not None else (0.0, 1.0)


def build_splits(windows: dict, catalog_path: str | os.PathLike, out_dir: str | os.PathLike, *,
                 start_year: float, end_year: float, train_end_year: float,
                 valid_start_year: float, valid_end_year: float, test_start_year: float,
                 gap_years: float) -> dict[str, dict]:
    catalog = load_catalog(catalog_path)
    t0 = windows["dec_yr"][:, 0]
    t1 = windows["dec_yr"][:, -1]
    inside = (t0 >= start_year) & (t1 <= end_year)
    center = 0.5 * (t0 + t1)
    g = float(gap_years)
    masks = {
        "train": inside & (center <= train_end_year - g),
        "valid": inside & (center >= valid_start_year + g) & (center <= valid_end_year - g),
        "test": inside & (center >= test_start_year + g),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for split, mask in masks.items():
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            raise ValueError(f"split '{split}' is empty; check the split years against the data span")
        labels = np.zeros(len(idx), np.float32)
        bounds = np.full((len(idx), 2), -1.0, np.float32)
        for j, i in enumerate(idx):
            labels[j], bounds[j] = window_targets(str(windows["station"][i]), t0[i], t1[i], catalog)
        result[split] = {"index": idx, "label": labels, "boundary": bounds,
                         "window_start": t0[idx], "window_end": t1[idx]}
        np.savez(out_dir / f"{split}.npz", **result[split])
        log.info("%-5s: %8s windows, %7s positive (%.1f%%), %.3f-%.3f", split, f"{len(idx):,}",
                 f"{int(labels.sum()):,}", 100 * labels.mean(), t0[idx].min(), t1[idx].max())
    return result


def load_split(path: str | os.PathLike) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
