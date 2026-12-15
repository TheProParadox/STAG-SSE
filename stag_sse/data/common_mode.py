"""Regional common mode: daily median of all window samples in a region (overlapping windows included).

Subtracting it attenuates network-wide signals; SSEs spanning much of the network may be partly removed.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def compute_common_mode(windows: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns ``(dec_yr, cm)`` with ``cm`` of shape (n_times, C), sorted by time."""
    t = windows["dec_yr"].reshape(-1)
    x = windows["disp"].reshape(len(t), -1)
    df = pd.DataFrame(x, columns=[f"c{i}" for i in range(x.shape[1])])
    df["t"] = t
    med = df.groupby("t", sort=True).median()
    return med.index.to_numpy(np.float64), med.to_numpy(np.float32)


def save_common_mode(path: str | os.PathLike, dec_yr: np.ndarray, cm: np.ndarray) -> None:
    np.savez(path, dec_yr=dec_yr, cm=cm)


def load_common_mode(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return z["dec_yr"], z["cm"]


def common_mode_on_grid(dec_grid: np.ndarray, cm_dec: np.ndarray, cm: np.ndarray) -> np.ndarray:
    """Common mode linearly interpolated at ``dec_grid`` (M, T) -> (M, T, C)."""
    flat = dec_grid.reshape(-1)
    out = np.stack([np.interp(flat, cm_dec, cm[:, c]) for c in range(cm.shape[1])], axis=-1)
    return out.reshape(*dec_grid.shape, cm.shape[1]).astype(np.float32)
