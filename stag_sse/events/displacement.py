"""Static offsets: inverse-variance weighted mean after the event minus before it.

Windows are [t0 - b - w, t0 - b] and [t1 + b, t1 + b + w]; w and b depend on event duration (``tiers``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25


def window_params(t0: float, t1: float, tiers) -> tuple[float, float]:
    """(window_days, buffer_days) for an event of duration (t1 - t0)."""
    duration = max((t1 - t0) * DAYS_PER_YEAR, 1.0)
    for max_days, win, buf in tiers:
        if duration < float(max_days):
            return float(win), float(buf)
    raise ValueError("duration tiers must end with an infinite upper bound")


def weighted_mean(values: np.ndarray, sigmas: np.ndarray) -> tuple[float, float]:
    w = 1.0 / sigmas ** 2
    return float(np.sum(w * values) / np.sum(w)), float(1.0 / np.sqrt(np.sum(w)))


def static_offset(series: pd.DataFrame, t0: float, t1: float, tiers, min_epochs: int) -> dict | None:
    """E, N, U offsets (mm) and 1-sigma uncertainties for one station and interval."""
    win, buf = window_params(t0, t1, tiers)
    win_y, buf_y = win / DAYS_PER_YEAR, buf / DAYS_PER_YEAR
    t = series.DecYr.to_numpy()
    pre = (t >= t0 - buf_y - win_y) & (t <= t0 - buf_y)
    post = (t >= t1 + buf_y) & (t <= t1 + buf_y + win_y)
    if pre.sum() < min_epochs or post.sum() < min_epochs:
        return None
    out = {"window_days": win, "buffer_days": buf}
    for comp in ("E", "N", "U"):
        v = series[comp].to_numpy(float)
        s = series[f"{comp}_sig"].to_numpy(float)
        m0, s0 = weighted_mean(v[pre], s[pre])
        m1, s1 = weighted_mean(v[post], s[post])
        out[f"d{comp}"] = m1 - m0
        out[f"sig_{comp}"] = float(np.hypot(s0, s1))
    return out
