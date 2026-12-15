"""Station detections: trailing mean over consecutive windows, validation threshold, half-coverage merging.

Overlapping kept intervals form a group; the detection is the time covered by at least half of them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_per_window(path) -> pd.DataFrame:
    w = pd.read_csv(path)
    w["station_code"] = w.station_code.astype(str).str.lower().str.strip()
    return w.sort_values(["station_code", "window_start"]).reset_index(drop=True)


def smooth_probabilities(w: pd.DataFrame, n_windows: int) -> pd.DataFrame:
    """Add ``smoothed_prob``, the trailing mean of the last ``n`` windows of a station (time gaps ignored).

    ``w`` must be sorted by station and window start.
    """
    w = w.copy()
    w["smoothed_prob"] = w.groupby("station_code").Output_prob.transform(
        lambda x: x.rolling(n_windows, min_periods=1).mean())
    return w


def window_truth(w: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    """True where any label of the window's station overlaps [window_start, window_end]."""
    by = {s: g[["start_time", "end_time"]].to_numpy(float) for s, g in labels.groupby("site")}
    y = np.zeros(len(w), bool)
    for i, (s, a, b) in enumerate(zip(w.station_code, w.window_start, w.window_end)):
        iv = by.get(s)
        if iv is not None:
            y[i] = bool(((iv[:, 0] < b) & (iv[:, 1] > a)).any())
    return y


def tune_threshold(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(threshold, F1) maximizing window F1 for ``score >= threshold``; ties stay together."""
    o = np.argsort(-score, kind="stable")
    s, yy = score[o], y[o]
    tp = np.cumsum(yy)
    n_pred = np.arange(1, len(s) + 1)
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    f1 = 2 * tp / (n_pred + y.sum())
    k = int(np.argmax(np.where(last_of_tie, f1, -1)))
    return float(s[k]), float(f1[k])


def half_coverage(w: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Station detections (station_code, Start_preds, End_preds) from smoothed windows."""
    rows = []
    for sta, ws in w[w.smoothed_prob >= threshold].groupby("station_code"):
        k = ws.sort_values("Start_preds")
        s, e = k.Start_preds.to_numpy(float), k.End_preds.to_numpy(float)
        groups, i0, end = [], 0, e[0]
        for i in range(1, len(k) + 1):
            if i == len(k) or s[i] > end:
                groups.append(k.iloc[i0:i])
                if i < len(k):
                    i0, end = i, e[i]
            else:
                end = max(end, e[i])
        for g in groups:
            need = len(g) / 2
            # Sweep over interval endpoints; at equal times, starts are processed before ends.
            sweep = sorted([(t, 1) for t in g.Start_preds] + [(t, -1) for t in g.End_preds],
                           key=lambda x: (x[0], -x[1]))
            count, t_on = 0, None
            for t, d in sweep:
                count += d
                if t_on is None and count >= need:
                    t_on = t
                elif t_on is not None and count < need:
                    if t > t_on:
                        rows.append({"station_code": sta, "Start_preds": t_on, "End_preds": t})
                    t_on = None
    return pd.DataFrame(rows, columns=["station_code", "Start_preds", "End_preds"])
