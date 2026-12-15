"""Station-level metrics: greedy one-to-one IoU matching of detections to labels per station.

Labels are split by start time and counted only if a window of that split covers them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .station import half_coverage, load_per_window, smooth_probabilities, tune_threshold, window_truth


def load_labels(path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    labels["site"] = labels.site.astype(str).str.lower().str.strip()
    return labels


def covered(w: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    by = {s: g[["window_start", "window_end"]].to_numpy(float) for s, g in w.groupby("station_code")}
    return np.array([s in by and bool(((by[s][:, 0] < b) & (by[s][:, 1] > a)).any())
                     for s, a, b in zip(labels.site, labels.start_time, labels.end_time)], dtype=bool)


def match(det: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Greedy one-to-one matching per station; returns IoU and boundary errors (days)."""
    rows = []
    for st in sorted(set(det.station_code) & set(labels.site)):
        p = det[det.station_code == st].reset_index(drop=True)
        lab = labels[labels.site == st].reset_index(drop=True)
        cand = []
        for i, a in p.iterrows():
            for j, b in lab.iterrows():
                ov = min(a.End_preds, b.end_time) - max(a.Start_preds, b.start_time)
                if ov > 0:
                    union = max(a.End_preds, b.end_time) - min(a.Start_preds, b.start_time)
                    cand.append((ov / union, i, j))
        used_p, used_l = set(), set()
        for v, i, j in sorted(cand, reverse=True):
            if i in used_p or j in used_l:
                continue
            used_p.add(i)
            used_l.add(j)
            rows.append({"station_code": st, "iou": v,
                         "start_err_d": (p.Start_preds[i] - lab.start_time[j]) * 365.25,
                         "end_err_d": (p.End_preds[i] - lab.end_time[j]) * 365.25})
    return pd.DataFrame(rows, columns=["station_code", "iou", "start_err_d", "end_err_d"])


def split_metrics(det: pd.DataFrame, labels: pd.DataFrame, iou_thresholds) -> dict:
    m = match(det, labels)
    n_det, n_lab = len(det), len(labels)
    precision = len(m) / n_det if n_det else 0.0
    recall = len(m) / n_lab if n_lab else 0.0
    r = {"labels": n_lab, "detections": n_det, "matched": len(m), "precision": precision,
         "recall": recall,
         "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    for t in iou_thresholds:
        r[f"F1_IoU{t}"] = 2 * int((m.iou >= t).sum()) / (n_det + n_lab) if n_det + n_lab else 0.0
    r["mean_IoU_matched"] = m.iou.mean()
    r["median_start_err_d"] = m.start_err_d.median()
    r["median_end_err_d"] = m.end_err_d.median()
    return r


def evaluate_region(per_window_paths: dict[str, str], labels_path, eval_splits: dict,
                    smooth_windows: int, iou_thresholds, threshold: float | None = None):
    """(metrics table, threshold, detections by split); the threshold is fitted on ``valid`` if None."""
    labels_all = load_labels(labels_path)
    win = {s: smooth_probabilities(load_per_window(p), smooth_windows) for s, p in per_window_paths.items()}
    if threshold is None:
        lo, hi = eval_splits["valid"]
        lval = labels_all[(labels_all.start_time >= lo) & (labels_all.start_time < hi)]
        threshold, _ = tune_threshold(win["valid"].Output_prob.to_numpy(float),
                                      window_truth(win["valid"], lval))
    rows, detections = [], {}
    for split, (lo, hi) in eval_splits.items():
        if split not in win:
            continue
        det = half_coverage(win[split], threshold)
        lab = labels_all[(labels_all.start_time >= lo) & (labels_all.start_time < hi)]
        lab = lab[covered(win[split], lab)]
        rows.append({"split": split, **split_metrics(det, lab, iou_thresholds)})
        detections[split] = det
    return pd.DataFrame(rows), threshold, detections
