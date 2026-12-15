"""Dual streams d = asinh((x - med x) / s_d), v = asinh((dx - med dx) / s_v) with global (not per-window) scales.

s_d, s_v are per-channel robust scales of the joint training split, frozen for all other splits.
"""
from __future__ import annotations

import os

import numpy as np

_EPS = 1e-6


def robust_scale(x: np.ndarray) -> np.ndarray:
    """Per-channel 1.4826 * median(|x|) over all traces and samples of (M, T, C) -> (1, 1, C)."""
    mad = 1.4826 * np.median(np.abs(x), axis=(0, 1), keepdims=True)
    return np.where(mad < _EPS, 1.0, mad).astype(np.float32)


def _center(x: np.ndarray) -> np.ndarray:
    return x - np.median(x, axis=1, keepdims=True)


def dual_streams(nodes: np.ndarray, scales: dict | None = None):
    """(M, N, T, C) node traces -> displacement and velocity streams and the scales used."""
    m, n, t, c = nodes.shape
    flat = nodes.reshape(m * n, t, c)
    d = _center(flat)
    vel = np.zeros_like(flat)
    vel[:, 1:] = np.diff(flat, axis=1)
    v = _center(vel)
    if scales is None:
        scales = {"disp_scale": robust_scale(d), "vel_scale": robust_scale(v)}
    disp = np.arcsinh(d / scales["disp_scale"]).astype(np.float32).reshape(m, n, t, c)
    velo = np.arcsinh(v / scales["vel_scale"]).astype(np.float32).reshape(m, n, t, c)
    return disp, velo, scales


def save_scales(path: str | os.PathLike, scales: dict) -> None:
    np.savez(path, disp_scale=scales["disp_scale"], vel_scale=scales["vel_scale"])


def load_scales(path: str | os.PathLike) -> dict:
    with np.load(path) as z:
        return {"disp_scale": z["disp_scale"], "vel_scale": z["vel_scale"]}
