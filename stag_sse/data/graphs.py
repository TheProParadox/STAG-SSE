"""Per-window star graphs: centre plus up to K nearest covered neighbours, Gaussian centre edges, self-loops.

Saves ``graphs/<split>.npz``: center (M, T, C), neighbor (M, K, T, C), adj (M, K+1, K+1), meta (M, 4), neighbors (M, K).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger

EARTH_RADIUS_KM = 6371.0
log = get_logger("data.graphs")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def normalize_latlon(lat: float, lon: float) -> tuple[float, float]:
    """Coordinates centred on (39 S, 176 E) or (47.5 N, 123.5 W) and divided by 2 (units of 2 deg).

    Hikurangi headers store west-negative longitudes (about -182), converted to east-positive first.
    """
    if lat < 0:
        lon_e = lon + 360.0 if lon < 0 else lon
        return (lat + 39.0) / 2.0, (lon_e - 176.0) / 2.0
    return (lat - 47.5) / 2.0, (lon + 123.5) / 2.0


def neighbor_candidates(codes: np.ndarray, lats: np.ndarray, lons: np.ndarray,
                        radius_km: float, n_max: int) -> dict[str, list[tuple[str, float]]]:
    """Station -> up to ``n_max`` (code, distance_km) pairs within the radius, nearest first."""
    d = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
    out = {}
    for i, code in enumerate(codes):
        order = np.argsort(d[i], kind="stable")
        nb = [(codes[j], float(d[i, j])) for j in order if j != i and d[i, j] <= radius_km]
        out[code] = nb[:n_max]
    return out


class RegionIndex:
    """Fast lookup of the windows of each station in a region."""

    def __init__(self, windows: dict):
        self.rows: dict[str, np.ndarray] = {}
        self.starts: dict[str, np.ndarray] = {}
        self.ends: dict[str, np.ndarray] = {}
        station = windows["station"]
        t0, t1 = windows["dec_yr"][:, 0], windows["dec_yr"][:, -1]
        self.max_span = float(np.max(t1 - t0))
        order = np.lexsort((t0, station))
        codes, first = np.unique(station[order], return_index=True)
        bounds = list(first[1:]) + [len(order)]
        for code, a, b in zip(codes, first, bounds):
            rows = order[a:b]
            self.rows[str(code)] = rows
            self.starts[str(code)] = t0[rows]
            self.ends[str(code)] = t1[rows]

    def best_overlap(self, code: str, t0: float, t1: float) -> tuple[int | None, float]:
        """Row and overlap of ``code``'s window overlapping [t0, t1] most (ties: earliest)."""
        rows = self.rows.get(code)
        if rows is None:
            return None, 0.0
        starts = self.starts[code]
        lo = int(np.searchsorted(starts, t0 - self.max_span, side="left"))
        hi = int(np.searchsorted(starts, t1, side="right"))
        if hi <= lo:
            return None, 0.0
        ov = np.minimum(self.ends[code][lo:hi], t1) - np.maximum(starts[lo:hi], t0)
        k = int(np.argmax(ov))
        return (int(rows[lo + k]), float(ov[k])) if ov[k] > 0 else (None, 0.0)


def gaussian_adjacency(distances_km: list[float], k_max: int, sigma_km: float) -> np.ndarray:
    adj = np.eye(k_max + 1, dtype=np.float32)
    for j, d in enumerate(distances_km, start=1):
        w = float(np.exp(-(d * d) / (2.0 * sigma_km * sigma_km)))
        adj[0, j] = adj[j, 0] = w
    return adj


def winsorize(x: np.ndarray, n_sigma: float) -> np.ndarray:
    """Clip each channel of a (T, C) trace at mean +/- n_sigma * std of that channel."""
    mu = np.nanmean(x, axis=0, keepdims=True)
    sd = np.nanstd(x, axis=0, keepdims=True)
    return np.clip(x, mu - n_sigma * sd, mu + n_sigma * sd)


def build_split_graphs(windows: dict, split: dict, out_path: str | os.PathLike, *,
                       radius_km: float, k_max: int, candidate_multiplier: int,
                       min_coverage: float, sigma_km: float, center_clip_sigma: float) -> dict:
    """Graphs of one split; neighbours are interpolated onto the centre's times, the centre is winsorized."""
    index = RegionIndex(windows)
    rows = split["index"]
    station = windows["station"]
    dec_all, doy_all, disp_all = windows["dec_yr"], windows["doy"], windows["disp"]

    # Candidate neighbours come from the stations present in this split.
    codes, first = np.unique(station[rows], return_index=True)
    lat = windows["lat"][rows][first]
    lon = windows["lon"][rows][first]
    cands = neighbor_candidates(codes, lat, lon, radius_km, candidate_multiplier * k_max)

    m, t, c = len(rows), dec_all.shape[1], disp_all.shape[2]
    center = np.zeros((m, t, c), np.float32)
    neighbor = np.zeros((m, k_max, t, c), np.float32)
    adj = np.zeros((m, k_max + 1, k_max + 1), np.float32)
    meta = np.zeros((m, 4), np.float32)
    names = np.full((m, k_max), "", dtype="<U8")
    n_used = 0
    report_every = max(1, m // 10)
    for j, i in enumerate(rows):
        if j % report_every == 0:
            log.info("graph %s / %s", f"{j:,}", f"{m:,}")
        code = str(station[i])
        dec = dec_all[i]
        span = max(dec[-1] - dec[0], 1e-9)
        center[j] = winsorize(disp_all[i].astype(np.float64), center_clip_sigma)
        dists = []
        for nb, dist in cands[code]:
            if len(dists) == k_max:
                break
            r, ov = index.best_overlap(nb, dec[0], dec[-1])
            if r is None or ov / span < min_coverage:
                continue
            slot = len(dists)
            for ch in range(c):
                neighbor[j, slot, :, ch] = np.interp(dec, dec_all[r], disp_all[r, :, ch])
            names[j, slot] = nb
            dists.append(dist)
        adj[j] = gaussian_adjacency(dists, k_max, sigma_km)
        lat_n, lon_n = normalize_latlon(float(windows["lat"][i]), float(windows["lon"][i]))
        doy0 = doy_all[i, 0]
        meta[j] = (lat_n, lon_n, np.sin(2 * np.pi * doy0 / 365.25), np.cos(2 * np.pi * doy0 / 365.25))
        n_used += len(dists)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out = {"center": center, "neighbor": neighbor, "adj": adj, "meta": meta, "neighbors": names}
    np.savez(out_path, **out)
    log.info("%s graphs, %.2f of %d neighbour slots filled on average -> %s",
             f"{m:,}", n_used / max(m, 1), k_max, out_path)
    return out


def load_graphs(path: str | os.PathLike) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
