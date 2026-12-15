"""Sliding windows of ``n_days`` samples per station, median-removed, saved as ``windows.npz``.

Arrays: station (W,), lat/lon (W,), dec_yr (W, T), doy (W, T), disp (W, T, C) in mm.
"""
from __future__ import annotations

import glob
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger
from .gnss import read_station, read_station_list, station_code

DAYS_PER_YEAR = 365.25
log = get_logger("data.windows")


def is_near_continuous(dec_yr: np.ndarray, max_gap_days: float) -> bool:
    """True if no hole exceeds ``max_gap_days`` missing days (0.5 day jitter tolerated)."""
    if len(dec_yr) < 2:
        return True
    steps = np.diff(np.sort(dec_yr)) * DAYS_PER_YEAR
    return bool(np.all(steps <= 1.5 + max_gap_days))


def station_windows(path: str, components: list[str], n_days: int, stride_days: int,
                    max_gap_days: float, start_year: float, end_year: float) -> dict | None:
    """Cut all valid windows of one station; returns arrays for ``windows.npz`` or None."""
    rec = read_station(path)
    df = rec.data[(rec.data.DecYr >= start_year) & (rec.data.DecYr <= end_year)].reset_index(drop=True)
    t = df.DecYr.to_numpy(np.float64)
    doy = df.DayOfYr.to_numpy(np.float64)
    x = df[components].to_numpy(np.float64)

    dec, days, disp = [], [], []
    for i0 in range(0, len(df) - n_days + 1, stride_days):
        sl = slice(i0, i0 + n_days)
        if not is_near_continuous(t[sl], max_gap_days):
            continue
        w = x[sl]
        dec.append(t[sl])
        days.append(doy[sl])
        disp.append(w - np.median(w, axis=0, keepdims=True))
    if not dec:
        return None
    n = len(dec)
    return {
        "station": np.full(n, rec.code, dtype="<U8"),
        "lat": np.full(n, rec.lat),
        "lon": np.full(n, rec.lon),
        "dec_yr": np.stack(dec),
        "doy": np.stack(days),
        "disp": np.stack(disp).astype(np.float32),
    }


def concat_windows(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def build_region_windows(gnss_dir: str | os.PathLike, stations_file: str | os.PathLike,
                         out_path: str | os.PathLike, *, components: list[str], n_days: int,
                         stride_days: int, max_gap_days: float, start_year: float,
                         end_year: float, n_workers: int = 8) -> dict:
    """Windows of every listed station, ordered by station then time; saved to ``out_path``."""
    keep = set(read_station_list(stations_file))
    files = sorted(f for f in glob.glob(os.path.join(str(gnss_dir), "*.neu.Z"))
                   if station_code(f) in keep)
    if not files:
        raise FileNotFoundError(f"no listed stations found in {gnss_dir}")
    missing = keep - {station_code(f) for f in files}
    log.info("%d of %d listed stations have a record in %s", len(files), len(keep), gnss_dir)
    if missing:
        log.warning("%d listed stations have no record: %s", len(missing), " ".join(sorted(missing)))
    args = [(f, components, n_days, stride_days, max_gap_days, start_year, end_year) for f in files]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = [p for p in ex.map(_station_windows_star, args) if p is not None]
    out = concat_windows(parts)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    log.info("%d stations with valid windows -> %s windows of %d days -> %s",
             len(parts), f"{len(out['station']):,}", n_days, out_path)
    return out


def _station_windows_star(args):
    return station_windows(*args)


def load_windows(path: str | os.PathLike) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
