"""Regional events: seaward-azimuth filter, then chronological spatial association of detections.

An event is confirmed once ``min_confirm`` stations are active at the same time; others are dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25
EARTH_RADIUS_KM = 6371.0


def detection_geometry(det: pd.DataFrame, series: dict[str, pd.DataFrame],
                       coords: pd.DataFrame, ref_azimuth: float, tolerance_deg: float,
                       edge_days: float) -> pd.DataFrame:
    """Add projected x/y (km), edge-to-edge offset azimuth and ``azimuth_ok`` to detections.

    Detections whose azimuth cannot be measured (no series, < 3 samples at an edge, zero offset) are kept.
    """
    c = coords.copy()
    c["lon"] = c["lon"] % 360.0
    lat0, lon0 = np.radians(c.lat.mean()), np.radians(c.lon.mean())
    det = det.join(c, on="station_code")
    det["x"] = EARTH_RADIUS_KM * np.cos(lat0) * (np.radians(det.lon) - lon0)
    det["y"] = EARTH_RADIUS_KM * (np.radians(det.lat) - lat0)

    edge = edge_days / DAYS_PER_YEAR
    az = np.full(len(det), np.nan)
    for i, r in enumerate(det.itertuples()):
        g = series.get(r.station_code)
        if g is None:
            continue
        t = g.DecYr.to_numpy()
        a = (t >= r.start) & (t <= r.start + edge)
        b = (t >= r.end - edge) & (t <= r.end)
        if a.sum() < 3 or b.sum() < 3:
            continue
        dn = np.median(g.N.to_numpy()[b]) - np.median(g.N.to_numpy()[a])
        de = np.median(g.E.to_numpy()[b]) - np.median(g.E.to_numpy()[a])
        if dn == 0 and de == 0:
            continue
        az[i] = np.degrees(np.arctan2(de, dn)) % 360.0
    det["azimuth"] = az
    diff = np.abs((det.azimuth - ref_azimuth + 180.0) % 360.0 - 180.0)
    det["azimuth_ok"] = det.azimuth.isna() | (diff <= tolerance_deg)
    return det


def _segment_distance(p, a, b) -> float:
    ab = b - a
    t = 0.0 if not ab.any() else np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Counter-clockwise hull vertices (Andrew's monotone chain)."""
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def distance_to_hull(p: np.ndarray, pts: np.ndarray) -> float:
    """Distance from point p to the convex hull of pts (0 inside)."""
    h = convex_hull(pts)
    if len(h) == 1:
        return float(np.linalg.norm(p - h[0]))
    if len(h) == 2:
        return _segment_distance(p, h[0], h[1])
    n = len(h)
    inside = all((h[(i + 1) % n][0] - h[i][0]) * (p[1] - h[i][1])
                 - (h[(i + 1) % n][1] - h[i][1]) * (p[0] - h[i][0]) >= 0 for i in range(n))
    if inside:
        return 0.0
    return min(_segment_distance(p, h[i], h[(i + 1) % n]) for i in range(n))


def associate(det: pd.DataFrame, radius_km: float, min_bridge: int, min_confirm: int) -> list[pd.DataFrame]:
    """Confirmed events as DataFrames of member detections.

    A detection joins the nearest active event within ``radius_km`` (of a member before, of the hull after confirmation).
    """
    d = det[det.azimuth_ok].sort_values(["start", "end"]).reset_index(drop=True)
    xy = d[["x", "y"]].to_numpy()
    st = d.station_code.to_numpy()
    start, end = d.start.to_numpy(), d.end.to_numpy()
    events: list[dict] = []
    for i in range(len(d)):
        s = start[i]
        best, best_dist = None, np.inf
        for ev in events:
            if ev["max_end"] < s:
                continue
            members = ev["members"]
            active = [m for m in members if end[m] >= s]
            if not active:
                continue
            if ev["confirmed"]:
                if len({st[m] for m in active}) < min_bridge:
                    continue
                dist = distance_to_hull(xy[i], xy[members])
            else:
                dist = float(np.min(np.linalg.norm(xy[members] - xy[i], axis=1)))
            if dist <= radius_km and dist < best_dist:
                best, best_dist = ev, dist
        if best is None:
            events.append({"members": [i], "confirmed": False, "max_end": end[i]})
            continue
        best["members"].append(i)
        best["max_end"] = max(best["max_end"], end[i])
        if not best["confirmed"] and len({st[m] for m in best["members"] if end[m] >= s}) >= min_confirm:
            best["confirmed"] = True
    out = [d.loc[ev["members"]].copy() for ev in events if ev["confirmed"]]
    out.sort(key=lambda m: m.start.min())
    _refine_single_station_overlap(out)
    return out


def _refine_single_station_overlap(events: list[pd.DataFrame]) -> None:
    """Truncate a lone still-active station of an earlier event at the onset of a later one."""
    for j in range(1, len(events)):
        later = events[j]
        onset, later_end = later.start.min(), later.end.max()
        for k in range(j):
            earlier = events[k]
            if earlier.end.max() <= onset or earlier.start.min() >= onset:
                continue
            ov_end = min(earlier.end.max(), later_end)
            act_e = earlier[(earlier.end > onset) & (earlier.start < ov_end)]
            if act_e.station_code.nunique() > 1:
                continue
            act_l = later[(later.end > onset) & (later.start < ov_end)]
            if set(act_e.station_code) & set(act_l.station_code):
                continue
            crossing = act_e[(act_e.start < onset) & (act_e.end > onset)]
            if not crossing.empty:
                earlier.loc[crossing.index, "end"] = onset


def regional_catalogue(events: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([{"start": m.start.min(), "end": m.end.max(),
                          "n_stations": m.station_code.nunique(), "n_detections": len(m),
                          "stations": " ".join(sorted(m.station_code.unique()))} for m in events])
