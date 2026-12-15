"""Rotation of (N, E) into (seaward, along-strike) so SSEs have one polarity on both margins.

Seaward is the up-dip direction from a plane fit to the ``k`` interface-mesh vertices nearest the station.
"""
from __future__ import annotations

import os

import numpy as np

DEG_KM = 111.32


def load_mesh_vertices(path: str | os.PathLike) -> np.ndarray:
    """``VRTX id lon lat depth_km`` lines of a triangulated mesh -> (M, 3) [lon, lat, depth_km]."""
    rows = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5 and p[0].upper() == "VRTX":
                rows.append((float(p[2]), float(p[3]), float(p[4])))
    if not rows:
        raise ValueError(f"no VRTX lines in {path}")
    return np.asarray(rows, dtype=np.float64)


def wrap180(lon):
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0


class SeawardField:
    """Seaward unit vectors (u_N, u_E) from the Cascadia and Hikurangi interface meshes."""

    def __init__(self, cascadia_mesh: str | os.PathLike, hikurangi_mesh: str | os.PathLike,
                 k_vertices: int = 60):
        self.k = k_vertices
        self.vertices = {"cascadia": load_mesh_vertices(cascadia_mesh),
                         "hikurangi": load_mesh_vertices(hikurangi_mesh)}
        self._cache: dict[tuple[float, float], np.ndarray] = {}

    @staticmethod
    def margin(lon: float) -> str:
        return "hikurangi" if float(wrap180(lon)) > 90.0 else "cascadia"

    def unit_vector(self, lat: float, lon: float) -> np.ndarray:
        key = (float(lat), float(lon))
        if key not in self._cache:
            self._cache[key] = self._fit(*key)
        return self._cache[key]

    def _fit(self, lat: float, lon: float) -> np.ndarray:
        v = self.vertices[self.margin(lon)]
        e = wrap180(v[:, 0] - lon) * DEG_KM * np.cos(np.deg2rad(lat))
        n = (v[:, 1] - lat) * DEG_KM
        depth = -v[:, 2]                     # mesh depths are negative below the surface
        near = np.argsort(e * e + n * n)[: self.k]
        a = np.column_stack([e[near], n[near], np.ones(len(near))])
        coef, *_ = np.linalg.lstsq(a, depth[near], rcond=None)
        grad = coef[:2]                      # (d depth/dE, d depth/dN), points landward
        g_e, g_n = grad / np.linalg.norm(grad)
        return np.array([-g_n, -g_e])        # seaward = -gradient, ordered (u_N, u_E)

    def unit_vectors(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        return np.stack([self.unit_vector(a, o) for a, o in zip(lats, lons)]).astype(np.float32)


def rotate_to_seaward(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """[N, E] of ``x`` (M, ..., 2) -> [N u_N + E u_E, -N u_E + E u_N] with unit vectors ``u`` (M, 2)."""
    shape = (len(u),) + (1,) * (x.ndim - 2)
    u_n, u_e = u[:, 0].reshape(shape), u[:, 1].reshape(shape)
    n, e = x[..., 0], x[..., 1]
    return np.stack([n * u_n + e * u_e, -n * u_e + e * u_n], axis=-1).astype(np.float32)
