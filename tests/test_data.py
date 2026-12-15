"""Unit tests for data preparation on small synthetic inputs."""
import numpy as np
import pytest

from stag_sse.data.common_mode import common_mode_on_grid, compute_common_mode
from stag_sse.data.graphs import (RegionIndex, gaussian_adjacency, haversine_km, neighbor_candidates,
                                  normalize_latlon, winsorize)
from stag_sse.data.normalization import dual_streams, robust_scale
from stag_sse.data.seaward import rotate_to_seaward
from stag_sse.data.splits import window_targets
from stag_sse.data.windows import is_near_continuous

DAY = 1 / 365.25


def test_continuity_tolerates_gap_limit():
    t = np.arange(10) * DAY
    assert is_near_continuous(t, max_gap_days=3)
    t_gap = np.r_[t[:5], t[5:] + 3 * DAY]          # three missing days
    assert is_near_continuous(t_gap, max_gap_days=3)
    t_big = np.r_[t[:5], t[5:] + 4 * DAY]          # four missing days
    assert not is_near_continuous(t_big, max_gap_days=3)


def test_window_targets_best_overlap_and_clipping():
    catalog = {"abcd": np.array([[2010.00, 2010.05], [2010.10, 2010.40]])}
    label, (rs, re) = window_targets("abcd", 2010.0, 2010.2, catalog)
    assert label == 1.0
    assert rs == pytest.approx(0.5) and re == pytest.approx(1.0)   # second event overlaps most
    assert window_targets("abcd", 2011.0, 2011.2, catalog) == (0.0, (-1.0, -1.0))
    assert window_targets("zzzz", 2010.0, 2010.2, catalog) == (0.0, (-1.0, -1.0))


def test_haversine_one_degree_latitude():
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.19, abs=0.1)


def test_normalize_latlon_handles_west_negative_nz_longitude():
    lat_n, lon_n = normalize_latlon(-39.0, 176.0 - 360.0)
    assert (lat_n, lon_n) == pytest.approx((0.0, 0.0))
    assert normalize_latlon(47.5, -123.5) == pytest.approx((0.0, 0.0))


def test_neighbor_candidates_sorted_and_radius_limited():
    codes = np.array(["a", "b", "c"])
    lats = np.array([0.0, 0.5, 3.0])
    lons = np.zeros(3)
    c = neighbor_candidates(codes, lats, lons, radius_km=150.0, n_max=5)
    assert [n for n, _ in c["a"]] == ["b"]
    assert c["c"] == []


def test_region_index_best_overlap():
    t = np.arange(90) * DAY
    windows = {"station": np.array(["a", "a", "b"]),
               "dec_yr": np.stack([2010 + t, 2010 + 30 * DAY + t, 2010 + t])}
    idx = RegionIndex(windows)
    row, ov = idx.best_overlap("a", 2010 + 40 * DAY, 2010 + 129 * DAY)
    assert row == 1 and ov > 0
    assert idx.best_overlap("c", 2010, 2011) == (None, 0.0)


def test_adjacency_symmetric_center_edges_only():
    adj = gaussian_adjacency([0.0, 50.0], k_max=3, sigma_km=50.0)
    assert np.allclose(adj, adj.T)
    assert adj[0, 1] == pytest.approx(1.0) and adj[0, 2] == pytest.approx(np.exp(-0.5))
    assert adj[1, 2] == 0 and adj[0, 3] == 0 and np.all(np.diag(adj) == 1)


def test_winsorize_clips_single_outlier():
    x = np.zeros((100, 2))
    x[50, 0] = 1000.0
    y = winsorize(x, 5.0)
    assert y[50, 0] < 1000.0 and np.all(y[:, 1] == 0)


def test_common_mode_median_and_interpolation():
    t = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    disp = np.array([[[1.0], [2.0]], [[3.0], [4.0]], [[5.0], [6.0]]], dtype=np.float32)
    dec, cm = compute_common_mode({"dec_yr": t, "disp": disp})
    assert np.allclose(dec, [0, 1]) and np.allclose(cm[:, 0], [3, 4])
    assert np.allclose(common_mode_on_grid(np.array([[0.5]]), dec, cm), 3.5)


def test_dual_streams_frozen_scales_preserve_amplitude():
    rng = np.random.default_rng(0)
    nodes = rng.normal(size=(8, 3, 90, 2)).astype(np.float32)
    disp, vel, scales = dual_streams(nodes)
    assert disp.shape == vel.shape == nodes.shape
    assert np.allclose(robust_scale(np.zeros((2, 3, 1))), 1.0)
    big, _, _ = dual_streams(10 * nodes, scales)
    assert np.abs(big).mean() > np.abs(disp).mean()


def test_rotation_is_orthonormal_and_maps_seaward_axis():
    u = np.array([[0.0, 1.0]])                      # seaward = east
    x = np.array([[[0.0, 5.0], [3.0, 0.0]]])        # pure east, pure north
    y = rotate_to_seaward(x, u)
    assert np.allclose(y[0, 0], [5.0, 0.0]) and np.allclose(y[0, 1], [0.0, -3.0])
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1))
