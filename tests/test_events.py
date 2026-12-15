"""Tests for station event formation, evaluation, association and static offsets."""
import numpy as np
import pandas as pd
import pytest

from stag_sse.events.displacement import static_offset, window_params
from stag_sse.events.evaluate import match, split_metrics
from stag_sse.events.regional import associate, distance_to_hull
from stag_sse.events.station import half_coverage, smooth_probabilities, tune_threshold

TIERS = [[50, 7, 0], [70, 10, 3], [float("inf"), 14, 5]]


def test_threshold_maximizes_window_f1():
    score = np.array([0.9, 0.8, 0.3, 0.1])
    y = np.array([True, True, False, False])
    thr, f1 = tune_threshold(score, y)
    assert thr == pytest.approx(0.8) and f1 == pytest.approx(1.0)


def test_causal_smoothing_is_per_station():
    w = pd.DataFrame({"station_code": ["a", "a", "b"], "window_start": [0, 1, 0],
                      "Output_prob": [1.0, 0.0, 0.5]})
    s = smooth_probabilities(w, 5).smoothed_prob.to_numpy()
    assert np.allclose(s, [1.0, 0.5, 0.5])


def test_half_coverage_merges_overlapping_windows():
    w = pd.DataFrame({"station_code": ["a"] * 3, "smoothed_prob": [0.9] * 3,
                      "Start_preds": [0.0, 0.1, 0.2], "End_preds": [1.0, 1.1, 1.2]})
    det = half_coverage(w, 0.5)
    assert len(det) == 1
    assert det.Start_preds[0] == pytest.approx(0.1) and det.End_preds[0] == pytest.approx(1.1)


def test_matching_is_one_to_one():
    det = pd.DataFrame({"station_code": ["a", "a"], "Start_preds": [0.0, 0.1], "End_preds": [1.0, 1.0]})
    lab = pd.DataFrame({"site": ["a"], "start_time": [0.0], "end_time": [1.0]})
    assert len(match(det, lab)) == 1
    m = split_metrics(det, lab, [0.5])
    assert m["precision"] == 0.5 and m["recall"] == 1.0


def test_hull_distance():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert distance_to_hull(np.array([5.0, 5.0]), sq) == 0.0
    assert distance_to_hull(np.array([15.0, 5.0]), sq) == pytest.approx(5.0)


def test_association_requires_confirmation():
    n = 4
    det = pd.DataFrame({"station_code": list("abcd"), "start": np.zeros(n), "end": np.ones(n),
                        "x": np.arange(n) * 20.0, "y": np.zeros(n), "azimuth_ok": True})
    assert len(associate(det, 150.0, 2, 4)) == 1
    assert len(associate(det.iloc[:3], 150.0, 2, 4)) == 0


def test_static_offset_recovers_step():
    t = 2010 + np.arange(200) / 365.25
    step = np.where(t > 2010 + 100 / 365.25, 10.0, 0.0)
    s = pd.DataFrame({"DecYr": t, "E": step, "N": -step, "U": 0 * t,
                      "E_sig": np.ones_like(t), "N_sig": np.ones_like(t), "U_sig": np.ones_like(t)})
    off = static_offset(s, 2010 + 80 / 365.25, 2010 + 120 / 365.25, TIERS, 2)
    assert off["dE"] == pytest.approx(10.0) and off["dN"] == pytest.approx(-10.0)
    assert window_params(0, 60 / 365.25, TIERS) == (10.0, 3.0)
