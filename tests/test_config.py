"""The repository configuration loads and resolves paths against the repository root."""
from pathlib import Path

from stag_sse.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_release_config_loads():
    cfg = load_config(ROOT / "configs" / "joint_etsfree_final.yaml")
    assert cfg.root == ROOT
    assert cfg.run_dir == ROOT / "runs" / "joint_etsfree_final"
    assert set(cfg.regions) == {"nz", "cascadia"}
    assert cfg.windows.n_days == 90 and cfg.windows.stride_days == 5
    assert cfg.displacement.tiers[-1][0] == float("inf")
