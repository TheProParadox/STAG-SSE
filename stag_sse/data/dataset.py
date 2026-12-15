"""Model inputs: common-mode removal, seaward rotation (centre's axis for all nodes), dual streams.

Empty neighbour slots get the same corrections; they have no edge to the centre, which never attends to them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import Config
from .common_mode import common_mode_on_grid, load_common_mode
from .graphs import load_graphs
from .normalization import dual_streams
from .seaward import SeawardField, rotate_to_seaward
from .splits import load_split
from .windows import load_windows


def seaward_field(cfg: Config) -> SeawardField:
    return SeawardField(cfg.path(cfg.fault_meshes.cascadia), cfg.path(cfg.fault_meshes.hikurangi),
                        k_vertices=cfg.preprocessing.seaward_k_vertices)


def region_nodes(cfg: Config, region: str, split: str, field: SeawardField | None = None) -> dict:
    """Preprocessed (pre-normalization) node traces and window table for one region split."""
    rdir = cfg.region_dir(region)
    windows = load_windows(rdir / "windows.npz")
    sp = load_split(rdir / "splits" / f"{split}.npz")
    g = load_graphs(rdir / "graphs" / f"{split}.npz")
    idx = sp["index"]

    nodes = np.concatenate([g["center"][:, None], g["neighbor"]], axis=1)   # (M, N, T, C)
    if cfg.preprocessing.common_mode:
        cm_dec, cm = load_common_mode(rdir / "common_mode.npz")
        nodes = nodes - common_mode_on_grid(windows["dec_yr"][idx], cm_dec, cm)[:, None]
    if cfg.preprocessing.seaward_rotation:
        if list(cfg.windows.components) != ["N", "E"]:
            raise ValueError("seaward_rotation needs windows.components == [N, E]")
        field = field or seaward_field(cfg)
        u = field.unit_vectors(windows["lat"][idx], windows["lon"][idx])
        nodes = rotate_to_seaward(nodes, u)

    table = pd.DataFrame({
        "region": region,
        "station_code": windows["station"][idx],
        "window_start": sp["window_start"],
        "window_end": sp["window_end"],
        "label": sp["label"],
    })
    return {"nodes": nodes.astype(np.float32), "adj": g["adj"], "meta": g["meta"],
            "label": sp["label"], "boundary": sp["boundary"], "table": table}


def load_inputs(cfg: Config, regions: list[str], split: str, scales: dict | None) -> dict:
    """Concatenate regions, then build the normalized streams.

    With ``scales=None`` the scales are estimated from these inputs (training split only).
    """
    field = seaward_field(cfg) if cfg.preprocessing.seaward_rotation else None
    parts = [region_nodes(cfg, r, split, field) for r in regions]
    nodes = np.concatenate([p.pop("nodes") for p in parts])
    disp, vel, scales = dual_streams(nodes, scales)
    del nodes
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("adj", "meta", "label", "boundary")}
    out["table"] = pd.concat([p["table"] for p in parts], ignore_index=True)
    out.update(disp=disp, vel=vel, scales=scales)
    return out


class GraphDataset(Dataset):
    """Tensors for pretraining (inputs only) or fine-tuning (inputs + targets)."""

    def __init__(self, d: dict, with_targets: bool):
        self.disp = torch.from_numpy(d["disp"])
        self.vel = torch.from_numpy(d["vel"])
        self.adj = torch.from_numpy(d["adj"])
        self.meta = torch.from_numpy(d["meta"])
        self.with_targets = with_targets
        if with_targets:
            label = d["label"].astype(np.float32)
            bnd = d["boundary"].astype(np.float32)
            self.label = torch.from_numpy(label)
            self.boundary = torch.from_numpy(bnd)
            self.pos_mask = torch.from_numpy((label == 1) & (bnd[:, 0] >= 0) & (bnd[:, 1] >= 0))

    def __len__(self) -> int:
        return len(self.disp)

    def __getitem__(self, i):
        x = (self.disp[i], self.vel[i], self.adj[i], self.meta[i])
        if not self.with_targets:
            return x
        return x + (self.label[i], self.boundary[i], self.pos_mask[i])
