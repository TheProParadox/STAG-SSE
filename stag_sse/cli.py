"""Command-line entry point: ``stag-sse <stage> --config configs/joint_etsfree_final.yaml``.

Stages, in pipeline order:

    windows        cut 90-day windows from every station record          <work_dir>/<region>/windows.npz
    splits         chronological split, labels, boundary targets         <work_dir>/<region>/splits/*.npz
    graphs         local station graph for every window                  <work_dir>/<region>/graphs/*.npz
    common-mode    regional daily network median                         <work_dir>/<region>/common_mode.npz
    pretrain       graph-aware self-supervised pretraining               <run_dir>/pretrained_backbone.pth
    finetune       detection fine-tuning                                 <run_dir>/best_model.pth
    predict        window probabilities and boundaries                   <run_dir>/predictions/
    evaluate       station detections + metrics against the labels       <run_dir>/evaluation/
    regional       regional SSE catalogue from station detections        <run_dir>/regional/
    displacements  static offsets of the regional events (Stage 2 input) <run_dir>/displacements/

``prepare`` runs the four data stages, ``all`` runs the whole pipeline. Every invocation writes a log
to ``<run_dir>/logs/`` and a copy of the configuration to the run directory. ``--from-scratch`` (the
no-pretraining ablation) uses ``<run_dir>/from_scratch/`` so the main model is never overwritten.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pandas as pd

from . import __version__
from .config import Config, load_config
from .data.common_mode import compute_common_mode, save_common_mode
from .data.gnss import read_station, station_code
from .data.graphs import build_split_graphs
from .data.splits import SPLITS, build_splits, load_split
from .data.windows import build_region_windows, load_windows
from .logging_utils import Timer, get_logger, log_environment, setup_logging

DATA_STAGES = ["windows", "splits", "graphs", "common-mode"]
ALL_STAGES = DATA_STAGES + ["pretrain", "finetune", "predict", "evaluate", "regional", "displacements"]

log = get_logger("cli")


def stage_windows(cfg: Config) -> None:
    w = cfg.windows
    for region, r in cfg.regions.items():
        log.info("region %s", region)
        build_region_windows(cfg.path(r.gnss_dir), cfg.path(r.stations), cfg.region_dir(region) / "windows.npz",
                             components=list(w.components), n_days=w.n_days, stride_days=w.stride_days,
                             max_gap_days=w.max_gap_days, start_year=r.series_start_year,
                             end_year=w.series_end_year, n_workers=min(16, os.cpu_count() or 1))


def stage_splits(cfg: Config) -> None:
    s = cfg.split
    for region, r in cfg.regions.items():
        log.info("region %s, catalog %s", region, cfg.path(r.catalog))
        build_splits(load_windows(cfg.region_dir(region) / "windows.npz"), cfg.path(r.catalog),
                     cfg.region_dir(region) / "splits", start_year=s.start_year, end_year=s.end_year,
                     train_end_year=s.train_end_year, valid_start_year=s.valid_start_year,
                     valid_end_year=s.valid_end_year, test_start_year=s.test_start_year,
                     gap_years=s.gap_years)


def stage_graphs(cfg: Config) -> None:
    g = cfg.graph
    for region in cfg.regions:
        rdir = cfg.region_dir(region)
        windows = load_windows(rdir / "windows.npz")
        for split in SPLITS:
            log.info("region %s, split %s", region, split)
            build_split_graphs(windows, load_split(rdir / "splits" / f"{split}.npz"),
                               rdir / "graphs" / f"{split}.npz", radius_km=g.radius_km, k_max=g.k_max,
                               candidate_multiplier=g.candidate_multiplier, min_coverage=g.min_coverage,
                               sigma_km=g.sigma_km, center_clip_sigma=g.center_clip_sigma)


def stage_common_mode(cfg: Config) -> None:
    for region in cfg.regions:
        rdir = cfg.region_dir(region)
        dec, cm = compute_common_mode(load_windows(rdir / "windows.npz"))
        save_common_mode(rdir / "common_mode.npz", dec, cm)
        log.info("region %s: %s daily epochs, max |common mode| per channel %s mm -> %s", region,
                 f"{len(dec):,}", abs(cm).max(axis=0).round(2), rdir / "common_mode.npz")


def _per_window_paths(cfg: Config, region: str) -> dict[str, str]:
    return {s: str(cfg.run_dir / "predictions" / f"{region}_{s}_per_window.csv") for s in SPLITS}


def stage_evaluate(cfg: Config) -> None:
    from .events.evaluate import evaluate_region

    out = cfg.run_dir / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    thresholds = {}
    for region, r in cfg.regions.items():
        table, thr, det = evaluate_region(_per_window_paths(cfg, region), cfg.path(r.catalog),
                                          dict(cfg.events.eval_splits), cfg.events.smooth_windows,
                                          list(cfg.events.iou_thresholds))
        thresholds[region] = thr
        table.insert(0, "region", region)
        table.to_csv(out / f"metrics_{region}.csv", index=False)
        pd.concat([d.assign(split=s) for s, d in det.items()], ignore_index=True) \
            .to_csv(out / f"detections_{region}.csv", index=False)
        log.info("region %s: decision threshold %.4f (max window F1 of raw validation probabilities)", region, thr)
        for line in table.round(3).to_string(index=False).splitlines():
            log.info("  %s", line)
    with open(out / "thresholds.json", "w") as fh:
        json.dump(thresholds, fh, indent=2)
    log.info("metrics, detections and thresholds -> %s", out)


def _station_series(cfg: Config, region: str, stations) -> tuple[dict, pd.DataFrame]:
    """Original residual series and coordinates of the given stations."""
    files = {station_code(f): f for f in glob.glob(str(cfg.path(cfg.regions[region].gnss_dir) / "*.neu.Z"))}
    series, coords = {}, []
    for s in sorted(set(stations)):
        rec = read_station(files[s])
        series[s] = rec.data
        coords.append({"station_code": s, "lat": rec.lat, "lon": rec.lon})
    return series, pd.DataFrame(coords).set_index("station_code")


def stage_regional(cfg: Config) -> None:
    from .events.regional import associate, detection_geometry, regional_catalogue

    g = cfg.regional
    out = cfg.run_dir / "regional"
    out.mkdir(parents=True, exist_ok=True)
    for region, r in cfg.regions.items():
        det = pd.read_csv(cfg.run_dir / "evaluation" / f"detections_{region}.csv") \
            .rename(columns={"Start_preds": "start", "End_preds": "end"})
        series, coords = _station_series(cfg, region, det.station_code)
        det = detection_geometry(det, series, coords, r.seaward_reference_azimuth_deg,
                                 g.azimuth_tolerance_deg, g.azimuth_edge_days)
        events = associate(det, r.association_radius_km, g.min_bridge, g.min_confirm)
        cat = regional_catalogue(events)
        cat.to_csv(out / f"regional_events_{region}.csv", index_label="event_id")
        members = (pd.concat([m.assign(event_id=i) for i, m in enumerate(events)], ignore_index=True)
                   if events else pd.DataFrame(columns=[*det.columns, "event_id"]))
        members.to_csv(out / f"regional_event_members_{region}.csv", index=False)
        log.info("region %s: %s station detections, %d rejected by azimuth, radius %.0f km -> "
                 "%d regional events -> %s", region, f"{len(det):,}", int((~det.azimuth_ok).sum()),
                 r.association_radius_km, len(cat), out)


def stage_displacements(cfg: Config) -> None:
    from .events.displacement import static_offset

    d = cfg.displacement
    out = cfg.run_dir / "displacements"
    out.mkdir(parents=True, exist_ok=True)
    for region in cfg.regions:
        members = pd.read_csv(cfg.run_dir / "regional" / f"regional_event_members_{region}.csv")
        series, coords = _station_series(cfg, region, members.station_code)
        rows = []
        for m in members.itertuples():
            off = static_offset(series[m.station_code], m.start, m.end, d.tiers, d.min_epochs)
            if off is not None:
                rows.append({"event_id": m.event_id, "station_code": m.station_code,
                             "lat": coords.lat[m.station_code], "lon": coords.lon[m.station_code],
                             "start": m.start, "end": m.end, **off})
        path = out / f"static_offsets_{region}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        log.info("region %s: %s of %s station-event offsets estimated (others lack data) -> %s",
                 region, f"{len(rows):,}", f"{len(members):,}", path)


def run_stage(stage: str, cfg: Config, from_scratch: bool = False) -> None:
    if stage == "windows":
        stage_windows(cfg)
    elif stage == "splits":
        stage_splits(cfg)
    elif stage == "graphs":
        stage_graphs(cfg)
    elif stage == "common-mode":
        stage_common_mode(cfg)
    elif stage == "pretrain":
        from .train.pretrain import run_pretrain
        run_pretrain(cfg)
    elif stage == "finetune":
        from .train.finetune import run_finetune
        run_finetune(cfg, from_scratch=from_scratch)
    elif stage == "predict":
        from .train.predict import run_predict
        run_predict(cfg)
    elif stage == "evaluate":
        stage_evaluate(cfg)
    elif stage == "regional":
        stage_regional(cfg)
    elif stage == "displacements":
        stage_displacements(cfg)
    else:
        raise ValueError(f"unknown stage '{stage}'")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="stag-sse", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=ALL_STAGES + ["prepare", "all"])
    ap.add_argument("--config", required=True, help="experiment YAML")
    ap.add_argument("--from-scratch", action="store_true",
                    help="fine-tune from random initialization (no-pretraining ablation)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    stages = {"prepare": DATA_STAGES, "all": ALL_STAGES}.get(args.stage, [args.stage])
    if args.from_scratch:
        stages = [s for s in stages if s != "pretrain"]
        if not stages:
            ap.error("--from-scratch skips pretraining; choose another stage")
        cfg["run_dir"] = str(cfg.run_dir / "from_scratch")

    log_file = setup_logging(cfg.run_dir / "logs", args.stage)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config) as src, open(cfg.run_dir / "config_used.yaml", "w") as dst:
        dst.write(f"root: {cfg.root}   # pins relative paths when this copy is reloaded\n{src.read()}")
    log.info("STAG-SSE %s | stage(s): %s | config %s", __version__, ", ".join(stages), args.config)
    log.info("work dir %s | run dir %s | seed %d | log %s", cfg.work_dir, cfg.run_dir, cfg.seed, log_file)
    log_environment(log)
    try:
        for i, stage in enumerate(stages, start=1):
            with Timer(log, f"[{i}/{len(stages)}] {stage}"):
                run_stage(stage, cfg, from_scratch=args.from_scratch)
    except Exception:
        log.exception("pipeline failed")
        raise
    log.info("all requested stages completed")


if __name__ == "__main__":
    main()
