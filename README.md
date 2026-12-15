# STAG-SSE

[![tests](https://github.com/TheProParadox/STAG-SSE/actions/workflows/tests.yml/badge.svg)](https://github.com/TheProParadox/STAG-SSE/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code for **"Automated Network-Aware Detection of Slow Slip Events from Continuous GNSS
Observations across the Cascadia and Hikurangi Subduction Zones"** (Glehman, Chandna, Bock,
Gabriel and Liu).

STAG-SSE detects slow slip events (SSEs) and their timing at individual GNSS stations. It uses
the observations of each station and its neighbours, and is trained on station-level SSE labels
(provided as CSV files, see [Data](#data)). Station detections are then joined into regional events,
and the static offsets of those events are estimated as input for slip inversion. A single
model is trained jointly on Cascadia and Hikurangi.

## Method

| Step | Implementation (values from [`configs/joint_etsfree_final.yaml`](configs/joint_etsfree_final.yaml)) |
|---|---|
| Windows | 90 daily samples of N/E residuals, stride 5 samples, gaps ≤ 3 days, per-window median removed |
| Split | Windows inside 2004.0–2026.9999, split by window centre with 0.25-yr buffers: train ≤ 2018.75, validation 2019.25–2021.75, test ≥ 2022.25 |
| Labels | A window is positive if a labelled SSE at its station overlaps it; the most-overlapping SSE gives the start/end target |
| Graph | Centre station plus up to 12 stations within 150 km with ≥ 85 % coverage; Gaussian edge weights, σ = 50 km |
| Inputs | Regional daily common mode removed, rotation to (seaward, along-strike) from the interface mesh, arcsinh displacement and velocity streams with scales frozen on the training split |
| Network | Dual 1-D conv encoder, FiLM on location and season, 4 blocks of temporal self-attention + adjacency-biased graph attention (4.9 M parameters) |
| Pretraining | Masked centre tokens predict vector-quantized targets (InfoNCE) on unlabelled train + validation windows |
| Fine-tuning | Focal loss for detection, MSE + soft IoU for start/end; class-balanced sampling; selection on validation F1 + mIoU |
| Station events | Trailing 5-window mean of probabilities; threshold maximizing window F1 of the raw validation probabilities, applied to the smoothed ones; half-coverage merging of predicted intervals |
| Regional events | Seaward-azimuth filter; association within 155 km (Cascadia) or 95 km (Hikurangi), confirmed when 4 stations detect at the same time |
| Offsets | Inverse-variance weighted pre/post-event means, window length set by event duration |

```
.neu.Z ─► windows ─► splits ─► graphs ─► common-mode ─► pretrain ─► finetune ─► predict
                                                                                    │
                     displacements ◄─ regional ◄─ evaluate ◄────────────────────────┘
```

## Installation

```bash
git clone https://github.com/TheProParadox/STAG-SSE && cd STAG-SSE
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA version
pip install -e ".[dev]"
pytest -q
```

Python ≥ 3.10, PyTorch ≥ 2.1 and NumPy < 2 are required. Training needs a CUDA GPU; the other stages run on CPU.

## Data

The input data are not included in this repository. Paths are set in the config and
resolved relative to the repository root:

```
data/gnss/GLB_Clean_ResidNeuTimeSeries_comb_20260609/    Hikurangi daily residuals, <site>*.neu.Z
data/gnss/WNAM_Filter_ResidNeuTimeSeries_comb_20260522/  Cascadia daily residuals
data/stations/stations_{nz,cascadia}.json                 {"sites": [...]}
data/labels/slow_slip_events_timings_{nz,cascadia}_etsfree_final.csv   site,start_time,end_time
data/faults/FaultGeom_{Hikurangi,Cascadia}.txt            interface mesh, VRTX id lon lat depth_km
```

Only files matching `*.neu.Z` are read; they are zip archives (not Unix `compress`) holding one
`.neu` file with a `# Reference position:` header and the columns
`DecYr Yr DayOfYr N E U N_sig E_sig U_sig` (mm). Times are decimal years throughout.

## Usage

```bash
CFG=configs/joint_etsfree_final.yaml
stag-sse prepare       --config $CFG   # windows, splits, graphs, common mode
stag-sse pretrain      --config $CFG   # self-supervised pretraining
stag-sse finetune      --config $CFG   # detection fine-tuning (--from-scratch: no-pretraining ablation in <run_dir>/from_scratch/)
stag-sse predict       --config $CFG   # per-window probabilities and boundaries
stag-sse evaluate      --config $CFG   # thresholds, station detections, metrics
stag-sse regional      --config $CFG   # regional SSE catalogue
stag-sse displacements --config $CFG   # static offsets per regional event
```

`stag-sse all` runs every stage, as does `bash scripts/run_pipeline.sh`. All visible GPUs are
used via `DataParallel`, and batch sizes in the config are per GPU. In the training log of the
model behind the results below (4 GPUs), pretraining took about 2 h and fine-tuning about 3 h.

On Kubernetes, [`k8s/train_joint_etsfree_final.yaml`](k8s/train_joint_etsfree_final.yaml)
links the data into `data/`, installs the package, runs the tests and then the pipeline on 4 GPUs.
Adjust the volume and data paths to your cluster.

## Logs and outputs

Every command logs to the terminal and to `runs/<run>/logs/<stage>_<timestamp>.log`, and
copies its configuration to `runs/<run>/config_used.yaml`. Example (`evaluate`):

```
2026-12-15 06:52:15 | INFO    | stag_sse.cli           | [1/1] evaluate: started
2026-12-15 06:52:16 | INFO    | stag_sse.cli           | region nz: decision threshold 0.7129 (max window F1 of raw validation probabilities)
2026-12-15 06:52:19 | INFO    | stag_sse.cli           | [1/1] evaluate: finished in 0:00:03
```

| Output (under `runs/joint_etsfree_final/`) | Content |
|---|---|
| `norm_scales.npz` | Per-channel input scales from the joint training split |
| `pretrained_backbone.pth`, `pretrained_backbone_last.pth`, `pretrain_config.json` | Backbone with the lowest training contrastive loss after the masking curriculum, the last-epoch backbone, and pretraining settings |
| `best_model.pth`, `best_config.json` | Selected detector, its architecture and validation scores |
| `predictions/<region>_<split>_per_window.csv` | `station_code, window_start, window_end, Start_preds, End_preds, Output_prob, label` |
| `evaluation/metrics_<region>.csv` | Precision, recall, F1, F1 at IoU 0.1/0.3/0.5 and boundary errors per split |
| `evaluation/detections_<region>.csv`, `thresholds.json` | Station detections and operating thresholds |
| `regional/regional_events_<region>.csv` | Regional events: `event_id, start, end, n_stations, n_detections, stations` |
| `regional/regional_event_members_<region>.csv` | Station detections of each regional event |
| `displacements/static_offsets_<region>.csv` | `dE, dN, dU` and 1σ errors (mm) per station and event |

Intermediate arrays (`windows.npz`, `splits/`, `graphs/`, `common_mode.npz`) go to
`work/joint_etsfree_final/<region>/`.

## Results

Station-level detection computed with `stag-sse evaluate` from the per-window predictions of the
training run used in the manuscript (`outputs_joint_st_graphfm_ampnorm_geo_cm_etsfree_final`).
Thresholds are fitted on validation windows (Cascadia 0.7261, Hikurangi 0.7129). Labels are assigned to splits by start time and counted where the station
has windows.

| Region | Split | Labels | Detections | Precision | Recall | F1 | F1 (IoU ≥ 0.5) |
|---|---|---:|---:|---:|---:|---:|---:|
| Cascadia | validation | 155 | 198 | 0.687 | 0.877 | 0.771 | 0.720 |
| Cascadia | test | 174 | 239 | 0.653 | 0.897 | 0.755 | 0.692 |
| Hikurangi | validation | 58 | 72 | 0.708 | 0.879 | 0.785 | 0.600 |
| Hikurangi | test | 106 | 127 | 0.654 | 0.783 | 0.712 | 0.558 |

The test recall (0.90 Cascadia, 0.78 Hikurangi) matches the station-level recovery in the manuscript (90 % and 78 %).

## Reproducibility

- Every path and hyperparameter is in one YAML file, and the seed is fixed (`seed: 1234`).
- Input scales are computed once on the training split and reused for every split.
- Thresholds and model selection use validation data only; test labels are used only for metrics.
- The common mode is computed from all windows (no labels), so test-period data enter it.
- Each run logs software versions, GPUs and its configuration.
- cuDNN kernels are not deterministic, so retraining is not bit-identical.

## Repository layout

```
configs/      experiment configuration
k8s/          Kubernetes job for the full pipeline
scripts/      pipeline driver
stag_sse/
  cli.py            stage orchestration
  config.py         YAML loading and path resolution
  logging_utils.py  console/file logging, environment record
  data/             GNSS reader, windows, splits, graphs, common mode, seaward frame, normalization, dataset
  model/            backbone, vector quantizer, heads, losses
  train/            pretraining, fine-tuning, inference
  events/           station events, evaluation, regional association, static offsets
tests/        unit tests on synthetic data
```

## Citation

```bibtex
@unpublished{glehman_stagsse,
  title  = {Automated Network-Aware Detection of Slow Slip Events from Continuous {GNSS}
            Observations across the {C}ascadia and {H}ikurangi Subduction Zones},
  author = {Glehman, Jonatan and Chandna, Bhavik and Bock, Yehuda and Gabriel, Alice-Agnes and Liu, Zhen},
  note   = {Manuscript in preparation}
}
```

## License

MIT, see [`LICENSE`](LICENSE).
