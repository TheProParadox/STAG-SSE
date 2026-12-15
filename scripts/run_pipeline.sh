#!/usr/bin/env bash
# Run the complete STAG-SSE pipeline stage by stage.
#
#   bash scripts/run_pipeline.sh [config]          (default: configs/joint_etsfree_final.yaml)
#
# Each stage writes its own log to <run_dir>/logs/. The script stops at the first failure.
set -euo pipefail

CONFIG="${1:-configs/joint_etsfree_final.yaml}"
cd "$(dirname "$0")/.."

for stage in windows splits graphs common-mode pretrain finetune predict evaluate regional displacements; do
    stag-sse "$stage" --config "$CONFIG"
done
