#!/usr/bin/env bash
set -euo pipefail
# Direct extraction: AIME task, 5 phi-4 + 5 phi-4-reasoning (total 10), 50 clusters
OUT_DIR="outputs/kmeans/aime_10_phi4_and_reasoning"
mkdir -p "${OUT_DIR}"
echo "[INFO] Training KMeans (direct) task=aime variants=phi-4,phi-4-reasoning responses-per-variant=5 clusters=50"
python scripts/kmeans_analysis.py \
  --tasks aime \
  --model-variants phi-4 phi-4-reasoning \
  --responses-per-variant 5 \
  --n-clusters 50 \
  --output-dir "${OUT_DIR}" \
  --adjacency-plot mean_adj.png \
  --random-state 0 \
  --data_point_selection "[[3,4,11,15,18]]"
