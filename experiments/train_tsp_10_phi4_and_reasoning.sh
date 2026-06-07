#!/usr/bin/env bash
set -euo pipefail
# Direct extraction: TSP task, 5 phi-4 + 5 phi-4-reasoning (total 10)
OUT_DIR="outputs/kmeans/tsp_10_phi4_and_reasoning"
mkdir -p "${OUT_DIR}"
echo "[INFO] Training KMeans (direct) task=tsp variants=phi-4,phi-4-reasoning responses-per-variant=5 clusters=50"
python scripts/kmeans_clustering.py \
  --tasks tsp \
  --model-variants phi-4 phi-4-reasoning \
  --responses-per-variant 5 \
  --n-clusters 50 \
  --output-dir "${OUT_DIR}" \
  --adjacency-plot mean_adj.png \
  --random-state 0
