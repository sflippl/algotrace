#!/usr/bin/env bash
set -euo pipefail
# Direct extraction: TSP task (level 1 filtered inside script), first 5 data_point_ids phi-4-reasoning, 50 clusters
OUT_DIR="outputs/kmeans/tsp_5_phi4_reasoning_replication"
mkdir -p "${OUT_DIR}"
echo "[INFO] Training KMeans (direct) task=tsp variants=phi-4-reasoning responses=5 clusters=50"
python scripts/kmeans_clustering.py \
  --tasks tsp \
  --model-variants phi-4-reasoning \
  --responses-per-variant 5 \
  --n-clusters 50 \
  --output-dir "${OUT_DIR}" \
  --adjacency-plot mean_adj.png \
  --random-state 0
