#!/usr/bin/env bash
set -euo pipefail
# Direct extraction: GraphNav task, first 5 phi-4 + first 5 phi-4-reasoning responses (total 10), 50 clusters
# Adjust --responses-per-variant and --n-clusters as needed.
# Usage:
#   bash experiments/kmeans_clustering/train_graphnav_10_phi4_and_reasoning.sh
# Outputs:
#   Model + config saved under outputs/kmeans/graphnav_10_phi4_and_reasoning/
#   mean_adj.png (sorted temporal adjacency) if matplotlib available.

OUT_DIR="outputs/kmeans/graphnav_10_phi4_and_reasoning"
mkdir -p "${OUT_DIR}"
echo "[INFO] Training KMeans (direct) task=graphnav variants=phi-4,phi-4-reasoning responses-per-variant=5 clusters=50"
python scripts/kmeans_analysis.py \
  --tasks graphnav \
  --model-variants phi-4 phi-4-reasoning \
  --responses-per-variant 5 \
  --n-clusters 50 \
  --output-dir "${OUT_DIR}" \
  --adjacency-plot mean_adj.png \
  --random-state 0
