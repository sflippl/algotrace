#!/usr/bin/env bash
set -euo pipefail
# Direct visualize: TSP phi-4-reasoning first 5 responses
MODEL_DIR="outputs/kmeans/tsp_5_phi4_reasoning"
OUT_HTML="${MODEL_DIR}/visualization.html"
echo "[INFO] Visualizing (direct) model=${MODEL_DIR} task=tsp variant=phi-4-reasoning responses=5"
python scripts/visualize_clusters.py \
  --model-dir "${MODEL_DIR}" \
  --tasks tsp \
  --model-variants phi-4-reasoning \
  --responses-per-variant 10 \
  --output "${OUT_HTML}" \
  --title "TSP phi-4-reasoning (5) Meta-Clusters" \
  --max-responses-per-group 1
echo "Wrote ${OUT_HTML}"
