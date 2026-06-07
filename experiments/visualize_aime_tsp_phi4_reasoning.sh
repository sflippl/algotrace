#!/usr/bin/env bash
set -euo pipefail
# Direct visualize: AIME + TSP phi-4-reasoning (5 each)
MODEL_DIR="outputs/kmeans/aime_tsp_phi4_reasoning"
OUT_HTML="${MODEL_DIR}/visualization.html"
echo "[INFO] Visualizing (direct) model=${MODEL_DIR} tasks=aime,tsp variant=phi-4-reasoning responses-per-variant=5"
python scripts/visualize_clusters.py \
  --model-dir "${MODEL_DIR}" \
  --tasks aime tsp \
  --model-variants phi-4-reasoning \
  --responses-per-variant 5 \
  --output "${OUT_HTML}" \
  --data_point_selection "[[3,4,11,15,18],null]" \
  --title "AIME+TSP phi-4-reasoning Meta-Clusters"
echo "Wrote ${OUT_HTML}"
