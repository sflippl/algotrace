#!/usr/bin/env bash
set -euo pipefail
# Direct visualize: AIME 5 phi-4 + 5 phi-4-reasoning
MODEL_DIR="outputs/kmeans/aime_10_phi4_and_reasoning"
OUT_HTML="${MODEL_DIR}/visualization.html"
echo "[INFO] Visualizing (direct) model=${MODEL_DIR} task=aime variants=phi-4,phi-4-reasoning responses-per-variant=5"
python scripts/visualize_clusters.py \
  --model-dir "${MODEL_DIR}" \
  --tasks aime \
  --model-variants phi-4 phi-4-reasoning \
  --responses-per-variant 5 \
  --output "${OUT_HTML}" \
  --data_point_selection "[[3,4,11,15,18]]" \
  --title "AIME phi-4(+reasoning) (10) Meta-Clusters"
echo "Wrote ${OUT_HTML}"
