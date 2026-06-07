#!/usr/bin/env bash
set -euo pipefail
# Direct visualize: SAT 5 phi-4 + 5 phi-4-reasoning
MODEL_DIR="outputs/kmeans/sat_10_phi4_and_reasoning"
OUT_HTML="${MODEL_DIR}/visualization.html"
echo "[INFO] Visualizing (direct) model=${MODEL_DIR} task=sat variants=phi-4,phi-4-reasoning responses-per-variant=5"
python scripts/visualize_clusters.py \
  --model-dir "${MODEL_DIR}" \
  --tasks sat \
  --model-variants phi-4 phi-4-reasoning \
  --responses-per-variant 5 \
  --output "${OUT_HTML}" \
  --title "SAT phi-4(+reasoning) (10) Meta-Clusters"
echo "Wrote ${OUT_HTML}"
