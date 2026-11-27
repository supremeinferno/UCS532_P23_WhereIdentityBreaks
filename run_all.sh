#!/usr/bin/env bash
# Reproduces every table and figure of the report from a fresh clone.
#
#   bash run_all.sh            the full study (downloads DanceTrack and UVH-26; ~30-45 min on a T4 GPU)
#   bash run_all.sh --smoke    a few-minute self-test on stand-in data (NOT results)
#
# Prerequisite (once):  pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")"

SEED="${SEED:-0}"
if [[ "${1:-}" == "--smoke" ]]; then
  mkdir -p results_smoke/logs
  python tests/make_standin.py
  python -m p23 --smoke --seed "$SEED" 2>&1 | tee results_smoke/logs/run_all.log
  python slides/make_slides.py --results results_smoke --out results_smoke/slides_smoke.pptx
else
  mkdir -p results/logs
  python -m p23 --config configs/default.yaml --seed "$SEED" 2>&1 | tee results/logs/run_all.log
  # the slides read results/summary.json, so their numbers are the report's numbers
  python slides/make_slides.py --results results --out slides/UCS532_P23_slides.pptx
fi
