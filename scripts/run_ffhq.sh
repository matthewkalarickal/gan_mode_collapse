#!/usr/bin/env bash
# FFHQ 64x64 experiment grid (needs a GPU). Run from the project root:
#   STEPS=50000 bash scripts/run_ffhq.sh
set -e
SEEDS=${SEEDS:-"1 2 3"}
ROOT=${ROOT:-../preview_runs/results}
DATA=${DATA:-../FFHQ}
STEPS=${STEPS:-100000}

run() {
  variant=$1; model=$2; shift 2
  for seed in $SEEDS; do
    python main.py --dataset ffhq --data-root "$DATA" --model "$model" \
      --seed "$seed" --steps "$STEPS" \
      --output-dir "$ROOT/ffhq/$variant/seed$seed" "$@"
  done
}

run baseline          baseline
run pairing           pairing
run dyngan            dyngan
run dyngan_noadaptive dyngan --no-adaptive
run combined          combined
