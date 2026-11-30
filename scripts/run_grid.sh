#!/usr/bin/env bash
# Grid (25-mode) experiment grid: 5 variants x several seeds. Run from the project root:
#   bash scripts/run_grid.sh
# Override with env vars, e.g.  SEEDS="1 2 3 4 5" ROOT=results bash scripts/run_grid.sh
set -e
SEEDS=${SEEDS:-"1 2 3"}
ROOT=${ROOT:-results}

run() {  # run <variant-name> <model> [extra flags...]
  variant=$1; model=$2; shift 2
  for seed in $SEEDS; do
    python main.py --dataset grid --model "$model" --seed "$seed" \
      --output-dir "$ROOT/grid/$variant/seed$seed" "$@"
  done
}

run baseline          baseline
run pairing           pairing
run dyngan            dyngan
run dyngan_noadaptive dyngan --no-adaptive
run combined          combined
