#!/usr/bin/env bash
# Rescore all standard-suite checkpoints from pred_cache_test.pt (CPU, no model).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
cd "$ROOT/code"
n=0; miss=0
for dual in "$ROOT"/checkpoints/*/*/dual_f1.json; do
  dir=$(dirname "$dual")
  dom=$(basename "$(dirname "$dir")")
  seed=${dir##*seed}
  cache="$dir/pred_cache_test.pt"
  if [[ ! -f "$cache" ]]; then
    echo "MISS cache $dom seed=$seed"
    miss=$((miss+1))
    continue
  fi
  "$PY" eval_f1.py --dataset "$dom" --seed "$seed" --model_dir "$dir" --from_cache
  n=$((n+1))
done
echo "rescored=$n missing_cache=$miss"
