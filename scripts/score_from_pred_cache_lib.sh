#!/usr/bin/env bash
# Rescore from pred_cache/<experiment>/ … (CPU only).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${1:-standard_5seeds}"
LIB="$ROOT/pred_cache/$EXP"
PY="${PYTHON:-python3}"
if [[ ! -d "$LIB" ]]; then
  echo "missing $LIB" >&2
  exit 1
fi
cd "$ROOT/code"
n=0; miss=0
for cache in "$LIB"/*/*/pred_cache_test.pt; do
  [[ -f "$cache" ]] || continue
  dir=$(dirname "$cache")
  dom=$(basename "$(dirname "$dir")")
  seed=${dir##*seed}
  mdir="$ROOT/checkpoints/$dom/seed$seed"
  "$PY" eval_f1.py --dataset "$dom" --seed "$seed" \
    --model_dir "$mdir" \
    --cache_path "$cache" \
    --from_cache \
    --out_json "$dir/dual_f1_rescored.json"
  n=$((n+1))
done
echo "experiment=$EXP rescored=$n"
