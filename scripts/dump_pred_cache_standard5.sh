#!/usr/bin/env bash
# Dump pred caches for standard_5seeds into pred_cache/standard_5seeds/ (and hardlink beside ckpt).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
LIB="$ROOT/pred_cache/standard_5seeds"
CKPT="$ROOT/checkpoints"
SEEDS=(0 1 42 49 1000)
DOMAINS=(electronics fashion home Beauty)

mkdir -p "$LIB"
cd "$ROOT/code"
ok=0; fail=0
for dom in "${DOMAINS[@]}"; do
  for s in "${SEEDS[@]}"; do
    mdir="$CKPT/$dom/seed$s"
    outdir="$LIB/$dom/seed$s"
    mkdir -p "$outdir"
    if [[ ! -f "$mdir/berttriplet.pt" ]]; then
      echo "SKIP missing ckpt $dom seed=$s"
      fail=$((fail+1))
      continue
    fi
    cache_lib="$outdir/pred_cache_test.pt"
    if [[ -f "$cache_lib" ]]; then
      echo "EXISTS $dom seed=$s -> $cache_lib"
      # ensure checkpoint side has the same file
      if [[ ! -f "$mdir/pred_cache_test.pt" ]]; then
        cp -al "$cache_lib" "$mdir/pred_cache_test.pt" 2>/dev/null || cp -a "$cache_lib" "$mdir/pred_cache_test.pt"
      fi
      ok=$((ok+1))
      continue
    fi
    echo "DUMP $dom seed=$s"
    if "$PY" eval_f1.py \
      --dataset "$dom" --seed "$s" \
      --model_dir "$mdir" \
      --data_prefix "$ROOT/data/DM" \
      --bert_model_path "$ROOT/data/local/deberta-v3-base" \
      --cache_path "$cache_lib" \
      --save_cache \
      --out_json "$outdir/dual_f1_from_dump.json"
    then
      # hardlink into checkpoint dir for eval_f1 default path
      if [[ ! -f "$mdir/pred_cache_test.pt" ]]; then
        cp -al "$cache_lib" "$mdir/pred_cache_test.pt" 2>/dev/null || cp -a "$cache_lib" "$mdir/pred_cache_test.pt"
      fi
      python3 - "$dom" "$s" "$outdir" "$mdir" <<'PY'
import json,sys
from pathlib import Path
from datetime import datetime, timezone
dom,seed,outdir,mdir=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4])
meta={
  "experiment":"standard_5seeds",
  "domain":dom,"seed":seed,
  "ppr_alpha":0.15,"diffusion_iter":10,"topk":20,
  "checkpoint":str(mdir),
  "created_at":datetime.now(timezone.utc).isoformat(),
}
(outdir/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
PY
      ok=$((ok+1))
    else
      echo "FAIL $dom seed=$s"
      fail=$((fail+1))
    fi
  done
done
echo "done ok=$ok fail=$fail lib=$LIB"
echo "Update pred_cache/INDEX.md status when ok=20."
