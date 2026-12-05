#!/usr/bin/env bash
# Populate checkpoints/ from local main_5seeds (hardlink) + optional remote Beauty (rsync).
# Does NOT move or delete sources.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMGCN="$(cd "$ROOT/.." && pwd)"
SRC_MAIN="$IMGCN/retune/runs/main_5seeds_20261127_122944"
DST="$ROOT/checkpoints"
SEEDS=(0 1 42 49 1000)
DOMAINS=(electronics fashion home)

mkdir -p "$DST"
for dom in "${DOMAINS[@]}"; do
  for s in "${SEEDS[@]}"; do
    src="$SRC_MAIN/$dom/seed$s"
    out="$DST/$dom/seed$s"
    mkdir -p "$out"
    if [[ ! -f "$src/berttriplet.pt" ]]; then
      echo "MISSING $src/berttriplet.pt" >&2
      continue
    fi
    # hardlink large weight; copy small sidecars
    if [[ ! -f "$out/berttriplet.pt" ]]; then
      cp -al "$src/berttriplet.pt" "$out/berttriplet.pt"
    fi
    for f in run_config.json dual_f1.json; do
      [[ -f "$src/$f" ]] && cp -a "$src/$f" "$out/$f"
    done
    # metrics if present
    shopt -s nullglob
    for m in "$src"/training_metrics_*.json; do
      cp -a "$m" "$out/"
    done
    shopt -u nullglob
    # sidecar meta
    python3 - "$dom" "$s" "$out" <<'PY'
import json,sys
from pathlib import Path
dom,seed,out=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3])
meta={
  "domain":dom,"seed":seed,
  "suite":"standard_5seeds",
  "eval_protocol":"keepall",
  "ppr_alpha":0.15,"topk":20,"diffusion_iter":10,
  "learning_rate":0.0005,"bert_lr":2e-5,"weight_decay":0.0,
}
dual=out/"dual_f1.json"
if dual.exists():
  d=json.loads(dual.read_text())
  k=d.get("keepall") or {}
  meta["keepall_f1"]=k.get("f1_percent")
  meta["keepall_P"]=k.get("precision")
  meta["keepall_R"]=k.get("recall")
(out/"model_card_stub.json").write_text(json.dumps(meta,indent=2)+"\n")
print("ok",dom,seed, meta.get("keepall_f1"))
PY
  done
done

echo "Local E/F/H done. For Beauty, run: bash scripts/sync_beauty_checkpoints.sh"
