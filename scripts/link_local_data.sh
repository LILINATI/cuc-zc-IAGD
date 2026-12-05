#!/usr/bin/env bash
# Soft-link local DMASTE + DeBERTa into iagd_release/data/ (no copy).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMGCN="$(cd "$ROOT/.." && pwd)"
mkdir -p "$ROOT/data/local"
if [[ ! -e "$ROOT/data/DM" ]]; then
  ln -s "$IMGCN/data/DM" "$ROOT/data/DM"
  echo "linked data/DM -> $IMGCN/data/DM"
else
  echo "skip data/DM (exists)"
fi
if [[ ! -e "$ROOT/data/local/deberta-v3-base" ]]; then
  if [[ -d "$IMGCN/retune/core/local/deberta-v3-base" ]]; then
    ln -s "$IMGCN/retune/core/local/deberta-v3-base" "$ROOT/data/local/deberta-v3-base"
    echo "linked deberta-v3-base"
  else
    echo "WARN: deberta-v3-base not found under retune/core/local/"
  fi
else
  echo "skip deberta (exists)"
fi
