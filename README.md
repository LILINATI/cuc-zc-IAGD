# IAGD: LLM-Guided Implicit-Augmented Graph Diffusion for Aspect Sentiment Triplet Extraction

Official PyTorch implementation for the paper (under review, NEUCOM-D-26-14292):

> *IAGD: An LLM-Guided Implicit-Augmented Graph Diffusion Model for Aspect Sentiment Triplet Extraction*

IAGD extracts **(aspect, opinion, sentiment)** triplets — including **implicit aspects/opinions** — from the DMASTE benchmark (Electronics / Fashion / Home / Beauty), using a DeBERTa-v3-base backbone with LLM-derived implicit cues and hybrid graph diffusion.

**[中文说明 (README in Chinese)](docs/README_zh.md)**

---

## ⚠️ Found and fixed an evaluation bug in the original DMASTE codebase

While reproducing the DMASTE evaluation pipeline, we found a **decoding defect in the triplet extraction step** of the official-style evaluation code (`Metric.find_triplet`). This bug **systematically under-reports F1** for models that predict implicit triplets — and it silently affects any work that inherits this decoding logic.

**Root cause.** During the implicit pairing stages (implicit aspect × explicit opinion; explicit aspect × implicit opinion), the decoder executes an early `break` after the *first* successful pairing of each implicit slot:

```python
break  # implicit aspect usually matches only one opinion
```

Gold annotations, however, may contain several triplets per sentence that share one implicit (NULL) aspect with *different* opinions. Set-based triplet F1 requires every decoded correct triple to enter the prediction set \(\hat{Y}\); the `break` truncates \(\hat{Y}\), so **recall (and the metric overall) is biased downward**, especially on implicit-dense domains such as Beauty.

**Fix.** Delete the two `break` statements; keep everything else (explicit-first priority, span-occupancy `matched_*` sets) unchanged. We call the corrected decoding **keepall**. In this repo:

| File | Role |
|------|------|
| `code/utils.py` | **Default** training/evaluation metric — keepall (fixed) |
| `code/utils_legacy_break.py` | Original early-`break` behavior, for reproducing legacy numbers |
| `code/eval_f1.py` | Scores the same checkpoint under **both** protocols (`dual_f1.json`) |

**Verification.**
1. *Controlled A/B on identical weights* — the same 20 checkpoints are scored under legacy and keepall; the only behavioural difference is the two `break` lines.
2. *Consistent direction across seeds & domains* — all 5 seeds × 4 domains improve (per-seed table in `results/per_seed_keepall.md`), so the gap is protocol, not noise.
3. *Sanity of the remaining logic* — span-occupancy and explicit-first priority are untouched, i.e. no double counting is introduced.

**Before / after (5-seed mean ± sample std, same checkpoints):**

| Domain | legacy F1 (buggy) | keepall F1 (fixed) | Δ |
|--------|------------------:|-------------------:|---|
| Electronics | 52.64 ± 0.56 | **54.33 ± 0.44** | +1.7 |
| Fashion | 54.30 ± 0.53 | **55.95 ± 0.42** | +1.7 |
| Home | 51.96 ± 0.88 | **53.78 ± 1.12** | +1.8 |
| Beauty | 48.18 ± 1.28 | **51.22 ± 1.20** | +3.0 |

Full diagnosis: [`docs/keepall_f1_eval_bug.md`](docs/keepall_f1_eval_bug.md). If you reuse table-filling + implicit-token decoding, please check whether your evaluation truncates implicit pairs.

---

## Metrics: what "keepall F1" means

- **Triplet F1 (set-based).** Per sentence, decoded triplets form a set \(\hat{Y}\), gold triplets form \(Y\). \(P = |\hat{Y}\cap Y|/|\hat{Y}|\), \(R = |\hat{Y}\cap Y|/|Y|\), \(F1 = 2PR/(P+R)\), micro-averaged over the test set.
- **keepall F1 (default).** Triplet F1 where the decoder keeps **all** valid implicit pairings (bug fixed).
- **legacy F1 / original F1.** The same metric computed with the original early-`break` decoding; provided only for comparing against historical numbers.

All reported numbers in this README and in `results/` are **keepall F1** unless stated otherwise.

---

## Main results (keepall F1, 5 seeds mean ± sample std)

| Dataset | P | R | F1 |
|---------|------:|------:|------:|
| Electronics | 55.18 ± 0.78 | 53.53 ± 1.17 | **54.33 ± 0.44** |
| Fashion | 54.94 ± 0.74 | 57.00 ± 0.85 | **55.95 ± 0.42** |
| Home | 52.00 ± 2.96 | 55.89 ± 2.22 | **53.78 ± 1.12** |
| Beauty | 50.99 ± 2.40 | 51.60 ± 2.73 | **51.22 ± 1.20** |
| **Macro F1** | | | **53.82** |

Protocol: one frozen config — α=0.15, K=20, T=10, lr=5e-4 (DeBERTa 2e-5), wd=0, batch 2×2, 60 epochs; seeds `{0, 1, 42, 49, 1000}`. Per-seed numbers: [`results/per_seed_keepall.md`](results/per_seed_keepall.md).

---

## Repository layout

```
code/                 training + evaluation (utils.py = keepall by default)
configs/              frozen standard config (standard_5seeds.yaml)
docs/                 bug report, quickstart, model card, checklist (Chinese docs)
results/              main table, per-seed keepall/legacy numbers
pred_cache/           optional forward-pass cache for CPU re-scoring
data/README.md        dataset layout (DMASTE + DeBERTa, not bundled)
checkpoints/          → hosted on Hugging Face (see below)
```

## Checkpoints

The 20 standard-suite checkpoints (4 domains × 5 seeds, `berttriplet.pt` + configs + per-checkpoint `dual_f1.json`) are hosted at **<https://huggingface.co/lilinaty/cuc-zc-IAGD>** under `checkpoints/`.

## Requirements

- Python 3.10, PyTorch (CUDA), Transformers, see `requirements.txt`
- Data: DMASTE splits (`data/DM/<domain>/{train,dev,test}.json` + `llm_feature/`), not bundled — see [`data/README.md`](data/README.md)
- Backbone: `microsoft/deberta-v3-base` (downloaded separately, not bundled)

## Quick start: evaluate one checkpoint (both protocols)

```bash
cd code
python eval_f1.py \
  --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --data_prefix ../data/DM \
  --bert_model_path ../data/local/deberta-v3-base
```

Writes `dual_f1.json` (legacy + keepall) into the checkpoint directory. With a dumped `pred_cache` you can re-score on CPU via `--cache_path ... --from_cache`. More: [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

## Training from scratch

Use the frozen hyper-parameters (do **not** rely on `main.py` argparse defaults):

```bash
cd code
python main.py --mode train --dataset electronics --seed 0 \
  # remaining flags from ../configs/standard_5seeds.yaml
```

## License & citation

License TBD (before public release, see `docs/OPEN_SOURCE_CHECKLIST.md`). Citation entry will be added upon acceptance. DMASTE data, LLM cue features, and DeBERTa weights follow their own licenses and are not redistributed here.

---

### 中文版

详细中文说明（含 keepall 缺陷完整分析）：[`docs/README_zh.md`](docs/README_zh.md)
