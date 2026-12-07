# IAGD

This repository is the official PyTorch implementation of:

> **IAGD: An LLM-Guided Implicit-Augmented Graph Diffusion Model for Aspect Sentiment Triplet Extraction**
> (Chang Zhang, Yuan Zhang, Qiang Zhang et al.; under review, *Neurocomputing*, manuscript NEUCOM-D-26-14292)

IAGD extracts **(aspect, opinion, sentiment)** triplets — including **implicit aspects/opinions** — from the [DMASTE](https://github.com/NJUNLP/DMASTE) benchmark (Electronics / Beauty / Fashion / Home), using a DeBERTa-v3-base backbone with offline LLM-generated implicit cues, masked cue injection, and sparse hybrid graph diffusion.

- Task: Aspect Sentiment Triplet Extraction (ASTE), explicit + implicit
- Benchmark: DMASTE (Xu et al., ACL Findings 2023), 4 domains
- Method highlights: table-filling grid with `[CLS]`/`[SEP]` implicit slots, LLM cue residual injection, Top-K sparse multi-hop diffusion
- Training protocol in the paper: 4 domains × 5 seeds, one frozen hyper-parameter set
- Checkpoints: 20 released on [Hugging Face](https://huggingface.co/lilinaty/cuc-zc-IAGD) (public)

**[中文说明（Chinese README）](docs/README_zh.md)**

---

## ⚠️ Evaluation bug found in the original DMASTE-style decoding (and its fix)

**Where the bug lives.** Our training/decoding stack builds on the table-filling codebase of the DMASTE ecosystem ([NJUNLP/DMASTE](https://github.com/NJUNLP/DMASTE); the implicit grid scheme follows IERET, Li et al., *Neurocomputing* 2025, 614:128776). While preparing this release we found that its triplet decoding — `Metric.find_triplet`, shared by train-time metric and test-time scoring — **silently drops correct implicit predictions**, which under-reports F1 for every model evaluated through this code path.

**Root cause.** In the implicit pairing stages (implicit aspect × explicit opinion; explicit aspect × implicit opinion), the decoder keeps only the *first* successful pairing of each implicit slot:

```python
break  # implicit aspect usually matches only one opinion
```

But DMASTE gold annotations allow **several triplets per sentence sharing one implicit (NULL) aspect with different opinions**. Set-based triplet F1 requires every decoded correct triple to enter \(\hat{Y}\); the early `break` truncates \(\hat{Y}\), so **recall (and F1) is biased downward**, most strongly on implicit-dense domains like Beauty.

**Fix (keepall).** Delete the two `break` statements; keep the rest of the decoding (explicit-first priority, span-occupancy `matched_*` sets) unchanged. In this repo:

| File | Role |
|------|------|
| `code/utils.py` | **Default** training/eval metric — keepall (fixed) |
| `code/utils_legacy_break.py` | Original early-`break` decoding, for reproducing historical numbers |
| `code/eval_f1.py` | Scores one checkpoint under both protocols (`dual_f1.json`) |

**Verification.**
1. *Controlled A/B on identical weights* — the same 20 checkpoints, the only behavioural difference being the two `break` lines.
2. *Consistent direction* — all 5 seeds × 4 domains improve (per-seed table: [`results/per_seed_keepall.md`](results/per_seed_keepall.md)); the gap is protocol, not noise.
3. *No double counting* — span-occupancy and explicit-first priority are untouched.

**Effect of the fix (IAGD standard suite, 5-seed mean ± sample std, same checkpoints):**

| Domain | Paper F1 (paper protocol) | keepall F1 (this repo) | Δ keepall−paper | Best baseline F1#1 (RRDCL, paper Table 4) | Δ keepall−#1 | 2nd-best baseline F1#2 (paper Table 4) | Δ keepall−#2 |
|--------|--------------------------:|----------------------:|---:|---:|---:|---:|---:|
| Electronics | 52.50 | **54.33 ± 0.44** | +1.8 | 49.31 | +5.0 | 48.72 (DTS) | +5.6 |
| Beauty | 50.66 | **51.22 ± 1.20** | +0.6 | 48.50 | +2.7 | 47.93 (DTS) | +3.3 |
| Fashion | 53.86 | **55.95 ± 0.42** | +2.1 | 51.41 | +4.5 | 50.60 (IERET) | +5.3 |
| Home | 52.15 | **53.78 ± 1.12** | +1.6 | 51.26 | +2.5 | 50.31 (DTS) | +3.5 |
| **Macro** | 52.29 | **53.82** | +1.5 | 50.12 | **+3.7** | 49.39 | **+4.4** |

F1#1/#2 are the highest / 2nd-highest non-IAGD F1 per domain in the (Beauty↔Fashion-corrected, re-computed) paper Table 4: #1 is RRDCL on all four domains; #2 is DTS on Electronics/Beauty/Home and IERET on Fashion (50.60 vs DTS 50.51). Macro #1/#2 are arithmetic means over domains. DTS and IERET have no public code, so no re-evaluated numbers exist for them (re-evaluated open-source baselines are in the baseline table below; their best, GAS 46.50, is still below DTS). Full P/R/F1 comparison: [`results/main_vs_paper_vs_baseline.md`](results/main_vs_paper_vs_baseline.md).

If you reuse DMASTE-style table-filling decoding, please check whether your evaluation truncates implicit pairs.

---

## Metrics

- **Triplet F1 (set-based).** Per sentence, decoded triplets form a set \(\hat{Y}\), gold triplets form \(Y\); \(P=|\hat{Y}\cap Y|/|\hat{Y}|\), \(R=|\hat{Y}\cap Y|/|Y|\), \(F1=2PR/(P+R)\), micro-averaged over the test set.
- **keepall F1 (default in this repo).** Triplet F1 where the decoder keeps **all** valid implicit pairings (bug fixed).
- **Paper F1.** The numbers in the paper's tables were produced with the historical decoding (early `break`); we keep them for reference and comparison with published baselines.

All numbers in this README's release tables are **keepall F1** unless stated otherwise.

---

## Main results

### IAGD on DMASTE (keepall F1, 5 seeds, mean ± sample std)

| Dataset | P | R | F1 |
|---------|------:|------:|------:|
| Electronics | 55.18 ± 0.78 | 53.53 ± 1.17 | **54.33 ± 0.44** |
| Fashion | 54.94 ± 0.74 | 57.00 ± 0.85 | **55.95 ± 0.42** |
| Home | 52.00 ± 2.96 | 55.89 ± 2.22 | **53.78 ± 1.12** |
| Beauty | 50.99 ± 2.40 | 51.60 ± 2.73 | **51.22 ± 1.20** |
| **Macro F1** | | | **53.82** |

Protocol: one frozen config — α=0.15, K=20, T=10, lr=5e-4 (DeBERTa 2e-5), wd=0, batch 2×2, 60 epochs; seeds `{0,1,42,49,1000}`. Per-seed: [`results/per_seed_keepall.md`](results/per_seed_keepall.md).

### Open-source baselines on DMASTE (triplet F1)

Baselines with public code (BMRC, BART-ABSA, GAS, Span-ASTE) were retrained from their official repositories under our setup. The paper's Table 4 reports their F1 under the paper protocol; here we also report the fixed-protocol (keepall-style, non-truncating) re-evaluation of the same trained models:

| Model | Source | Electronics | Beauty | Fashion | Home | Macro |
|-------|--------|------------:|-------:|--------:|-----:|------:|
| Span-ASTE | paper Table 4 | 47.83 | 44.52 | 49.84 | 48.44 | 47.66 |
| Span-ASTE | **our re-eval (fixed protocol, 5-seed mean)** | 48.08 ± 0.44 | 44.75 ± 1.43 | 49.55 ± 1.32 | 48.36 ± 1.08 | **47.69** |
| GAS | paper Table 4 | 45.20 | 45.52 | 46.36 | 47.08 | 46.04 |
| GAS | **our re-eval (fixed protocol, 5-seed mean)** | 46.09 ± 0.59 | 44.30 ± 1.67 | 48.40 ± 1.17 | 47.19 ± 0.77 | **46.50** |
| BART-ABSA | paper Table 4 | 44.58 | 40.84 | 43.09 | 40.78 | 42.32 |
| BART-ABSA | **our re-eval (fixed protocol, 5-seed mean)** | 44.22 ± 1.22 | 42.24 ± 1.54 | 44.49 ± 1.31 | 42.68 ± 1.14 | **43.41** |
| BMRC | paper Table 4 | 41.95 | 44.87 | 38.57 | 41.18 | 41.64 |
| BMRC | **our re-eval (fixed protocol, 5-seed mean)** | 41.72 ± 0.52 | 38.45 ± 1.10 | 43.39 ± 0.57 | 41.20 ± 0.75 | **41.19** |

Notes: closed-source baselines quoted in the paper (DTS, IERET, RRDCL, DeepSeek-V3, GPT-4o-mini) are not retrained here; see the paper for those numbers.

IAGD vs strongest open-source baseline (Span-ASTE, fixed protocol, Macro): **47.69 → 53.82 (+6.13)**.

---

## Repository layout

```
code/                 training + evaluation (utils.py = keepall by default)
configs/              frozen standard config (standard_5seeds.yaml)
docs/                 bug report, quickstart, model card, Chinese README
results/              main table, per-seed keepall/legacy numbers
pred_cache/           optional forward-pass cache for CPU re-scoring
data/README.md        dataset layout (DMASTE + DeBERTa, not bundled)
checkpoints/          → hosted on Hugging Face (see below)
```

## Checkpoints

All 20 standard-suite checkpoints are hosted at **<https://huggingface.co/lilinaty/cuc-zc-IAGD>** (public, anonymous download) under `checkpoints/`.

**Model summary:**

| Item | Value |
|------|-------|
| Architecture | IAGD = DeBERTa-v3-base encoder + LLM-cue mask injection + hybrid sparse graph diffusion + 10-class table-filling head |
| Parameters | **186.62 M** |
| Precision / file size | FP32, `berttriplet.pt` ≈ 717 MB per checkpoint |
| Checkpoints | `checkpoints/{electronics,beauty,fashion,home}/seed{0,1,42,49,1000}/` — 4 domains × 5 seeds |
| Per-checkpoint files | `berttriplet.pt`, `run_config.json`, `dual_f1.json` (keepall + legacy F1), `model_card_stub.json`, `training_metrics_*.json` |
| Training config | frozen: α=0.15, K=20, T=10, lr 5e-4 / DeBERTa 2e-5, wd 0, batch 2×2, 60 epochs |
| Input | token grid + `llm_feature` cue vectors (768-d), max seq len 512 |
| Output | 10-class word-pair grid → (aspect, opinion, sentiment) triplets incl. implicit via `[CLS]`/`[SEP]` slots |

**Direct download examples:**

```bash
# single checkpoint
huggingface-cli download lilinaty/cuc-zc-IAGD \
  checkpoints/electronics/seed0/berttriplet.pt \
  --local-dir ./ckpt

# or the whole suite (~14 GB)
huggingface-cli download lilinaty/cuc-zc-IAGD \
  --include "checkpoints/*" \
  --local-dir ./iagd-ckpts
```

In Python: `from huggingface_hub import hf_hub_download; hf_hub_download("lilinaty/cuc-zc-IAGD", "checkpoints/electronics/seed0/berttriplet.pt")`. Then point `--model_dir` of `eval_f1.py` at the downloaded `checkpoints/electronics/seed0` directory. Note: the checkpoints are state-dict-pickled full models (`torch.load(..., weights_only=False)`); per-file keepall/legacy F1 is in each `dual_f1.json`. The repo is public — no token needed.

## Baseline checkpoints

Reproduced open-source baselines (Span-ASTE, GAS, BART-ABSA, BMRC) with the same standard seeds **{0, 2, 4, 12, 14}** × 4 domains are also hosted in the same HF repo under `baselines/`:

```bash
huggingface-cli download lilinaty/cuc-zc-IAGD \
  --include "baselines/*" \
  --local-dir ./baseline-ckpts
```

Their five-seed overall F1 (R1.9 re-scored from predictions, mean ± sample std) is in [`results/standard_seeds_r19.md`](results/standard_seeds_r19.md). Note: RRDCL could not be reproduced faithfully and is reported from the original paper; see the response letter for details.

## Requirements

- Python 3.10, PyTorch (CUDA), Transformers — see `requirements.txt`
- Data: DMASTE splits `data/DM/<domain>/{train,dev,test}.json` + `llm_feature/` from [NJUNLP/DMASTE](https://github.com/NJUNLP/DMASTE) — see [`data/README.md`](data/README.md)
- Backbone: `microsoft/deberta-v3-base` (downloaded separately)

## Quick start: evaluate one checkpoint

```bash
cd code
python eval_f1.py \
  --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --data_prefix ../data/DM \
  --bert_model_path ../data/local/deberta-v3-base
```

Writes `dual_f1.json` (keepall = default protocol; legacy = paper protocol, kept for reference). With a dumped `pred_cache` you can re-score on CPU via `--cache_path ... --from_cache`. More: [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

## Training from scratch

Use the frozen hyper-parameters (do **not** rely on `main.py` argparse defaults):

```bash
cd code
python main.py --mode train --dataset electronics --seed 0 \
  # remaining flags from ../configs/standard_5seeds.yaml
```

## License & citation

License TBD (see `docs/OPEN_SOURCE_CHECKLIST.md`). Citation entry will be added upon acceptance. DMASTE data, LLM cue features, and DeBERTa weights follow their own licenses and are not redistributed here.
