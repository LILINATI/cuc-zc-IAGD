# IAGD 中文说明（README_zh）

英文主文档见仓库根 [`README.md`](../README.md)。本页为对应中文版，并保留更完整的中文细节。

**IAGD**：LLM 引导的隐式增强图扩散模型（LLM-Guided Implicit-Augmented Graph Diffusion），用于 DMASTE 上的方面–观点–情感三元组抽取（显式 + 隐式）。骨干为 DeBERTa-v3-base。

---

## ⚠️ 我们发现并修复了原 DMASTE 评测代码中的一处缺陷

复现 DMASTE 评测时，我们在三元组解码（`Metric.find_triplet` 的隐式配对阶段）发现一个**提前 `break`**：每个隐式槽位最多只保留第一条成功配对，而 gold 中同一句可有多条「共享隐式(NULL)方面 × 不同观点」的三元组。集合式 F1 要求每条解码正确的三元组都进入预测集 \(\hat{Y}\)，`break` 会使 \(\hat{Y}\) 被截断 → **召回/指标系统性偏低**（隐式密集的 Beauty 域最明显）。

**修法（keepall）**：仅删除两处 `break`，显式优先、`matched_*` 占用等逻辑不变。
- `code/utils.py` — 默认评测/训练 Metric（keepall，已修）
- `code/utils_legacy_break.py` — 原行为，仅供对照
- `code/eval_f1.py` — 同一权重双协议打分（`dual_f1.json`）

**验证**：① 同一套 20 权重 A/B 对照，唯一差异即这两行 `break`；② 5 种子 × 4 域全部同向提升（非噪声）；③ 占用集合与优先级不变，不引入重复计数。

**前后对比**（五种子均值 ± 样本标准差，同一套权重）：

| 域 | legacy F1（缺陷） | keepall F1（修复） | Δ |
|----|------------------:|-------------------:|---|
| Electronics | 52.64 ± 0.56 | **54.33 ± 0.44** | +1.7 |
| Fashion | 54.30 ± 0.53 | **55.95 ± 0.42** | +1.7 |
| Home | 51.96 ± 0.88 | **53.78 ± 1.12** | +1.8 |
| Beauty | 48.18 ± 1.28 | **51.22 ± 1.20** | +3.0 |

完整诊断：[`keepall_f1_eval_bug.md`](keepall_f1_eval_bug.md)。

---

## 指标定义

- **三元组 F1（集合式）**：句内解码三元组集合 \(\hat{Y}\) 对 gold \(Y\)，P/R/F1 按精确集合匹配，测试集 micro 平均。
- **keepall F1（默认）**：解码保留全部合法隐式配对（缺陷已修）下的三元组 F1。
- **legacy F1 / original F1**：原提前 `break` 行为下的同一指标，仅供对照历史数字。

除特别说明外，本仓库 `results/` 与 README 的数字均为 **keepall F1**。

---

## 主表（keepall F1，五种子均值 ± 样本标准差）

| 数据集 | P | R | F1 |
|--------|------:|------:|------:|
| Electronics | 55.18 ± 0.78 | 53.53 ± 1.17 | **54.33 ± 0.44** |
| Fashion | 54.94 ± 0.74 | 57.00 ± 0.85 | **55.95 ± 0.42** |
| Home | 52.00 ± 2.96 | 55.89 ± 2.22 | **53.78 ± 1.12** |
| Beauty | 50.99 ± 2.40 | 51.60 ± 2.73 | **51.22 ± 1.20** |
| **Macro F1** | | | **53.82** |

协议：α=0.15，K=20，T=10，lr=5e-4（DeBERTa 2e-5），wd=0，batch 2×2，60 epoch；seeds `{0,1,42,49,1000}`。逐种子：[`../results/per_seed_keepall.md`](../results/per_seed_keepall.md)。

## 目录结构

| 路径 | 内容 |
|------|------|
| `code/` | 训练与评测；默认 `utils.py` = keepall；`utils_legacy_break.py` = 旧行为 |
| `configs/standard_5seeds.yaml` | 冻结超参 |
| `docs/` | 缺陷报告、快速开始、模型卡（中文） |
| `results/` | 主表与逐种子数字 |
| `pred_cache/` | 前向缓存（改 Metric 时 CPU 重算） |
| `data/README.md` | 数据布局（DMASTE / DeBERTa 不随包分发） |

## 权重

20 个标准套权重（4 域 × 5 种子）托管在 Hugging Face：<https://huggingface.co/lilinaty/cuc-zc-IAGD>（`checkpoints/` 下），每颗含 `berttriplet.pt`、`run_config.json`、`dual_f1.json`。

## 一分钟评测

```bash
cd code
python eval_f1.py \
  --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --data_prefix ../data/DM \
  --bert_model_path ../data/local/deberta-v3-base
```

更多（环境、训练、CPU 重算）见 [`QUICKSTART.md`](QUICKSTART.md) 与 [`RELEASE_zh.md`](RELEASE_zh.md)。

## 许可与数据

代码许可待定。DMASTE、LLM cue 特征与 DeBERTa 权重不随包分发，须遵守各自条款（[`../data/README.md`](../data/README.md)）。
