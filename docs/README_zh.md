# IAGD 中文说明（README_zh）

英文主文档见仓库根 [`README.md`](../README.md)。本页为对应中文版。

**论文**：*IAGD: An LLM-Guided Implicit-Augmented Graph Diffusion Model for Aspect Sentiment Triplet Extraction*（Chang Zhang, Yuan Zhang, Qiang Zhang 等；Neurocomputing 审稿稿 NEUCOM-D-26-14292）。

IAGD 在 [DMASTE](https://github.com/NJUNLP/DMASTE)（Electronics / Beauty / Fashion / Home 四域）上抽取（方面， 观点， 情感）三元组，**含隐式方面/观点**。骨干 DeBERTa-v3-base；离线 LLM 隐式线索 + 掩码注入 + 稀疏混合图扩散；表填充网格用 `[CLS]`/`[SEP]` 表示隐式槽位。论文协议：4 域 × 5 种子、同一套冻结超参；20 个权重已放 Hugging Face。

---

## ⚠️ 原 DMASTE 体系解码中的一处评测缺陷（及修复）

**出处**。我们的训练/解码栈基于 DMASTE 生态的表填充代码（[NJUNLP/DMASTE](https://github.com/NJUNLP/DMASTE)；隐式网格方案沿承 IERET，Li et al., Neurocomputing 2025, 614:128776）。整理发布时发现其三元组解码（`Metric.find_triplet`，训练指标与测试打分共用）**会静默丢弃正确的隐式预测**，凡经此代码路径评测的模型 F1 均被低估。

**根因**。隐式配对阶段（隐式方面 × 显式观点；显式方面 × 隐式观点）每个隐式槽位只保留第一条成功配对：

```python
break  # 隐式方面通常只匹配一个最佳观点
```

而 DMASTE gold 允许**同一句多条三元组共享一个隐式(NULL)方面、配不同观点**。集合式 F1 要求每条解码正确的三元组都进入 \(\hat{Y}\)；提前 `break` 截断 \(\hat{Y}\) → **召回/F1 系统性偏低**（隐式密集的 Beauty 最明显）。

**修法（keepall）**：仅删除两处 `break`，显式优先、`matched_*` 占用逻辑不变。
- `code/utils.py` — 默认评测/训练 Metric（keepall，已修）
- `code/utils_legacy_break.py` — 原行为，用于复现论文/历史数字
- `code/eval_f1.py` — 同一权重双协议打分（`dual_f1.json`）

**验证**：① 同一套 20 权重 A/B，唯一差异即这两行 `break`；② 5 种子 × 4 域全部同向提升；③ 占用集合与优先级不变，不引入重复计数。

**修复效果**（IAGD 标准套，五种子均值 ± 样本标准差，同一套权重）：

| 域 | 论文 F1（论文协议） | keepall F1（本仓库） | Δ keepall−论文 | 最强基线 F1#1（RRDCL，论文表 4） | Δ keepall−#1 | 次强基线 F1#2（论文表 4） | Δ keepall−#2 |
|----|-------------------:|---------------------:|---:|---:|---:|---:|---:|
| Electronics | 52.50 | **54.33 ± 0.44** | +1.8 | 49.31 | +5.0 | 48.72（DTS） | +5.6 |
| Beauty | 50.66 | **51.22 ± 1.20** | +0.6 | 48.50 | +2.7 | 47.93（DTS） | +3.3 |
| Fashion | 53.86 | **55.95 ± 0.42** | +2.1 | 51.41 | +4.5 | 50.60（IERET） | +5.3 |
| Home | 52.15 | **53.78 ± 1.12** | +1.6 | 51.26 | +2.5 | 50.31（DTS） | +3.5 |
| **Macro** | 52.29 | **53.82** | +1.5 | 50.12 | **+3.7** | 49.39 | **+4.4** |

F1#1/#2 为论文表 4（Beauty↔Fashion 列校正重算后的最新数字）除 IAGD 外各域最大/次大 F1：#1 四域均为 RRDCL；#2 为 DTS（Electronics/Beauty/Home），Fashion 为 IERET（50.60，DTS 50.51）。宏均 #1/#2 为四域算术平均。DTS/IERET 无公开代码，故无重评测数字（重评测的开源基线见下方基线表，其最强 GAS 46.50 仍低于 DTS）。完整 P/R/F1 对照见 [`results/main_vs_paper_vs_baseline.md`](../results/main_vs_paper_vs_baseline.md)。

---

## 指标定义

- **三元组 F1（集合式）**：句内解码三元组集合 \(\hat{Y}\) 对 gold \(Y\)，P/R/F1 按精确集合匹配，测试集 micro 平均。
- **keepall F1（本仓库默认）**：解码保留全部合法隐式配对（缺陷已修）。
- **论文 F1**：论文表格数字（历史提前 `break` 协议产出），保留用于与已发表基线对照。

除特别说明外，本仓库 release 表格数字均为 **keepall F1**。

---

## 主结果

### IAGD（keepall F1，五种子均值 ± 样本标准差）

| 数据集 | P | R | F1 |
|--------|------:|------:|------:|
| Electronics | 55.18 ± 0.78 | 53.53 ± 1.17 | **54.33 ± 0.44** |
| Fashion | 54.94 ± 0.74 | 57.00 ± 0.85 | **55.95 ± 0.42** |
| Home | 52.00 ± 2.96 | 55.89 ± 2.22 | **53.78 ± 1.12** |
| Beauty | 50.99 ± 2.40 | 51.60 ± 2.73 | **51.22 ± 1.20** |
| **Macro F1** | | | **53.82** |

### 开源基线（DMASTE 三元组 F1）

有公开代码的基线（BMRC / BART-ABSA / GAS / Span-ASTE）由官方仓库在我们的设置下重训。下表同时给出论文表 4 的 F1（论文协议）与同一批模型在修复协议（不截断）下的重评测：

| 模型 | 来源 | Electronics | Beauty | Fashion | Home | Macro |
|------|------|------------:|-------:|--------:|-----:|------:|
| Span-ASTE | 论文表 4 | 47.83 | 44.52 | 49.84 | 48.44 | 47.66 |
| Span-ASTE | **重评测（修复协议，5 种子均值）** | 48.08 ± 0.44 | 44.75 ± 1.43 | 49.55 ± 1.32 | 48.36 ± 1.08 | **47.69** |
| GAS | 论文表 4 | 45.20 | 45.52 | 46.36 | 47.08 | 46.04 |
| GAS | **重评测（修复协议，5 种子均值）** | 46.09 ± 0.59 | 44.30 ± 1.67 | 48.40 ± 1.17 | 47.19 ± 0.77 | **46.50** |
| BART-ABSA | 论文表 4 | 44.58 | 40.84 | 43.09 | 40.78 | 42.32 |
| BART-ABSA | **重评测（修复协议，5 种子均值）** | 44.22 ± 1.22 | 42.24 ± 1.54 | 44.49 ± 1.31 | 42.68 ± 1.14 | **43.41** |
| BMRC | 论文表 4 | 41.95 | 44.87 | 38.57 | 41.18 | 41.64 |
| BMRC | **重评测（修复协议，5 种子均值）** | 41.72 ± 0.52 | 38.45 ± 1.10 | 43.39 ± 0.57 | 41.20 ± 0.75 | **41.19** |

论文引用的无代码基线（DTS、IERET、RRDCL、DeepSeek-V3、GPT-4o-mini）不在此重训，见论文原文。

IAGD 对最强开源基线（Span-ASTE，修复协议 Macro）：**47.69 → 53.82（+6.13）**。

---

## 目录结构

| 路径 | 内容 |
|------|------|
| `code/` | 训练与评测；默认 `utils.py` = keepall；`utils_legacy_break.py` = 论文协议 |
| `configs/standard_5seeds.yaml` | 冻结超参 |
| `docs/` | 缺陷报告、快速开始、模型卡（中文） |
| `results/` | 主表与逐种子数字 |
| `pred_cache/` | 前向缓存（CPU 重算） |
| `data/README.md` | 数据布局（DMASTE / DeBERTa 不随包分发） |

## 权重（Hugging Face 可下载）

20 个标准套权重托管在 **<https://huggingface.co/lilinaty/cuc-zc-IAGD>**（已公开，可匿名下载）的 `checkpoints/` 下。

**模型概要：**

| 项 | 值 |
|----|-----|
| 结构 | IAGD = DeBERTa-v3-base 编码器 + LLM 线索掩码注入 + 混合稀疏图扩散 + 10 类表填充头 |
| 参数量 | **186.62 M** |
| 精度/单文件 | FP32，每颗 `berttriplet.pt` ≈ 717 MB |
| 权重清单 | `checkpoints/{electronics,beauty,fashion,home}/seed{0,1,42,49,1000}/`，4 域 × 5 种子 |
| 每颗附带 | `berttriplet.pt`、`run_config.json`、`dual_f1.json`（keepall+legacy F1）、`model_card_stub.json`、`training_metrics_*.json` |
| 训练配置 | 冻结：α=0.15，K=20，T=10，lr 5e-4 / DeBERTa 2e-5，wd 0，batch 2×2，60 epoch |
| 输入 | token 网格 + `llm_feature` 线索向量（768 维），max seq len 512 |
| 输出 | 10 类词对网格 →（方面， 观点， 情感）三元组，`[CLS]`/`[SEP]` 表示隐式 |

**下载示例：**

```bash
# 单颗
huggingface-cli download lilinaty/cuc-zc-IAGD \
  checkpoints/electronics/seed0/berttriplet.pt \
  --local-dir ./ckpt

# 整套（约 14 GB）
huggingface-cli download lilinaty/cuc-zc-IAGD \
  --include "checkpoints/*" \
  --local-dir ./iagd-ckpts
```

Python：`from huggingface_hub import hf_hub_download; hf_hub_download("lilinaty/cuc-zc-IAGD", "checkpoints/electronics/seed0/berttriplet.pt")`；下载后把 `eval_f1.py --model_dir` 指到对应 `checkpoints/electronics/seed0` 目录。注意：权重为整模型 pickle（`torch.load(..., weights_only=False)`）；每颗的 keepall/legacy F1 见 `dual_f1.json`。仓库已公开，无需 token。

## 一分钟评测

```bash
cd code
python eval_f1.py \
  --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --data_prefix ../data/DM \
  --bert_model_path ../data/local/deberta-v3-base
```

更多见 [`QUICKSTART.md`](QUICKSTART.md) 与 [`RELEASE_zh.md`](RELEASE_zh.md)。

## 许可与数据

代码许可待定。DMASTE、LLM cue 特征与 DeBERTa 权重不随包分发，须遵守各自条款（[`../data/README.md`](../data/README.md)）。
