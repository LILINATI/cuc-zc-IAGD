# IAGD 开源整理区（`iagd_release`）

**IAGD**：LLM-Guided Implicit-Augmented Graph Diffusion，用于 DMASTE 上的方面–观点–情感三元组抽取（显式 + 隐式）。

本目录是从 IMGCN 工作区**复制**出的发布草稿（Step 0）：不迁移、不删除原实验。目标是一套可对外的 **代码 + 标准套权重清单 + keepall 评测协议 + 主表数字**。

## 先读

| 文档 | 内容 |
|------|------|
| [`docs/keepall_f1_eval_bug.md`](docs/keepall_f1_eval_bug.md) | 隐式 F1 提前 `break` 的诊断与 keepall 修正（**必读**） |
| [`RELEASE.md`](RELEASE.md) | 冻结超参 / 种子 / 权重来源 |
| [`docs/QUICKSTART.md`](docs/QUICKSTART.md) | 环境、评测、训练一例 |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | 模型卡摘要 |
| [`docs/OPEN_SOURCE_CHECKLIST.md`](docs/OPEN_SOURCE_CHECKLIST.md) | 推 GitHub / HF 前清单 |
| [`results/main_table_keepall.md`](results/main_table_keepall.md) | keepall 主表 |

## 主表（keepall，五种子均值）

| Dataset | P | R | F1 |
|---------|------|------|------|
| Electronics | 55.18 ± 0.78 | 53.53 ± 1.17 | **54.33 ± 0.44** |
| Fashion | 54.94 ± 0.74 | 57.00 ± 0.85 | **55.95 ± 0.42** |
| Home | 52.00 ± 2.96 | 55.89 ± 2.22 | **53.78 ± 1.12** |
| Beauty | 50.99 ± 2.40 | 51.60 ± 2.73 | **51.22 ± 1.20** |
| Macro F1 | | | **53.82** |

逐种子：[`results/per_seed_keepall.md`](results/per_seed_keepall.md)。  
配置：α=0.15，K=20，T=10，wd=0，seeds `{0,1,42,49,1000}`。

## 布局

| 路径 | 内容 |
|------|------|
| `code/` | 训练与评测；默认 `utils.py` = **keepall**；`utils_legacy_break.py` = 旧行为 |
| `configs/standard_5seeds.yaml` | 主表超参 |
| `checkpoints/<domain>/seed*/` | 20 个标准套权重 + `dual_f1.json` |
| `data/` | 布局说明；DMASTE / DeBERTa 用软链挂接（不整包复制） |
| `results/` | 主表与逐种子数字 |
| `pred_cache/` | 前向缓存归档（改 Metric 时免 GPU） |
| `scripts/` | 挂数据、灌权重、灌/读 pred_cache |
| `requirements.txt` | Python 依赖草稿 |

## 一分钟评测

```bash
cd iagd_release
bash scripts/link_local_data.sh
pip install -r requirements.txt   # 或使用已有含 torch/transformers 的环境

cd code
python eval_f1.py \
  --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --data_prefix ../data/DM \
  --bert_model_path ../data/local/deberta-v3-base
```

默认写出 legacy / keepall 双分到该权重目录的 `dual_f1.json`。更多步骤见 [`docs/QUICKSTART.md`](docs/QUICKSTART.md)。

## 评测协议

- **默认 keepall**：隐式匹配不提前 `break`，与集合式三元组 F1 一致。  
- **legacy**：历史脚本行为，仅用于对照旧数字。  
详情与数量级抬升见 [`docs/keepall_f1_eval_bug.md`](docs/keepall_f1_eval_bug.md)。

## 与 GitHub / Hugging Face

- **GitHub**：以本目录 `code/` + `configs/` + `docs/` + `results/`（数字）为起点，按 checklist 去本机路径与内部脚本。  
- **Hugging Face**：上传 `checkpoints/`；数据与 backbone 按许可另链。  
- **LICENSE / CITATION**：尚未选定；见 checklist。

## 许可与数据

代码许可待定。DMASTE、LLM cue 特征与 DeBERTa 权重**不默认捆绑**；使用与再分发须遵守各自条款（[`data/README.md`](data/README.md)）。
