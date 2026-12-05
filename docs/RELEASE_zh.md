# IAGD 开源整理 · Step 0 冻结清单

本目录是从 `IMGCN` 工作区**复制**出来的发布草稿（不迁移、不删除原实验）。  
围绕 **标准套主表**：同一超参 × 五种子 × 四域。

## 冻结配置（唯一真相）

| 项 | 值 |
|----|-----|
| domains | `electronics`, `fashion`, `home`, `beauty` |
| seeds | `0`, `1`, `42`, `49`, `1000` |
| ppr_alpha (γ) | 0.15 |
| topk (K) | 20 |
| diffusion_iter (T) | 10 |
| learning_rate | 5e-4 |
| bert_lr | 2e-5 |
| weight_decay | 0 |
| batch_size / accumulation_steps / epochs | 2 / 2 / 60 |
| emb_dropout / noise_scale | 0.5 / 0.03 |
| use_implicit_enhancement / use_hybrid_diffusion | true / true |
| backbone | DeBERTa-v3-base（权重不入库，见 `data/README.md`） |
| 评测默认 | **keepall**（见 `docs/keepall_f1_eval_bug.md`） |

**不要**与旧 yaml 中的 seed `2023` 或精英扫参种子混用。

## 目录

```
iagd_release/
  docs/
    keepall_f1_eval_bug.md      # F1 错误说明（必读）
    QUICKSTART.md               # 安装 / 评测 / 训练一例
    MODEL_CARD.md
    OPEN_SOURCE_CHECKLIST.md    # 公开仓前待办
    pred_cache.md
  RELEASE.md                    # 本文件
  README.md
  requirements.txt
  code/                         # 干净训练 + 评测（复制）
  configs/standard_5seeds.yaml
  results/                      # 主表 + 逐种子 keepall 数字
  checkpoints/<domain>/seed<id>/
  data/README.md                # 数据集布局说明（大数据不整包复制）
  pred_cache/                   # 前向缓存归档（可选）
  scripts/                      # 整理/校验辅助
```

## 权重来源（复制自）

| 域 | 源路径 |
|----|--------|
| electronics / fashion / home | `retune/runs/main_5seeds_20261127_122944/<domain>/seed*/` |
| Beauty | 远程 `…/runs/beauty_main5_20261203/Beauty/seed*/` → 同步到本目录（本地目录名用小写 `beauty`，HF 同步） |

每颗目录含：`berttriplet.pt`、`run_config.json`、可选 `dual_f1.json` / `training_metrics_*.json`。

## 主表（keepall，五种子均值）

见 `results/main_table_keepall.json` / `.md`。  
逐种子 keepall / legacy：`results/per_seed_keepall.md`（由 `per_seed_keepall.json` 生成）。

## 公开状态

仍为工作区内整理草稿。推送前完成 `docs/OPEN_SOURCE_CHECKLIST.md`（LICENSE、引用、数据条款、去本机路径等）。
