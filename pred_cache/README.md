# 预测缓存库（快速验证）

本目录**只存模型前向后的解码输入**（`pred_cache_test.pt` 及索引），用于：

- 改 Metric / keepall vs legacy 时**不必重新过 GPU**
- 按实验类型归档，避免和 `checkpoints/` 里的权重混在一起
- 开源前本地快速对账主表数字

权重仍在 `../checkpoints/`；这里是「实验结果的可重算中间量」。

## 目录约定

```
pred_cache/
  README.md                 # 本说明
  INDEX.md                  # 有哪些缓存、对应哪次实验（自动/手维）
  standard_5seeds/          # 标准套主表：4 域 × 5 seed
    electronics/seed0/pred_cache_test.pt
    ...
  # 以后可加：
  # wd_ablate/              # weight_decay 消融
  # beauty_elite/           # 精英种子批
  # custom/<tag>/           # 临时实验
```

每个叶子目录与 checkpoint 对齐：`<domain>/seed<id>/pred_cache_test.pt`。

可选同目录放一小份 `meta.json`（dataset / seed / α / T / 源 checkpoint 路径 / 生成时间）。

## 缓存里有什么

见 `../docs/pred_cache.md`。核心是：

| 字段 | 用途 |
|------|------|
| `preds` | argmax 后的标签网格 |
| `labels` | gold 网格 |
| `lengths` / `sens_lengths` / `token_ranges` | Metric 对齐 |

**不存**完整 logits、不存优化器状态。

## 怎么用

### 写入（需 GPU，对标准套）

```bash
cd /media/nerf/linux/SFZH/zc/IMGCN/iagd_release
bash scripts/dump_pred_cache_standard5.sh
```

脚本对每个 `checkpoints/<dom>/seed*` 跑 `eval_f1.py --save_cache`，并把 cache **复制/硬链**到本目录的 `standard_5seeds/`。

### 只重算 F1（CPU）

```bash
cd code
python eval_f1.py --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --cache_path ../pred_cache/standard_5seeds/electronics/seed0/pred_cache_test.pt \
  --from_cache
```

或批量：

```bash
bash scripts/score_from_pred_cache_lib.sh standard_5seeds
```

## 实验类型归档规则

| 子目录 | 含义 | 何时建 |
|--------|------|--------|
| `standard_5seeds` | 主表冻结超参 × seeds `{0,1,42,49,1000}` | Step 0 主路径 |
| `wd_ablate_*` | weight_decay 等扫参（按需） | 开扫时再建 |
| `custom/<name>` | 一次性验证 | 临时 |

新增类型时：建同名子目录 + 在 `INDEX.md` 加一行（用途、超参、种子、生成命令）。

## 与 checkpoints 的关系

- `checkpoints/.../pred_cache_test.pt`：评测脚本的默认旁路缓存（可有可无）
- `pred_cache/<experiment>/...`：**归档库**，按实验类型保留，便于换机 / 开源打包「快速验证包」

推荐：归档库为真相；checkpoint 旁可硬链同一文件。

## 注意

- 换权重、换测试集、改推理 α/T 后必须**重建**对应实验目录下的 cache。  
- 大文件：标准套约 20 份；勿把无关消融全塞进 `standard_5seeds`。  
- Git：默认不提交 `*.pt`（见仓库 `.gitignore`）；HF 可另传「pred-cache」小仓。
