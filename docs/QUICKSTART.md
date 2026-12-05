# 快速开始

默认评测协议是 **keepall**（见 [`keepall_f1_eval_bug.md`](keepall_f1_eval_bug.md)）。  
冻结超参见 [`../RELEASE.md`](../RELEASE.md) 与 [`../configs/standard_5seeds.yaml`](../configs/standard_5seeds.yaml)。

## 0. 环境与数据

```bash
cd iagd_release
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/link_local_data.sh          # 或按 data/README.md 自备 DM + DeBERTa
# 权重（HF 公开，无需 token）：
huggingface-cli download lilinaty/cuc-zc-IAGD \
  --include "checkpoints/*" --local-dir .     # 约 14 GB
# 或只下所需域，例如：
huggingface-cli download lilinaty/cuc-zc-IAGD \
  --include "checkpoints/electronics/*" --local-dir .
```

需要：

- `data/DM/<domain>/{train,dev,test}.json` 与对应 `llm_feature/`（Beauty 数据目录为 `data/DM/Beauty`，HF 权重目录为小写 `beauty`）
- `data/local/deberta-v3-base/`（`microsoft/deberta-v3-base`）
- `checkpoints/<domain>/seed*/berttriplet.pt`（复现主表时）

## 1. 评测一个权重（双协议）

```bash
cd code
python eval_f1.py \
  --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --data_prefix ../data/DM \
  --bert_model_path ../data/local/deberta-v3-base
```

写出 `dual_f1.json`：`original` = legacy break，`keepall` = 默认协议。

## 2. 只重算 F1（有 pred_cache 时，CPU）

```bash
# 先灌缓存（需 GPU，一次性）
bash scripts/dump_pred_cache_standard5.sh

cd code
python eval_f1.py --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --cache_path ../pred_cache/standard_5seeds/electronics/seed0/pred_cache_test.pt \
  --from_cache
```

## 3. 训练一个标准套种子（示例）

与主表一致的超参（勿用 `main.py` 里过时的 argparse 默认值）：

```bash
cd code
python main.py \
  --mode train \
  --dataset electronics \
  --seed 0 \
  --prefix ../data/DM/ \
  --model_dir ../checkpoints/electronics/seed0/ \
  --bert_model_path ../data/local/deberta-v3-base \
  --external_feature_dir ../data/DM/electronics/llm_feature \
  --batch_size 2 \
  --accumulation_steps 2 \
  --epochs 60 \
  --learning_rate 5e-4 \
  --bert_lr 2e-5 \
  --weight_decay 0.0 \
  --emb_dropout 0.5 \
  --noise_scale 0.03 \
  --topk 20 \
  --ppr_alpha 0.15 \
  --diffusion_iter 10 \
  --use_implicit_enhancement true \
  --use_hybrid_diffusion true
```

四域 × 五种子完整列表见 `RELEASE.md`。训完用 §1 的 `eval_f1.py` 出 keepall 分数。

## 4. 对照主表

| 产物 | 路径 |
|------|------|
| 均值主表 | `results/main_table_keepall.md` |
| 逐种子 | `results/per_seed_keepall.md` |
| 机器可读 | `results/main_table_keepall.json` |
