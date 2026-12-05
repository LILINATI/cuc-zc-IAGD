# 预测缓存（快速重算 F1）

模型前向（GPU）占评测大部分时间；`Metric` / keepall vs legacy 只吃解码结果。  
因此把测试集上的 **argmax 网格预测** 缓存下来，改解码规则时可秒级重算。

## 缓存内容

文件默认：`checkpoints/<domain>/seed<id>/pred_cache_test.pt`

| 字段 | 含义 |
|------|------|
| `preds` | 模型输出标签网格（已 argmax） |
| `labels` | gold 网格 |
| `lengths` / `sens_lengths` / `token_ranges` | Metric 所需对齐信息 |
| `meta` | dataset / seed / α / T / model_dir |

**不含**完整 logits（体积太大）；若以后要温度/阈值实验，再另存 soft 缓存。

## 用法

```bash
# 第一次：跑模型并写缓存
cd iagd_release/code
python eval_f1.py --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --save_cache

# 之后：只读缓存重算（可反复改 utils.py）
python eval_f1.py --dataset electronics --seed 0 \
  --model_dir ../checkpoints/electronics/seed0 \
  --from_cache
```

批量重算（需已有 cache）：

```bash
bash scripts/score_from_cache.sh
```

## 注意

- 换权重、换测试集、换 α/T 推理覆盖后须 **重建** cache。  
- `--from_cache` 不需要 GPU，也不读 `berttriplet.pt` 做前向（仍要有 `model_dir` 路径约定）。  
- 当前 20 个标准套目录里若还没有 `pred_cache_test.pt`，需要有 GPU 时跑一遍 `--save_cache` 生成。
