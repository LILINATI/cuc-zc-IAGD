# 代码（复制自 retune，非迁移）

| 文件 | 说明 |
|------|------|
| `main.py` `model.py` `data.py` `prepare_vocab.py` | 训练 / 数据 |
| `utils.py` | **默认 Metric：keepall**（无隐式 `break`） |
| `utils_legacy_break.py` | 原提前 `break` 行为，仅对照 |
| `eval_f1.py` | 单权重双协议评测；支持 `--save_cache` / `--from_cache` |
| `*_ref.py` | 历史双评脚本副本，供对照 |

预测缓存说明：`../docs/pred_cache.md`。  
F1 错误说明：`../docs/keepall_f1_eval_bug.md`。
