# 开源发布清单（Step 0 → 公开仓）

本目录仍是 **IMGCN 内整理区**。推 GitHub / Hugging Face 前按下列勾选。

## 已就绪（本包内）

- [x] 冻结超参与种子：`RELEASE.md`、`configs/standard_5seeds.yaml`
- [x] keepall 说明：`docs/keepall_f1_eval_bug.md`
- [x] 代码副本：`code/`（默认 Metric = keepall）
- [x] 标准套 20 权重 + `dual_f1.json`
- [x] 主表 / 逐种子结果：`results/`
- [x] 数据布局说明：`data/README.md`（不整包复制 65GB）
- [x] pred_cache 设计：`docs/pred_cache.md`（标准套 cache 仍待 GPU 空闲时灌入）
- [x] 依赖草稿：`requirements.txt`
- [x] 快速开始 / model card：`docs/QUICKSTART.md`、`docs/MODEL_CARD.md`

## 公开前待办

- [ ] 选定 **LICENSE**（代码与权重分开写清；权重是否允许商用）
- [ ] 录用后补 **CITATION.cff** / BibTeX（题名已在 model card）
- [ ] 确认 **DMASTE / llm_feature / DeBERTa** 再分发条款；HF 数据集卡与模型卡交叉链接
- [ ] 从整理区 **剥离本机绝对路径**（脚本里的 SSH、硬编码 `/media/...`）
- [ ] `scripts/sync_beauty_checkpoints.sh` 等内部同步脚本改为「可选维护者工具」或移出公开树
- [ ] 灌满 `pred_cache/standard_5seeds/` 并更新 `pred_cache/INDEX.md` 状态
- [ ] 最小 CI：`eval_f1.py --from_cache` 对 1 个 seed 冒烟（有 cache 后）
- [ ] README 对外版：英文摘要 + 安装 / 评测 / 引用（可保留中文详述在 `docs/`）
- [ ] 清洗 `code/` 中调试打印、死代码、本机路径默认值

## 建议拆仓

| 产物 | 建议托管 |
|------|----------|
| 代码 + configs + docs + results 数字 | GitHub |
| `berttriplet.pt` × 20 | Hugging Face Model |
| pred_cache（可选） | HF 小仓或 Release Asset |
| DMASTE 原文 / feature | 仅链接官方来源，或获授权后另建 Dataset 卡 |

## 相关整理区

四开源基线（BMRC / BART-ABSA / GAS / Span-ASTE）的超参、seed0 结果与 pred 缓存见同级目录 [`../baseline_release/`](../baseline_release/)。
