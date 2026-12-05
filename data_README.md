# 数据布局（Step 0）

本发布草稿**不整包复制** DMASTE（约 65GB）与 DeBERTa 权重，避免重复占盘。  
评测 / 训练时通过软链接或环境变量指向本机已有数据。

## 期望目录

```
iagd_release/data/
  DM/
    electronics/{train,dev,test}.json  + llm_feature/
    fashion/...
    home/...
    Beauty/...
  local/deberta-v3-base/   # Hugging Face microsoft/deberta-v3-base
```

## 本机一键挂接（推荐）

在 `iagd_release/` 下执行：

```bash
bash scripts/link_local_data.sh
```

该脚本会把：

- `../data/DM` → `data/DM`
- `../retune/core/local/deberta-v3-base` → `data/local/deberta-v3-base`

（若目标已存在则跳过。）

## 许可

上传 GitHub / Hugging Face 前须单独确认 DMASTE 与 cue/feature 的再分发条款；本 Step 0 仅整理布局与说明。
