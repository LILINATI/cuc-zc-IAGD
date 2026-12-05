# Model card（标准套 IAGD）

## 模型概况

| 项 | 内容 |
|----|------|
| 名称 | IAGD（LLM-Guided Implicit-Augmented Graph Diffusion） |
| 任务 | Aspect Sentiment Triplet Extraction（显式 + 隐式） |
| 数据 | DMASTE：Electronics / Fashion / Home / Beauty |
| 骨干 | DeBERTa-v3-base |
| 发布套件 | 同一超参 × 5 种子 × 4 域（共 20 个 `berttriplet.pt`） |

论文题名（投稿稿）：*IAGD: An LLM-Guided Implicit-Augmented Graph Diffusion Model for Aspect Sentiment Triplet Extraction*（Neurocomputing 审稿稿 NEUCOM-D-26-14292）。正式 DOI / 引用串待录用后写入 `CITATION.cff`。

## 预期用途

- 复现 DMASTE 上的标准套 keepall 主表  
- 对照 legacy（提前 `break`）与 keepall 评测差异  
- 在相同解码协议下与其他 ASTE 系统比较  

## 超参（冻结）

见 [`../RELEASE.md`](../RELEASE.md) / [`../configs/standard_5seeds.yaml`](../configs/standard_5seeds.yaml)：  
α=`0.15`，K=`20`，T=`10`，lr=`5e-4`，bert_lr=`2e-5`，wd=`0`，batch `2×2`，60 epoch。

## 评测指标

- **默认**：集合式三元组 F1，**keepall** 解码（隐式阶段不提前 `break`）  
- **对照**：`legacy` / `original`（历史脚本行为）  
- 说明文档：[`keepall_f1_eval_bug.md`](keepall_f1_eval_bug.md)

## 主表（keepall，五种子均值 ± 样本标准差）

| Dataset | P | R | F1 |
|---------|------|------|------|
| Electronics | 55.18 ± 0.78 | 53.53 ± 1.17 | 54.33 ± 0.44 |
| Fashion | 54.94 ± 0.74 | 57.00 ± 0.85 | 55.95 ± 0.42 |
| Home | 52.00 ± 2.96 | 55.89 ± 2.22 | 53.78 ± 1.12 |
| Beauty | 50.99 ± 2.40 | 51.60 ± 2.73 | 51.22 ± 1.20 |
| Macro F1 | | | 53.82 |

逐种子：[`../results/per_seed_keepall.md`](../results/per_seed_keepall.md)。

## 权重文件

下载地址（公开，无需 token）：**<https://huggingface.co/lilinaty/cuc-zc-IAGD>**，目录 `checkpoints/{electronics,beauty,fashion,home}/seed<id>/`。

每颗 `checkpoints/<domain>/seed<id>/`：

- `berttriplet.pt` — 参数  
- `run_config.json` — 训练快照  
- `dual_f1.json` — legacy / keepall 双分  
- `model_card_stub.json` — 机器可读摘要  

## 局限与风险

- 依赖离线 LLM cue / `llm_feature`；换 cue 生成管线需重训或重提特征。  
- keepall 与部分历史论文数字不可直接横比（协议不同）。  
- DMASTE 与 DeBERTa、cue 特征的再分发须遵守各自许可（本包默认不捆绑大数据）。  

## 伦理

面向公开评论情感三元组抽取；不含个性化用户画像训练目标。使用方应遵守数据源许可与平台条款。
