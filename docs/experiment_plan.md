# 实验方案：SigLIP 2 × NCT-CRC

> 精简公开版。环境安装、数据/权重下载与逐条命令见根目录 [`README.md`](../README.md)；脚本清单见 [`code/nctcrc_exp/README.md`](../code/nctcrc_exp/README.md)。

## 1. 目标与问题

用 SigLIP 2 的官方预训练权重，在 NCT-CRC 组织病理数据上走「零样本 → 线性探测 → LoRA → 全参」四级阶梯（不做从零预训练），回答三个问题：

1. **零样本**：B/16-224 与 So400M-384 谁更强？标签文本（全称 vs 缩写）和提示词模板数量影响多大？
2. **微调增益**：每上一级（L0 → L1 → L2 → L3）涨多少？收益是否随模型规模变化？
3. **分类头**：保持文本对齐的文本原型头（`--head text`）与普通线性头（`--head linear`）差多少？

## 2. 数据与评测集

| 清单 | 内容 | 用途 |
|---|---|---|
| `train.csv` | NCT-CRC-HE-100K 全量 100,000 张 | 训练 / 抽特征 |
| `dev.csv` | CRC-VAL-HE-7K 分层 10%（718 张，seed 0） | 选 epoch / 选 C / 选提示词 |
| `test.csv` | CRC-VAL-HE-7K 其余 90%（6,462 张） | 只在最终评一次 |
| `val_all.csv` | CRC-VAL-HE-7K 全量 7,180 张 | 与文献 7K 数字对照，不参与选择 |

- 9 类、每类计数见根目录 README；训练集与验证集类别比例不同（验证集里 DEB 仅 339 张），所以**以 Balanced Accuracy 为主指标**。
- dev/test 划分固定（`prepare_manifest.py --val-frac 0.1 --seed 0`）；多个 seed 的实验只改 `finetune.py --seed`，不重切数据。
- `val_all.csv` 只在定稿时用 `eval_ckpt.py` 评一次。

## 3. 模型

| 短名 | HF repo | 视觉塔宽度 | 输入分辨率 | 角色 |
|---|---|---|---|---|
| `siglip2-base-patch16-224` | `google/siglip2-base-patch16-224` | 768 | 224 | 主实验（B/16） |
| `siglip2-so400m-patch14-384` | `google/siglip2-so400m-patch14-384` | 1152 | 384 | 主实验（So400M-384） |
| `siglip2-so400m-patch14-224` | `google/siglip2-so400m-patch14-224` | 1152 | 224 | 可选：区分架构增益与分辨率增益 |

微调阶段**始终冻结文本塔**（含 256k 词表嵌入），只训练视觉塔以及分类头；文本原型在训练前算一次并存为 buffer。

## 4. 四级实验阶梯

| 级别 | 训练什么 | 单卡显存（24 GB 级） | 脚本 |
|---|---|---|---|
| **L0 零样本** | 不训练；`logits_per_image` 按类对模板取平均后 argmax | 3–6 GB（bs 32） | `zeroshot.py` |
| **L1 线性探测** | 冻结视觉塔抽 pooled 特征 → L2 归一化 → `LogisticRegression`；`C ∈ {0.01, 0.1, 1, 10, 100}` 在 dev 上按 BAcc 选 | 2–8 GB | `extract_features.py` + `linear_probe.py` |
| **L2 LoRA** | 视觉塔 `q_proj, k_proj, v_proj, out_proj, fc1, fc2` 挂 LoRA（r=16, α=32, dropout 0.05）；文本塔冻结 | B/16 4–6 GB；So400M-384 8–11 GB（加 `--grad-checkpoint`） | `finetune.py --mode lora` |
| **L3 全参** | 视觉塔全参微调；文本塔冻结 | B/16 7–10 GB（bs 64，无需 checkpoint）；So400M-384 14–18 GB（`--bs 16 --grad-accum 4 --grad-checkpoint`） | `finetune.py --mode full` |

LoRA 与全参都跑两种分类头（`--head text|linear`）。显存紧张时可加 `--optimizer adamw8bit`（需 bitsandbytes）。

## 5. 分类头

- **`text`（主线，默认）**：冻结文本塔把 9 个类别编码成 `[9, D]` 原型（6 条模板的文本嵌入取平均后 L2 归一化），

  `logits = exp(log_scale) · cos(img_feat, proto) + bias`

  `log_scale`、`bias` 可学，初值取模型自身的 `logit_scale` / `logit_bias`；交叉熵损失。相比线性头，微调后仍保留文本对齐、可换提示词做零样本。
- **`linear`**：`nn.Linear(D, 9)` 接在 pooled 图像特征上，作为 `text` 头的对照，也相当于 L1 的"可训练头版"。

正确性由 `verify_heads.py` 保证：单模板下 `TextPrototypeHead` 的 logits 与官方 `logits_per_image` 逐元素一致（`max|diff| < 0.05`，argmax 100% 一致）。

## 6. 提示词与标签文本

- 标签文本两套：`--label-style full`（如 `adipose tissue`）与 `abbrev`（如 `adi`），对照见 README 类别表；全部小写。
- 6 条模板（`common.py:TEMPLATES`）：`a photo of {}` / `a histopathology image of {}` / `an h&e stained tissue image of {}` / `a microscopic image of {} in colorectal tissue` / `a colon tissue patch showing {}` / `a pathology image showing {}`。
- 零样本模板模式：`multi`（6 模板）、`single`（第 1 条）、`raw`（只喂类别名）。
- **口径提示**：`zeroshot.py` 的多模板是"各模板分别算 logits 再按类平均"；`finetune.py --head text` 的原型是"模板嵌入先平均再归一化"。单模板下两者等价；多模板下略有差别，属已知口径差异。

## 7. 训练设置（默认值，均可用参数覆盖）

| 项 | 值 |
|---|---|
| 优化器 | AdamW（wd 0.05；bias / LayerNorm / head 为 0 衰减） |
| 学习率 | 主干：LoRA 2e-4、全参 2e-5；head：1e-3；cosine，warmup 5% |
| batch | B/16 全参 bs 64；So400M-384 全参 `--bs 16 --grad-accum 4`（等价 64）；LoRA 两个模型 bs 64 |
| 精度 | 主干 fp32 + `autocast(bf16)`；梯度裁剪 1.0 |
| epoch | 10（按 dev BAcc 保存 `best.pt`） |
| 增广 | 仅镜像 / 翻转 / 90° 旋转（不做颜色抖动，H&E 染色颜色有语义）；`--no-aug` 可关 |
| 不平衡 | 默认 `--class-weight inv`（类别逆频率加权交叉熵）；可选 `--balanced-sampler`（二选一） |
| 随机种子 | 最终矩阵 0 / 1 / 2 |

## 8. 模型选择与报告口径

- **选择只看 dev**：选 epoch、选 `C`、选提示词都用 `dev.csv`；`test.csv` 在训练结束、加载 `best.pt` 后只评一次。
- **指标**：Acc、Balanced Acc、macro-F1、per-class recall 同报；以 Balanced Acc 为主。3 seeds 报 mean ± std。
- dev 中 DEB 约 34 张，BAcc 会抖，这是预期现象，用多 seed 均值压噪声。
- `best.pt` 只存可训练参数（LoRA / 视觉塔 / head），bf16，体积远小于完整模型。

## 9. 实验矩阵

| # | 模型 | 方法 | Head | 关键设置 | 状态 |
|---|---|---|---|---|---|
| 1 | B/16-224 | L0 零样本 | — | full × multi | 待运行 |
| 2 | B/16-224 | L0 零样本 | — | abbrev × multi（标签文本消融） | 待运行 |
| 3 | So400M-384 | L0 零样本 | — | full × multi | 待运行 |
| 4 | So400M-384 | L0 零样本 | — | abbrev × multi | 待运行 |
| 5 | B/16-224 | L1 线性探测 | linear | `C` 在 dev 上选 | 待运行 |
| 6 | So400M-384 | L1 线性探测 | linear | 同上 | 待运行 |
| 7 | B/16-224 | L2 LoRA r16 | text | bs 64 | 待运行 |
| 8 | B/16-224 | L2 LoRA r16 | linear | 头对照 | 待运行 |
| 9 | B/16-224 | L3 全参 | text | bs 64 | 待运行 |
| 10 | So400M-384 | L2 LoRA r16 | text | bs 64 + `--grad-checkpoint` | 待运行 |
| 11 | So400M-384 | L3 全参 | text | bs 16 + accum 4 + `--grad-checkpoint` | 待运行 |
| 12 *(可选)* | So400M-224 | L0 / L3 | text | 同分辨率对照 | 待运行 |

- **最小完整集**：#1、#2、#5、#7、#9（B/16 全阶梯）。
- **完整矩阵**：#1–#11，seed 0 跑通后对关键组补 seeds 1/2。
- 零样本消融可加 `--template-mode single` / `raw` 对照模板与提示词增益。

## 10. 预期产物

- `$SIGLIP_HOME/work/nctcrc/results/*.json`：零样本与线性探测结果（含完整配置与 per-class recall）。
- `$SIGLIP_HOME/runs/<exp>/`：`best.pt`、`log.jsonl`、`summary.json`、`val_all.json`。
- 汇总表 `finetune_matrix.md`：行 = 模型 × 方法，列 = Acc / BAcc / macro-F1（3 seeds mean±std）+ 单卡耗时与峰值显存。
- 以上结果产出后回填到根目录 README 的[实验矩阵](../README.md#实验矩阵)一节。

## 11. 实现口径备忘

1. 官方前向 `logits_per_image = exp(logit_scale) · cos(img, txt) + logit_bias`；`logits_per_image` 已含 bias，按模板平均时不要重复加。
2. 文本侧统一 `padding="max_length"`、`truncation=True`、`max_length=64`；图像归一化（mean = std = 0.5）由 `AutoProcessor` 处理。
3. 单标签 argmax 即可（sigmoid 单调等价）；概率 / 阈值 / 多标签时须对 logits 做 sigmoid。
4. `--grad-checkpoint` 开启失败或未检测到生效会直接退出，不静默继续。
5. 每个脚本开跑即建 `RunMeter`，结束时打印并写入 `run` 字段（总耗时、峰值显存、主机内存峰值、GPU 型号），逐轮显存记录在 `log.jsonl`。
6. 全部脚本的 `--model` 接受本地权重目录或 HF repo id；`prepare_manifest.py` 递归查找解压目录，多一层目录也能容忍。

## 12. 可选扩展（不在当前矩阵内）

| 方向 | 说明 |
|---|---|
| ROCOv2 图文检索微调 | 把分类扩到 SigLIP 原生的 sigmoid 检索目标；可变纵横比可顺带测 NaFlex |
| MedSigLIP-448 | 医疗领域底座 vs 通用底座的同矩阵对照（需申请模型访问权限） |
| 文本侧改进 | 提示词 / 否定词 / 长文本原型构造，直接复用 `--head text` 与现有矩阵 |
| NaFlex | 可变分辨率与长文本推理 / LoRA |
| MedMNIST+ | 多个小数据集上验证结论不是 NCT-CRC 特例 |
| MIMIC-CXR | 放射报告数据，体量大且需认证，暂不纳入 |
