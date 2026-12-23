# SigLIP 2 on NCT-CRC

在 **NCT-CRC-HE-100K / CRC-VAL-HE-7K** 结直肠癌组织病理数据集上，对 **SigLIP 2** 做四级递进的评测与微调：零样本（L0）→ 线性探测（L1）→ LoRA（L2）→ 全参微调（L3），并对比文本原型分类头（text-prototype head）与线性分类头。

> **English**: A PyTorch / Hugging Face `transformers` toolkit for evaluating and fine-tuning [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) on the NCT-CRC-HE-100K / CRC-VAL-HE-7K histopathology datasets — zero-shot, linear probing, LoRA and full fine-tuning, with text-prototype vs. linear heads.

> **说明**：SigLIP 2 官方实现是 JAX/Flax（big_vision），没有官方 PyTorch 微调脚本。本仓库是基于 `transformers` 的独立 PyTorch 实现，模型结构、前向、预处理与权重均来自 `transformers` 的 `SiglipModel` 与官方 HF 权重，**不是官方仓库**。

---

## 目录

- [当前状态](#当前状态)
- [仓库结构](#仓库结构)
- [数据集](#数据集)
- [预训练权重](#预训练权重)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [实验阶梯与脚本](#实验阶梯与脚本)
- [训练设置与评测口径](#训练设置与评测口径)
- [实验矩阵](#实验矩阵)
- [产物格式](#产物格式)
- [文档与致谢](#文档与致谢)

---

## 当前状态

- 代码、环境脚本与实验方案已就绪。
- [实验矩阵](#实验矩阵)中的实测结果**尚未填入**，跑完后更新。
- 数据（约 12 GB zip）与权重（约 6 GB）不入库，见[数据集](#数据集)和[预训练权重](#预训练权重)的获取方式。

## 仓库结构

```
.
├── README.md
├── code/
│   └── nctcrc_exp/                   # 实验脚本（见 code/nctcrc_exp/README.md）
│       ├── env_setup.sh              # 建 conda 环境
│       ├── check_env.py              # 环境 / 模型 API 冒烟
│       ├── prepare_manifest.py       # 生成 train/dev/test/val_all 清单
│       ├── verify_heads.py           # 自检：文本原型头 == 官方前向
│       ├── zeroshot.py               # L0 零样本
│       ├── extract_features.py       # L1 抽特征
│       ├── linear_probe.py           # L1 逻辑回归
│       ├── finetune.py               # L2 LoRA / L3 全参微调
│       ├── eval_ckpt.py              # 用 best.pt 在任意清单上评测
│       ├── download_nctcrc.sh        # 下载并解压 NCT-CRC 两个 zip
│       ├── download_nctcrc_local.sh  # 同上（多线程 + md5 校验）
│       ├── common.py / dataset.py    # 共享工具 / Dataset
│       └── README.md
├── docs/
│   └── experiment_plan.md            # 精简公开版实验方案
├── tools/
│   ├── fetch_weights_curl.sh         # 纯 curl 下载权重（不依赖 pip）
│   ├── fetch_weights_local.sh        # huggingface_hub 下载权重
│   ├── _fetch_one.py                 # 内部辅助
│   ├── check_bundle.py               # 校验 数据 zip / 权重 / 代码 是否齐全
│   └── push_to_server.sh             # 可选：把目录推到一台 Linux 服务器（ssh/scp/tar）
└── .gitignore                        # 忽略 data/、weights/、运行产物等
```

## 数据集

**NCT-CRC**（Kather et al.）是 H&E 染色的结直肠组织病理图像块，共 9 类：

| 目录 / 缩写 | 全称（`--label-style full`） | 缩写文本（`--label-style abbrev`） | NCT-CRC-HE-100K（train） | CRC-VAL-HE-7K（val） |
|---|---|---|---:|---:|
| ADI | adipose tissue | adi | 10,407 | 1,338 |
| BACK | background tissue | back | 10,566 | 847 |
| DEB | debris | deb | 11,512 | 339 |
| LYM | lymphocytes | lym | 11,557 | 634 |
| MUC | mucus | muc | 8,896 | 1,035 |
| MUS | smooth muscle | mus | 13,536 | 592 |
| NORM | normal colon mucosa | norm | 8,763 | 741 |
| STR | cancer-associated stroma | str | 10,446 | 421 |
| TUM | colorectal adenocarcinoma epithelium | tum | 14,317 | 1,233 |
| **合计** | | | **100,000** | **7,180** |

### 获取

来源：Zenodo record [1214456](https://zenodo.org/records/1214456)（只用到标准版 `NCT-CRC-HE-100K.zip` 与 `CRC-VAL-HE-7K.zip`，**不要**用 `NCT-CRC-HE-100K-NONORM.zip`）。

| 文件 | 大小 | MD5 |
|---|---|---|
| `NCT-CRC-HE-100K.zip` | 11.69 GB（11,690,284,003 B） | `6fd702d11df6292bc054397ae038a464` |
| `CRC-VAL-HE-7K.zip` | 0.80 GB（800,276,929 B） | `2fd1651b4f94ebd818ebf90ad2b6ce06` |

任选一种方式下载：

```bash
# 方式 A：脚本（wget 断点续传 + 自动解压）
bash code/nctcrc_exp/download_nctcrc.sh "$SIGLIP_HOME/data/nctcrc"

# 方式 B：脚本（aria2c/curl 多线程 + md5 校验；下载后手动解压）
bash code/nctcrc_exp/download_nctcrc_local.sh "$SIGLIP_HOME/data/nctcrc/raw"
unzip -q NCT-CRC-HE-100K.zip -d "$SIGLIP_HOME/data/nctcrc"
unzip -q CRC-VAL-HE-7K.zip   -d "$SIGLIP_HOME/data/nctcrc"

# 方式 C：浏览器直接下载后解压
```

期望的解压后布局（`prepare_manifest.py` 会递归查找，多一层目录也能容忍）：

```
$SIGLIP_HOME/data/nctcrc/
├── NCT-CRC-HE-100K/{ADI,BACK,DEB,LYM,MUC,MUS,NORM,STR,TUM}/*.tif   # 100,000 张 224×224
└── CRC-VAL-HE-7K/{ADI,BACK,DEB,LYM,MUC,MUS,NORM,STR,TUM}/*.tif     # 7,180 张
```

### 划分

`prepare_manifest.py` 生成四个 CSV 清单（`path,label,label_name`）：

| 清单 | 内容 | 用途 |
|---|---|---|
| `train.csv` | NCT-CRC-HE-100K 全量 100,000 张 | 训练 / 抽特征 |
| `dev.csv` | CRC-VAL-HE-7K 分层 10%（718 张，`--val-frac 0.1 --seed 0`） | 选 epoch / 选 C / 选提示词 |
| `test.csv` | CRC-VAL-HE-7K 其余 90%（6,462 张） | **只在最终评一次** |
| `val_all.csv` | CRC-VAL-HE-7K 全量 7,180 张 | 与文献 7K 数字对照（定稿时评一次） |

> dev/test 划分固定（seed 0）；3 seeds 实验只改 `finetune.py --seed`，不重切 dev/test，保证可比。

## 预训练权重

| 短名 | Hugging Face repo | 大小 | 说明 |
|---|---|---|---|
| `siglip2-base-patch16-224` | `google/siglip2-base-patch16-224` | ~1.50 GB | 主实验（B/16） |
| `siglip2-so400m-patch14-384` | `google/siglip2-so400m-patch14-384` | ~4.54 GB | 主实验（So400M-384） |
| `siglip2-so400m-patch14-224` | `google/siglip2-so400m-patch14-224` | — | 可选对照（同分辨率 224，区分架构与分辨率增益） |

```bash
# 方式 A：huggingface_hub（需已安装 huggingface_hub[cli]）
huggingface-cli download google/siglip2-base-patch16-224 \
    --local-dir "$SIGLIP_HOME/weights/siglip2-base-patch16-224"
huggingface-cli download google/siglip2-so400m-patch14-384 \
    --local-dir "$SIGLIP_HOME/weights/siglip2-so400m-patch14-384"

# 方式 B：纯 curl 脚本（不依赖 pip；默认先走 hf-mirror.com，失败再试 huggingface.co）
bash tools/fetch_weights_curl.sh            # 必需的两个
bash tools/fetch_weights_curl.sh --all      # 追加 So400M-224
bash tools/fetch_weights_curl.sh google/<其他 repo>   # 任选
```

各脚本的 `--model` 既可以传本地目录（`$SIGLIP_HOME/weights/<短名>`，离线可用、推荐），也可以直接传 HF repo id（如 `google/siglip2-base-patch16-224`，需联网）。

## 环境准备

目标环境：Linux + NVIDIA GPU（单卡 24 GB 显存级别即可跑全部配置，如 RTX 3090 / 4090）+ [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 或 Anaconda。

`code/nctcrc_exp/env_setup.sh` 会从零建一个 conda 环境到 `$SIGLIP_HOME/envs/siglip2`（所有缓存、临时目录都落在 `$SIGLIP_HOME` 下）：

```bash
export SIGLIP_HOME=/path/to/siglip2      # 自定义一个存放 环境/数据/权重/产物 的根目录
export HF_HOME=$SIGLIP_HOME/hf
cd code/nctcrc_exp
bash env_setup.sh                        # 首次约 10–20 分钟
```

脚本安装的主要内容：Python 3.11、PyTorch（`cu126` wheel 源）、`transformers>=4.50`、`accelerate`、`peft`、`bitsandbytes`、`scikit-learn>=1.3`、`pandas`、`pillow`、`numpy`、`tqdm`、`huggingface_hub[cli]`。若显卡驱动对应的 CUDA 版本不同，改 `env_setup.sh` 里 `--index-url` 那一行即可（或手动创建环境安装上述包）。

## 快速开始

以下命令均假设 `$SIGLIP_HOME` 已按上节设置，且当前目录为 `code/nctcrc_exp`：

```bash
cd code/nctcrc_exp
export SIGLIP_HOME=/path/to/siglip2
export HF_HOME=$SIGLIP_HOME/hf
PY=$SIGLIP_HOME/envs/siglip2/bin/python
WORK=$SIGLIP_HOME/work/nctcrc
B16=$SIGLIP_HOME/weights/siglip2-base-patch16-224
SO=$SIGLIP_HOME/weights/siglip2-so400m-patch14-384

# 1) 冒烟：bf16 / SDPA / 模型类名 / logit_scale 语义（official vs manual 应一致）
$PY check_env.py --model $B16

# 2) 清单：train / dev / test / val_all
$PY prepare_manifest.py --data-root $SIGLIP_HOME/data/nctcrc --out-dir $WORK

# 3) 自检：文本原型头的 logits 与官方 logits_per_image 逐元素比对（应 PASS）
$PY verify_heads.py --model $B16 --manifest $WORK/dev.csv --n 16

# 4) L0 零样本（约 1–2 分钟）
$PY zeroshot.py --model $B16 --manifest $WORK/test.csv --label-style full \
    --template-mode multi --out $WORK/results/zs_b16_full.json

# 5) L1 线性探测：抽特征 -> 逻辑回归（C 在 dev 上按 BAcc 选）
for s in train dev test; do
  $PY extract_features.py --model $B16 --csv $WORK/$s.csv --out-prefix $WORK/feats/b16/$s
done
$PY linear_probe.py --dir $WORK/feats/b16 --out $WORK/results/l1_b16.json

# 6) L2 LoRA（视觉塔 LoRA r=16，文本塔冻结，文本原型头）
$PY finetune.py --model $B16 --mode lora --head text --epochs 10 --bs 64 --seed 0 \
    --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
    --out-dir $SIGLIP_HOME/runs/b16_lora_text_s0

# 7) L3 全参（B/16，单卡约 7–10 GB）
$PY finetune.py --model $B16 --mode full --head text --epochs 10 --bs 64 --seed 0 \
    --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
    --out-dir $SIGLIP_HOME/runs/b16_full_text_s0

# 8) L3 全参（So400M-384；必须开梯度检查点，bs 16 × accum 4 等价 bs 64，单卡约 14–18 GB）
$PY finetune.py --model $SO --mode full --head text --epochs 10 \
    --bs 16 --grad-accum 4 --grad-checkpoint --seed 0 \
    --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
    --out-dir $SIGLIP_HOME/runs/so400m_full_text_s0

# 9) 定稿：用 best.pt 在 7K 全量上评一次（不参与任何选择）
$PY eval_ckpt.py --model $B16 --ckpt $SIGLIP_HOME/runs/b16_full_text_s0/best.pt \
    --csv $WORK/val_all.csv --out $SIGLIP_HOME/runs/b16_full_text_s0/val_all.json
```

多卡机器上每个实验用 `CUDA_VISIBLE_DEVICES=<id>` 固定到一张卡，一张卡只放一个训练进程（不做 DDP）。

**建议先过三项自检再开跑**（任一不过先排查，别往下）：

1. `check_env.py`：官方 `logits_per_image[0,0]` 与手算 `s·cos(img, txt) + b` 一致（验证 `logit_scale` / `logit_bias` 语义）。
2. `verify_heads.py --n 16`：`max|head − official| < 0.05` 且 argmax 100% 一致（验证 `--head text` 与官方前向等价）。
3. 过拟合冒烟：用 `train.csv` 前 500 行、`--no-aug --epochs 20 --bs 32` 跑 `finetune.py`，train accuracy 应逼近 1.0；做不到先查数据 / 标签 / 损失。

## 实验阶梯与脚本

| 级别 | 做什么 | 脚本 | 单卡显存（估） |
|---|---|---|---|
| **L0 零样本** | 不训练；`logits_per_image` 上按类对模板取平均后 argmax。可切 `--label-style full/abbrev`、`--template-mode multi/single/raw` | `zeroshot.py` | 3–6 GB（bs 32） |
| **L1 线性探测** | 冻结视觉塔抽 pooled 特征（B/16 768 维，So400M 1152 维）→ L2 归一化 → `LogisticRegression`，`C ∈ {0.01, 0.1, 1, 10, 100}` 在 dev 上按 BAcc 选 | `extract_features.py` + `linear_probe.py` | 2–8 GB |
| **L2 LoRA** | 视觉塔 `q_proj, k_proj, v_proj, out_proj, fc1, fc2` 挂 LoRA（r=16, α=32, dropout 0.05）；文本塔冻结 | `finetune.py --mode lora` | B/16 4–6 GB；So400M 8–11 GB（加 `--grad-checkpoint`） |
| **L3 全参** | 视觉塔全参微调；文本塔（含 256k embedding）冻结 | `finetune.py --mode full` | B/16 7–10 GB（bs 64 不开 checkpoint）；So400M-384 14–18 GB（`--bs 16 --grad-accum 4 --grad-checkpoint`） |

**分类头（`--head`，两条都跑）**

- `text`（默认，主线）：冻结文本塔将 9 个类别编码成 `[9, D]` 原型（6 条模板的文本嵌入取平均后 L2 归一化，存为 buffer 不参与训练）；`logits = exp(log_scale) · cos(img_feat, proto) + bias`，`log_scale` 与 `bias` 为可学参数，初值取模型自身 `logit_scale` / `logit_bias`。微调后仍保留零样本 / 换提示词能力。
- `linear`：`nn.Linear(D, 9)` 接在 pooled 图像特征上，作为 `text` 头的对照。

**6 条提示词模板**（`common.py:TEMPLATES`，全部小写，`{}` 处填类别名）：

```
a photo of {}
a histopathology image of {}
an h&e stained tissue image of {}
a microscopic image of {} in colorectal tissue
a colon tissue patch showing {}
a pathology image showing {}
```

**主要参数**

| 参数 | 说明 |
|---|---|
| `--mode lora\|full` | 视觉塔 LoRA / 全参 |
| `--head text\|linear` | 文本原型头 / 线性头 |
| `--lora-r 16 --lora-alpha 32` | LoRA 秩与缩放 |
| `--epochs 10 --bs 64 --grad-accum 1` | 训练轮数 / batch / 梯度累积 |
| `--lr`（默认 LoRA 2e-4、全参 2e-5）、`--head-lr 1e-3`、`--wd 0.05`、`--warmup-ratio 0.05` | 优化器超参 |
| `--grad-checkpoint` | 视觉塔梯度检查点（So400M-384 全参必开；开启失败会直接退出而非静默继续） |
| `--optimizer adamw\|adamw8bit` | `adamw8bit` 需 bitsandbytes，显存紧张时用 |
| `--class-weight none\|inv`（默认 `inv`）、`--balanced-sampler` | 类别不平衡处理（二选一） |
| `--no-aug` | 关闭增广（默认仅镜像 / 翻转 / 90° 旋转，不做颜色抖动） |
| `--seed 0` | 随机种子（最终矩阵用 0/1/2 三个 seed） |

## 训练设置与评测口径

- **精度**：主干 fp32 + `autocast(bf16)`；梯度裁剪 1.0；cosine 学习率（warmup 5%）。
- **模型选择**：`finetune.py` 按 **dev balanced accuracy** 保存 `best.pt`（只存可训练参数，bf16）；`test` 只在训练结束、加载 `best.pt` 后评一次。选 epoch / 选 C / 选提示词一律看 dev。
- **类别不平衡**：CRC-VAL-HE-7K 类别比例不均（DEB 仅 339 张），只报 Acc 会被 ADI / TUM 主导。所有结果同时报 **Acc / Balanced Acc / macro-F1 / per-class recall**，以 Balanced Acc 为主。
- **多模板口径**：`zeroshot.py` 多模板是"各模板分别算 logits 再按类平均"；`finetune.py --head text` 的原型是"模板嵌入先平均再归一化"。单模板下两者等价（`verify_heads.py` 验证的正是这个极限）。
- **耗时与显存**：每个脚本结束打印一行 `[run] elapsed=… | peak_alloc=…GB peak_reserved=…GB | host_peak_rss=…GB | gpu=…`，并写入结果 JSON 的 `run` 字段（`finetune.py` 在 `summary.json` 的 `run` 与 `log.jsonl` 每轮记录中）。

## 实验矩阵

> 下表为规划中的完整矩阵（seed 0 全量，关键组补 seeds 1/2）。**实测数字待完成后填入**。

| # | 模型 | 方法 | Head | 说明 | Acc | BAcc | macro-F1 |
|---|---|---|---|---|---|---|---|
| 1 | B/16-224 | L0 零样本 | — | full 标签 × multi 模板 | TBD | TBD | TBD |
| 2 | B/16-224 | L0 零样本 | — | abbrev 标签 × multi 模板（标签文本消融） | TBD | TBD | TBD |
| 3 | So400M-384 | L0 零样本 | — | full × multi | TBD | TBD | TBD |
| 4 | So400M-384 | L0 零样本 | — | abbrev × multi | TBD | TBD | TBD |
| 5 | B/16-224 | L1 线性探测 | linear | L2 归一化特征 + 逻辑回归 | TBD | TBD | TBD |
| 6 | So400M-384 | L1 线性探测 | linear | 同上 | TBD | TBD | TBD |
| 7 | B/16-224 | L2 LoRA r16 | text | 视觉塔 LoRA | TBD | TBD | TBD |
| 8 | B/16-224 | L2 LoRA r16 | linear | 分类头对照 | TBD | TBD | TBD |
| 9 | B/16-224 | L3 全参 | text | | TBD | TBD | TBD |
| 10 | So400M-384 | L2 LoRA r16 | text | `--grad-checkpoint` | TBD | TBD | TBD |
| 11 | So400M-384 | L3 全参 | text | `--bs 16 --grad-accum 4 --grad-checkpoint` | TBD | TBD | TBD |
| 12 *(可选)* | So400M-224 | L0 / L3 | text | 同分辨率对照（架构 vs 分辨率） | TBD | TBD | TBD |

矩阵要回答的三个问题：

1. 零样本下 B/16 vs So400M-384 何种规模更强（以及标签文本、模板数的影响）；
2. 微调每上一级（L0 → L1 → L2 → L3）涨多少；
3. 文本原型头（`--head text`）vs 线性头（`--head linear`）差多少。

结果可按 `results/*.json` 与 `runs/*/summary.json` 的 `test` / `metrics` 字段直接拼表；3 seeds 报告 mean ± std。

## 产物格式

| 脚本 | 产物 |
|---|---|
| `zeroshot.py --out X.json` | 模型、清单、`label_style`、`template_mode`、`metrics`、`run` |
| `extract_features.py --out-prefix P` | `P_feats.npy`（float32 `[N, D]`）、`P_labels.npy`、`P_run.json` |
| `linear_probe.py --out X.json` | 选中的 `C`、`dev`、`test`、`grid`（全部 C 的 dev 结果）、`run` |
| `finetune.py --out-dir D` | `best.pt`（可训练参数 + args + epoch + dev）、`log.jsonl`（每轮 loss / dev / lr / 耗时 / 峰值显存）、`summary.json`（args / best_dev / test / run） |
| `eval_ckpt.py --out X.json` | 任意清单上的 `metrics`；`mode/head/lora-r/label-style` 自动从 ckpt 的 args 读回 |

`metrics` 字段统一为：`n`、`acc`、`balanced_acc`、`macro_f1`、`per_class_recall`、`per_class_support`。

## 文档与致谢

- 精简实验方案：[`docs/experiment_plan.md`](docs/experiment_plan.md)，含研究问题、数据集与划分、四级实验阶梯、分类头设计、训练设置、模型选择口径、实验矩阵与已知口径差异。
- 脚本说明：[`code/nctcrc_exp/README.md`](code/nctcrc_exp/README.md)。
- 可选工具：`tools/check_bundle.py` 可在推送 / 运行前校验数据 zip 文件数与 MD5、权重完整性；`tools/push_to_server.sh` 可把本目录推送到一台 Linux GPU 服务器并远端解压数据（用法见脚本头注释）。
- 致谢：SigLIP 2（Tschannen et al., 2025, arXiv:2502.14786）；NCT-CRC 数据集（Kather et al., Zenodo record 1214456）；Hugging Face `transformers`。
