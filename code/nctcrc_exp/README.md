# code/nctcrc_exp — SigLIP 2 × NCT-CRC 实验脚本

配套实验方案：[`docs/experiment_plan.md`](../../docs/experiment_plan.md)；数据与权重下载、环境安装见根目录 [`README.md`](../../README.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `env_setup.sh` | 在 `$SIGLIP_HOME/envs/siglip2` 建 conda 环境（PyTorch cu126 + `transformers>=4.50` + peft + bitsandbytes …） |
| `download_nctcrc.sh` | 从 Zenodo 下载并解压 NCT-CRC-HE-100K + CRC-VAL-HE-7K |
| `download_nctcrc_local.sh` | 同上（aria2c/curl 多线程 + md5 校验，下载后需手动解压） |
| `check_env.py` | 冒烟：bf16 / SDPA / 模型类名 / 视觉与文本塔输出 / `logit_scale` 语义核对 |
| `prepare_manifest.py` | 扫描目录 → `train.csv / dev.csv / test.csv / val_all.csv`（CRC-VAL 10% dev / 90% test，分层，seed 0） |
| `verify_heads.py` | 自检：`TextPrototypeHead` 的 logits 与官方 `logits_per_image` 逐元素比对（单模板下应一致） |
| `zeroshot.py` | **L0** 零样本：多模板 × 9 类，走官方 `logits_per_image`，支持 `full`/`abbrev` 与 `multi`/`single`/`raw` |
| `extract_features.py` | **L1** 前半：冻结视觉塔抽 pooled 特征 → `.npy` |
| `linear_probe.py` | **L1** 后半：L2 归一化特征上的 logistic regression，`C` 在 dev 上选，报 test 的 Acc / BAcc / macro-F1 |
| `finetune.py` | **L2 LoRA / L3 全参**：文本塔冻结；`--head text`（文本原型头，默认）或 `--head linear`；bf16 autocast、cosine+warmup、类别权重/平衡采样、按 dev BAcc 存 `best.pt`；test 只在训练结束后评一次 |
| `eval_ckpt.py` | 读取 `best.pt` 在任意清单（如 `val_all.csv`）上评一次（自动按 ckpt 里的 mode / head / lora-r 重建） |
| `common.py` / `dataset.py` | 类名、模板、指标、文本原型头、RunMeter；数据集与增广 |

## 目录约定

```bash
export SIGLIP_HOME=/path/to/siglip2        # 环境 / 数据 / 权重 / 产物 的根目录
export HF_HOME=$SIGLIP_HOME/hf
# 数据：   $SIGLIP_HOME/data/nctcrc/{NCT-CRC-HE-100K,CRC-VAL-HE-7K}/
# 权重：   $SIGLIP_HOME/weights/<短名>/      （普通目录，直接作为 --model 路径）
# 清单：   $SIGLIP_HOME/work/nctcrc/{train,dev,test,val_all}.csv
# 特征：   $SIGLIP_HOME/work/nctcrc/feats/<模型>/...
# 结果：   $SIGLIP_HOME/work/nctcrc/results/*.json
# 微调：   $SIGLIP_HOME/runs/<exp>/{best.pt,log.jsonl,summary.json}
```

权重是普通目录（非 HF 缓存格式），所以训练阶段可以完全离线：`--model` 直接传 `$SIGLIP_HOME/weights/<短名>`；传 HF repo id 也可以（需联网）。

## 最小运行顺序

```bash
cd code/nctcrc_exp
export SIGLIP_HOME=/path/to/siglip2
export HF_HOME=$SIGLIP_HOME/hf
PY=$SIGLIP_HOME/envs/siglip2/bin/python
WORK=$SIGLIP_HOME/work/nctcrc
B16=$SIGLIP_HOME/weights/siglip2-base-patch16-224
SO=$SIGLIP_HOME/weights/siglip2-so400m-patch14-384

bash env_setup.sh                                     # 只在建环境时跑一次

# ---- 自检 ----
$PY check_env.py --model $B16                         # official vs manual 要一致
$PY prepare_manifest.py --data-root $SIGLIP_HOME/data/nctcrc --out-dir $WORK
$PY verify_heads.py --model $B16 --manifest $WORK/dev.csv --n 16   # 应 PASS

# ---- L0 零样本（约 1–2 分钟 / B16，So400M 约 5 分钟）----
$PY zeroshot.py --model $B16 --manifest $WORK/test.csv --label-style full   --template-mode multi --out $WORK/results/zs_b16_full.json
$PY zeroshot.py --model $B16 --manifest $WORK/test.csv --label-style abbrev --template-mode multi --out $WORK/results/zs_b16_abbrev.json
$PY zeroshot.py --model $SO  --manifest $WORK/test.csv --label-style full   --template-mode multi --out $WORK/results/zs_so400m_full.json
$PY zeroshot.py --model $SO  --manifest $WORK/test.csv --label-style abbrev --template-mode multi --out $WORK/results/zs_so400m_abbrev.json

# ---- L1 线性探测（抽特征每模型约 5–15 分钟）----
for s in train dev test; do
  $PY extract_features.py --model $B16 --csv $WORK/$s.csv --out-prefix $WORK/feats/b16/$s
done
$PY linear_probe.py --dir $WORK/feats/b16 --out $WORK/results/l1_b16.json

for s in train dev test; do
  $PY extract_features.py --model $SO --csv $WORK/$s.csv --out-prefix $WORK/feats/so400m/$s
done
$PY linear_probe.py --dir $WORK/feats/so400m --out $WORK/results/l1_so400m.json

# ---- L2 LoRA / L3 全参（seed 0 示例；换 --seed 与 --out-dir 跑 seeds 1/2）----
$PY finetune.py --model $B16 --mode lora --head text   --epochs 10 --bs 64 --seed 0 \
  --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
  --out-dir $SIGLIP_HOME/runs/b16_lora_text_s0
$PY finetune.py --model $B16 --mode lora --head linear --epochs 10 --bs 64 --seed 0 \
  --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
  --out-dir $SIGLIP_HOME/runs/b16_lora_linear_s0
$PY finetune.py --model $B16 --mode full --head text   --epochs 10 --bs 64 --seed 0 \
  --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
  --out-dir $SIGLIP_HOME/runs/b16_full_text_s0

# So400M-384：LoRA 与全参都建议开 --grad-checkpoint（全参 bs 16 × accum 4 等价 64）
$PY finetune.py --model $SO --mode lora --head text --epochs 10 --bs 64 --grad-checkpoint --seed 0 \
  --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
  --out-dir $SIGLIP_HOME/runs/so400m_lora_text_s0
$PY finetune.py --model $SO --mode full --head text --epochs 10 --bs 16 --grad-accum 4 --grad-checkpoint --seed 0 \
  --train-csv $WORK/train.csv --dev-csv $WORK/dev.csv --test-csv $WORK/test.csv \
  --out-dir $SIGLIP_HOME/runs/so400m_full_text_s0

# ---- 定稿：用 best.pt 在 7K 全量上评一次（不参与任何选择）----
$PY eval_ckpt.py --model $B16 --ckpt $SIGLIP_HOME/runs/b16_full_text_s0/best.pt \
  --csv $WORK/val_all.csv --out $SIGLIP_HOME/runs/b16_full_text_s0/val_all.json
```

多卡机器上每个实验用 `CUDA_VISIBLE_DEVICES=0` / `=1` 固定到一张卡，一张卡只放一个训练进程（不做 DDP）。

## 备注

- **来源**：本目录脚本不是官方仓库，是为本项目手写的薄封装；模型结构、前向、预处理与权重全部来自 `transformers` 的 `SiglipModel` 与官方 HF 权重（官方原版是 JAX 的 big_vision，没有官方 PyTorch 微调脚本）。
- **正确性自检（按顺序跑，不通过就别往下）**：
  1. `check_env.py` → 官方 `logits_per_image[0,0]` 与手算 `s·cos+b` 一致（验证 `logit_scale` 语义）。
  2. `verify_heads.py --model $B16 --manifest $WORK/dev.csv --n 16` → `max|head-official| < 0.05` 且 argmax 100% 一致（验证 `--head text` 与官方前向等价）。
  3. 过拟合冒烟：`finetune.py` 用 `train.csv` 前 500 行、`--no-aug --epochs 20 --bs 32`，train acc 应逼近 1.0；若做不到，先查数据 / 标签 / 损失。
- `finetune.py` 的 `best.pt` 只存可训练参数（LoRA / 视觉塔 / head），bf16，几百 MB 到 ~1 GB，不存冻结的 256k 文本嵌入。
- 增广只有镜像 / 翻转 / 90° 旋转（`--no-aug` 可关）。
- **耗时与峰值显存**：所有脚本开跑时创建 `RunMeter`（`common.py`），结束时打印一行 `[run] elapsed=…s (mm:ss) | peak_alloc=…GB peak_reserved=…GB | host_peak_rss=…GB | gpu=…`，并把同一份字典写进结果的 `"run"` 字段：
  - `zeroshot.py / linear_probe.py / eval_ckpt.py` → 结果 JSON 的 `run`；`extract_features.py` → `<out-prefix>_run.json`；`finetune.py` → `summary.json` 的 `run` 与每轮 `log.jsonl` 的 `peak_alloc_gb / peak_reserved_gb`（每轮单独记，`run` 是整场峰值，含加载与最终评测）。
  - 口径：`elapsed` 含模型加载 + 训练/推理 + 最终评测；`peak_alloc_gb` 是本进程 torch 分配峰值，`peak_reserved_gb` 是显存池峰值（含碎片，更接近 `nvidia-smi` 看到的占用，但同卡其他进程不计入）；`host_peak_rss_gb` 是主机内存峰值（Linux 用 `resource`）。
- 显存：B/16 全参 bs 64 约 7–10 GB，不用 checkpoint；**So400M-384 全参 / 长序列 LoRA 一定要加 `--grad-checkpoint`**（activation 省约 10 倍，慢约 20–30%），建议 `--bs 16 --grad-accum 4`，峰值约 14–18 GB。每轮日志的 `peak_alloc_gb / peak_reserved_gb` 是实测峰值。
- `--grad-checkpoint` 开启失败或未检测到 `gradient_checkpointing=True` 会**直接退出**（不静默继续），避免误以为开了。
- `--lr` 默认：LoRA 2e-4，全参 2e-5；`--head-lr 1e-3`；换 `--seed 0/1/2` 做 3 seeds。
- 两处小口径差异（已知、非 bug）：① `zeroshot.py` 多模板是"先算各模板 logits 再按类平均"；`finetune.py` 的 `--head text` 原型是"先把模板嵌入平均再归一化"。单模板下二者等价（`verify_heads.py` 验证的就是这个极限），多模板下略有差别。② `build_text_prototypes` 的 `proto` 存成 buffer，不参与训练。
- 显存紧张时的降级顺序：确认 `--grad-checkpoint` 已开 → `--bs 8 --grad-accum 8` → `--optimizer adamw8bit` → 兜底 `--mode lora`。
