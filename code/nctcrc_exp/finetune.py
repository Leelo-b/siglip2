"""L2 LoRA / L3 full fine-tune on NCT-CRC (vision tower only; text tower frozen).

Two heads:
  --head text    : frozen text tower's 9 class prototypes, logits = s * cos(img, proto) + b  (recommended)
  --head linear  : plain linear layer on the pooled image feature

Examples:
  python finetune.py --model google/siglip2-base-patch16-224 --mode lora --head text \
      --train-csv work/nctcrc/train.csv --dev-csv work/nctcrc/dev.csv --test-csv work/nctcrc/test.csv \
      --out-dir runs/b16_lora_text_s0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoModel, AutoProcessor

from common import (CLASSES, RunMeter, TextPrototypeHead, build_text_prototypes, compute_metrics,
                    get_hidden_size, get_logit_params, set_seed)
from dataset import CRCDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train-csv", required=True)
    p.add_argument("--dev-csv", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--head", choices=["text", "linear"], default="text")
    p.add_argument("--mode", choices=["lora", "full"], default="lora")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--label-style", choices=["full", "abbrev"], default="full")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=None, help="backbone LR; default 2e-5 (full) / 2e-4 (lora)")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="vision tower 梯度检查点：activation 省 ~10x，慢 ~20-30%%。So400M-384 全参必开；B/16 不必")
    p.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default="adamw",
                   help="adamw8bit 需 bitsandbytes；400M 视觉塔省约 2.4GB 优化器状态")
    p.add_argument("--class-weight", choices=["none", "inv"], default="inv")
    p.add_argument("--balanced-sampler", action="store_true")
    return p.parse_args()


def trainable_state_dict(model, head) -> dict:
    sd = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            sd[n] = p.detach().to("cpu", torch.bfloat16)
    for n, v in head.state_dict().items():
        sd["head." + n] = v.detach().to("cpu").float()
    return sd


def load_trainable_state(model, head, path, device) -> None:
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt["state"]
    msd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    hsd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
    cur = model.state_dict()
    for k, v in msd.items():
        if k not in cur:
            raise RuntimeError(f"checkpoint key not in model: {k}")
        if tuple(cur[k].shape) != tuple(v.shape):
            raise RuntimeError(f"shape mismatch for {k}: ckpt {tuple(v.shape)} vs model {tuple(cur[k].shape)}")
    _, unexpected = model.load_state_dict(msd, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in checkpoint: {unexpected[:3]}")
    missing = [n for n, p in model.named_parameters() if p.requires_grad and n not in msd]
    if missing:
        raise RuntimeError(f"trainable params missing from checkpoint: {missing[:3]}")
    head.load_state_dict(hsd)
    model.to(device)
    head.to(device)


def main():
    args = parse_args()
    meter = RunMeter("finetune")
    set_seed(args.seed)
    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)  # float32 主干 + bf16 autocast，数值最稳
    for p in model.text_model.parameters():
        p.requires_grad_(False)

    if args.mode == "full":
        model.vision_model.requires_grad_(True)
        lr_bb = args.lr or 2e-5
    else:
        model.vision_model.requires_grad_(False)
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        )
        model.vision_model = get_peft_model(model.vision_model, lcfg)
        lr_bb = args.lr or 2e-4

    hidden = get_hidden_size(model)
    if args.head == "linear":
        head = nn.Linear(hidden, len(CLASSES)).to(device)
    else:
        protos = build_text_prototypes(model, processor, device, args.label_style, "multi")
        scale, bias = get_logit_params(model)
        head = TextPrototypeHead(protos, scale, bias).to(device)
        print(f"text head: scale={scale:.3f} bias={bias:.3f} proto={tuple(protos.shape)}")

    if args.grad_checkpoint:
        try:
            model.vision_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            if args.mode == "lora":
                model.vision_model.enable_input_require_grads()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"--grad-checkpoint 开启失败（不会静默继续）: {exc!r}\n"
                "处理：去掉 --grad-checkpoint 或先确认 transformers 版本 ≥ 4.50；不要带着未知的显存状态开跑。"
            ) from exc
        active = any(bool(getattr(m, "gradient_checkpointing", False)) for m in model.vision_model.modules())
        if not active:
            raise SystemExit("--grad-checkpoint 调用成功但没有任何模块处于 gradient_checkpointing=True，判定未生效；"
                             "请去掉该参数或反馈 transformers 版本")
        print("gradient checkpointing: ON")

    train_df = pd.read_csv(args.train_csv)
    dev_df = pd.read_csv(args.dev_csv)
    test_df = pd.read_csv(args.test_csv)

    mw = args.num_workers
    train_ds = CRCDataset(train_df, processor, augment=not args.no_aug)
    dev_ds = CRCDataset(dev_df, processor, augment=False)
    test_ds = CRCDataset(test_df, processor, augment=False)

    counts = train_df["label"].value_counts().reindex(range(len(CLASSES)), fill_value=0).to_numpy(dtype=np.float64)
    sampler = None
    if args.balanced_sampler:
        w = 1.0 / np.maximum(counts, 1)
        sample_w = w[train_df["label"].to_numpy(dtype=int)]
        g = torch.Generator()
        g.manual_seed(args.seed)
        sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                        num_samples=len(train_ds), replacement=True, generator=g)

    def make_loader(ds, shuffle):
        return DataLoader(ds, batch_size=args.bs, shuffle=shuffle if sampler is None else False,
                          sampler=sampler if shuffle else None, num_workers=mw, pin_memory=True,
                          drop_last=shuffle, persistent_workers=mw > 0)

    train_loader = make_loader(train_ds, True)
    dev_loader = make_loader(dev_ds, False)
    test_loader = make_loader(test_ds, False)

    if args.class_weight == "inv" and not args.balanced_sampler:
        cw = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
        print("class weights:", dict(zip(CLASSES, [round(float(v), 3) for v in cw])))
    else:
        criterion = nn.CrossEntropyLoss()

    decay, no_decay = [], []
    for _, p in model.vision_model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    head_params = [p for p in head.parameters() if p.requires_grad]
    all_params = decay + no_decay + head_params
    param_groups = [
        {"params": decay, "lr": lr_bb, "weight_decay": args.wd},
        {"params": no_decay, "lr": lr_bb, "weight_decay": 0.0},
        {"params": head_params, "lr": args.head_lr, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    if args.optimizer == "adamw8bit":
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise SystemExit("--optimizer adamw8bit 需要 bitsandbytes: pip install bitsandbytes") from exc
        opt = bnb.optim.AdamW8bit(param_groups)
        print("optimizer: AdamW8bit (bitsandbytes)")
    else:
        opt = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    def forward_batch(batch):
        labels = batch.pop("labels").to(device, non_blocking=True)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = model.vision_model(**batch).pooler_output
            logits = head(feats)
        return logits.float(), labels

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        head.eval()
        ys, ps = [], []
        for batch in loader:
            logits, labels = forward_batch(batch)
            ps.append(logits.argmax(dim=-1).cpu())
            ys.append(labels.cpu())
        return compute_metrics(torch.cat(ys).numpy(), torch.cat(ps).numpy())

    log_path = out_dir / "log.jsonl"
    if log_path.exists():
        log_path.unlink()
    best = {"balanced_acc": -1.0, "epoch": -1, "dev": None}
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)
        meter.reset_epoch_peak()  # 先并入上一段峰值再清零，整体峰值不丢
        t0 = time.time()
        loss_sum, nb = 0.0, 0
        for i, batch in enumerate(train_loader):
            logits, labels = forward_batch(batch)
            loss = criterion(logits, labels) / args.grad_accum
            loss.backward()
            loss_sum += float(loss) * args.grad_accum
            nb += 1
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

        dev_m = evaluate(dev_loader)
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, nb), 4),
            "lr": opt.param_groups[0]["lr"],
            "sec": round(time.time() - t0, 1),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "dev": dev_m,
        }
        if dev_m["balanced_acc"] > best["balanced_acc"]:
            best = {"balanced_acc": dev_m["balanced_acc"], "epoch": epoch, "dev": dev_m}
            rec["saved_best"] = True
            torch.save({
                "state": trainable_state_dict(model, head),
                "args": vars(args),
                "epoch": epoch,
                "dev": dev_m,
            }, out_dir / "best.pt")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch:2d} loss={rec['train_loss']:.4f} dev_acc={dev_m['acc']:.4f} "
              f"dev_bacc={dev_m['balanced_acc']:.4f} dev_f1={dev_m['macro_f1']:.4f} "
              f"lr={rec['lr']:.2e} ({rec['sec']}s) peak={rec['peak_alloc_gb']}/{rec['peak_reserved_gb']}GB", flush=True)

    if best["epoch"] > 0:
        load_trainable_state(model, head, out_dir / "best.pt", device)
        best_dev = {"epoch": best["epoch"], "metrics": evaluate(dev_loader)}
    else:
        best_dev = {"epoch": args.epochs, "metrics": evaluate(dev_loader)}
    test_m = evaluate(test_loader)
    run = meter.finish()
    summary = {"args": vars(args), "best_dev": best_dev, "test": test_m, "run": run,
               "note": "test 只在训练结束后、由 dev BAcc 选出的 best.pt 上评一次（选择过程不看 test）"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"BEST epoch={best_dev['epoch']} dev_bacc={best_dev['metrics']['balanced_acc']:.4f} "
          f"test_acc={test_m['acc']:.4f} test_bacc={test_m['balanced_acc']:.4f} "
          f"test_f1={test_m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
