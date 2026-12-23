"""Evaluate a saved best.pt (L2 LoRA / L3 full) on any manifest, e.g. val_all.csv.

Usage:
  python eval_ckpt.py --model $SIGLIP_HOME/weights/siglip2-base-patch16-224 \
      --ckpt $SIGLIP_HOME/runs/b16_full_text_s0/best.pt \
      --csv $SIGLIP_HOME/work/nctcrc/val_all.csv --out $SIGLIP_HOME/runs/b16_full_text_s0/val_all.json

mode / head / lora-r / lora-alpha / label-style 默认从 ckpt 里保存的 args 读回，无需重复传。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoProcessor

from common import (CLASSES, RunMeter, TextPrototypeHead, build_text_prototypes, compute_metrics,
                    get_hidden_size, get_logit_params)
from dataset import CRCDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--mode", choices=["lora", "full"], default=None)
    p.add_argument("--head", choices=["text", "linear"], default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    meter = RunMeter("eval_ckpt")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    saved = ckpt.get("args", {})
    mode = args.mode or saved.get("mode", "lora")
    head_kind = args.head or saved.get("head", "text")
    lora_r = args.lora_r or saved.get("lora_r", 16)
    lora_alpha = args.lora_alpha or saved.get("lora_alpha", 32)
    label_style = saved.get("label_style", "full")

    device = "cuda"
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    for q in model.text_model.parameters():
        q.requires_grad_(False)

    if mode == "lora":
        model.vision_model.requires_grad_(False)
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
        model.vision_model = get_peft_model(model.vision_model, lcfg).to(device)

    hidden = get_hidden_size(model)
    if head_kind == "linear":
        head = nn.Linear(hidden, len(CLASSES)).to(device)
    else:
        protos = build_text_prototypes(model, processor, device, label_style, "multi")
        scale, bias = get_logit_params(model)
        head = TextPrototypeHead(protos, scale, bias).to(device)
    head.eval()
    model.eval()

    sd = ckpt["state"]
    msd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    hsd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
    cur = model.state_dict()
    bad = [k for k in msd if k not in cur]
    if bad:
        raise SystemExit(f"checkpoint 与当前模型不匹配: {bad[:3]}（检查 mode / lora-r 是否与训练一致）")
    _, unexpected = model.load_state_dict(msd, strict=False)
    if unexpected:
        raise SystemExit(f"unexpected keys: {list(unexpected)[:3]}")
    head.load_state_dict(hsd)

    df = pd.read_csv(args.csv)
    loader = DataLoader(CRCDataset(df, processor, augment=False), batch_size=args.bs,
                        shuffle=False, num_workers=args.num_workers, pin_memory=True)
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            y = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(model.vision_model(**batch).pooler_output)
            ps.append(logits.argmax(dim=-1).cpu())
            ys.append(y)

    m = compute_metrics(torch.cat(ys).numpy(), torch.cat(ps).numpy())
    res = {"model": args.model, "ckpt": args.ckpt, "csv": args.csv, "mode": mode, "head": head_kind,
           "label_style": label_style, "epoch": ckpt.get("epoch"), "metrics": m}
    res["run"] = meter.finish()
    print(f"n={m['n']} acc={m['acc']:.4f} bacc={m['balanced_acc']:.4f} macro_f1={m['macro_f1']:.4f}")
    print("per-class recall:", {k: round(v, 3) for k, v in m["per_class_recall"].items()})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()
