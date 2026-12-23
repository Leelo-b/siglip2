"""Sanity check: TextPrototypeHead (single template) must reproduce official logits_per_image.

The text head used by finetune.py (--head text) is my own 20-line module; this script proves it
computes the same thing as the official SiglipModel forward on the same weights:

  official:  logits_per_image = exp(logit_scale) * normalize(img_pool) @ normalize(txt_pool).T + logit_bias
  head:      logits            = exp(log_scale)   * normalize(img_pool) @ proto.T + bias

with proto built from the frozen text tower on one template. If max abs diff is tiny and argmax
agrees 100%, the head + scale/bias reading (get_logit_params) are correct.

Usage:
  python verify_heads.py --model $SIGLIP_HOME/weights/siglip2-base-patch16-224 \
      --manifest $SIGLIP_HOME/work/nctcrc/dev.csv --n 16
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoProcessor

from common import (CLASSES, CLASS_ABBR_TEXT, CLASS_FULL, TEMPLATES, RunMeter, TextPrototypeHead,
                    build_text_prototypes, get_logit_params)
from dataset import CRCImageDataset, pil_collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--label-style", choices=["full", "abbrev"], default="full")
    p.add_argument("--tol", type=float, default=0.05, help="max abs logit diff allowed")
    args = p.parse_args()
    meter = RunMeter("verify_heads")

    device = "cuda"
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    names = [CLASS_FULL[c] if args.label_style == "full" else CLASS_ABBR_TEXT[c] for c in CLASSES]
    prompts = [TEMPLATES[0].format(n) for n in names]  # single template -> exact equivalence

    protos = build_text_prototypes(model, processor, device, args.label_style, "single")
    scale, bias = get_logit_params(model)
    head = TextPrototypeHead(protos, scale, bias).to(device).eval()

    df = pd.read_csv(args.manifest).head(args.n)
    loader = DataLoader(CRCImageDataset(df), batch_size=8, shuffle=False, collate_fn=pil_collate)

    ys, p_head, p_off = [], [], []
    dmax = 0.0
    with torch.no_grad():
        for imgs, y in loader:
            enc = processor(images=imgs, text=prompts, padding="max_length", truncation=True,
                            max_length=64, return_tensors="pt").to(device)
            official = model(**enc).logits_per_image.float()
            feats = model.vision_model(pixel_values=enc["pixel_values"]).pooler_output
            mine = head(feats).float()
            dmax = max(dmax, (mine - official).abs().max().item())
            p_head.append(mine.argmax(dim=-1).cpu())
            p_off.append(official.argmax(dim=-1).cpu())
            ys.append(y)

    agree = float((torch.cat(p_head) == torch.cat(p_off)).float().mean())
    print(f"n={len(torch.cat(ys))} max|head-official|={dmax:.5f} (tol={args.tol}) "
          f"argmax_agree={agree * 100:.1f}% | scale={scale:.3f} bias={bias:.3f}")
    if dmax > args.tol or agree < 1.0:
        meter.finish()
        raise SystemExit("MISMATCH: text head / logit scale 解读与官方前向不一致，先别跑 finetune")
    meter.finish()
    print("verify_heads: PASS")


if __name__ == "__main__":
    main()
