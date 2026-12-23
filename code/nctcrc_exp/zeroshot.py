"""L0 zero-shot classification on NCT-CRC (CRC-VAL-HE-7K manifest).

Uses the official forward path: logits_per_image over images x (9 classes x T templates),
then average logits over templates per class, argmax.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoProcessor

from common import CLASS_ABBR_TEXT, CLASS_FULL, CLASSES, TEMPLATES, RunMeter, compute_metrics, set_seed
from dataset import CRCImageDataset, pil_collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--label-style", choices=["full", "abbrev"], default="full")
    p.add_argument("--template-mode", choices=["multi", "single", "raw"], default="multi")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    meter = RunMeter("zeroshot")
    set_seed(0)

    names = [CLASS_FULL[c] if args.label_style == "full" else CLASS_ABBR_TEXT[c] for c in CLASSES]
    prompts = []
    for name in names:
        if args.template_mode == "raw":
            prompts.append(name)
        elif args.template_mode == "single":
            prompts.append(TEMPLATES[0].format(name))
        else:
            prompts.extend(t.format(name) for t in TEMPLATES)
    n_t = len(prompts) // len(CLASSES)

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(args.device).eval()

    df = pd.read_csv(args.manifest)
    ds = CRCImageDataset(df)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True, collate_fn=pil_collate)

    ys, preds = [], []
    for imgs, labels in loader:
        inputs = processor(images=imgs, text=prompts, padding="max_length", truncation=True,
                           max_length=64, return_tensors="pt").to(args.device)
        with torch.no_grad():
            out = model(**inputs)
        logits = out.logits_per_image.float().reshape(len(imgs), len(CLASSES), n_t).mean(dim=-1)
        preds.append(logits.argmax(dim=-1).cpu())
        ys.append(labels)

    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(preds).numpy()
    m = compute_metrics(y_true, y_pred)

    result = {
        "model": args.model,
        "manifest": args.manifest,
        "label_style": args.label_style,
        "template_mode": args.template_mode,
        "n_templates": n_t,
        "metrics": m,
    }
    result["run"] = meter.finish()
    print(f"[{args.model}] {args.label_style}/{args.template_mode}: n={m['n']} acc={m['acc']:.4f} "
          f"bacc={m['balanced_acc']:.4f} macro_f1={m['macro_f1']:.4f}")
    print("per-class recall:", {k: round(v, 3) for k, v in m["per_class_recall"].items()})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()
