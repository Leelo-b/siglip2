"""L1 helper: dump frozen vision-tower features (pooled output) for a manifest.

Writes <out-prefix>_feats.npy (float32, [N, D]) and <out-prefix>_labels.npy (int64, [N]).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoProcessor

from common import RunMeter, set_seed
from dataset import CRCDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--out-prefix", required=True, help="e.g. work/nctcrc/feats/b16/train")
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    args = p.parse_args()
    meter = RunMeter("extract_features")
    set_seed(0)
    device = "cuda"

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()
    df = pd.read_csv(args.csv)
    loader = DataLoader(CRCDataset(df, processor, augment=False), batch_size=args.bs,
                        shuffle=False, num_workers=args.num_workers, pin_memory=True)

    feats, labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            y = batch.pop("labels")
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = model.vision_model(**batch).pooler_output
            feats.append(f.float().cpu().numpy())
            labels.append(y.numpy())
            if (i + 1) % 50 == 0:
                print(f"  batch {i + 1}/{len(loader)}", flush=True)

    feats = np.concatenate(feats).astype(np.float32)
    labels = np.concatenate(labels).astype(np.int64)
    np.save(args.out_prefix + "_feats.npy", feats)
    np.save(args.out_prefix + "_labels.npy", labels)
    print("saved", args.out_prefix, feats.shape, labels.shape)
    run = meter.finish()
    with open(args.out_prefix + "_run.json", "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "csv": args.csv, "n": int(len(labels)), **run}, fh, indent=2)


if __name__ == "__main__":
    main()
