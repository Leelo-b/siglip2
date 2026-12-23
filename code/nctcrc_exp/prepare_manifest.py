"""Build train/dev/test manifests for NCT-CRC-HE-100K -> CRC-VAL-HE-7K.

Usage:
    python prepare_manifest.py --data-root /path/to/siglip2/data/nctcrc --out-dir work/nctcrc
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from common import CLASSES

IMG_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def find_dir(root: Path, name: str) -> Path:
    """Locate the extracted folder; tolerate zip extracting one extra level or slightly different case."""
    direct = root / name
    if direct.is_dir():
        return direct
    cands = [p for p in root.rglob("*") if p.is_dir() and p.name.lower() == name.lower()]
    if cands:
        return sorted(cands, key=lambda p: len(p.parts))[0]
    raise FileNotFoundError(f"cannot find folder '{name}' under {root}; check `ls {root}` after unzip")


def scan(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        code = d.name.strip().upper()
        if code not in CLASSES:
            print(f"[warn] skip unknown class folder: {d.name}")
            continue
        files = sorted(f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
        for f in files:
            rows.append({"path": str(f.resolve()), "label": CLASSES.index(code), "label_name": code})
    return pd.DataFrame(rows, columns=["path", "label", "label_name"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-frac", type=float, default=0.1, help="fraction of CRC-VAL-HE-7K held out as dev (model selection)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    root = Path(args.data_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_df = scan(find_dir(root, "NCT-CRC-HE-100K"))
    val_df = scan(find_dir(root, "CRC-VAL-HE-7K"))
    if train_df.empty or val_df.empty:
        raise RuntimeError("empty manifest - check folder structure")
    missing = sorted(set(CLASSES) - set(train_df["label_name"]) | set(CLASSES) - set(val_df["label_name"]))
    if missing:
        raise RuntimeError(f"missing classes: {missing}")

    dev_df, test_df = train_test_split(
        val_df, test_size=1.0 - args.val_frac, random_state=args.seed, stratify=val_df["label"]
    )
    dev_df = dev_df.sort_values("path").reset_index(drop=True)
    test_df = test_df.sort_values("path").reset_index(drop=True)

    train_df.to_csv(out / "train.csv", index=False)
    dev_df.to_csv(out / "dev.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)
    val_df.to_csv(out / "val_all.csv", index=False)

    print(f"train {len(train_df)}  dev {len(dev_df)}  test {len(test_df)}  (val_all {len(val_df)})")
    for split, df in [("train", train_df), ("dev", dev_df), ("test", test_df)]:
        c = df["label_name"].value_counts().reindex(CLASSES).fillna(0).astype(int)
        print(f"{split:5s} counts:", dict(c))
    print("wrote", list(map(str, [out / "train.csv", out / "dev.csv", out / "test.csv", out / "val_all.csv"])))


if __name__ == "__main__":
    main()
