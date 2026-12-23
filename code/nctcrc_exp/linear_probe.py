"""L1 linear probe on L2-normalized vision features (logistic regression, C chosen on dev)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import RunMeter, compute_metrics, set_seed


def load_split(d: Path, split: str):
    x = np.load(d / f"{split}_feats.npy").astype(np.float32)
    y = np.load(d / f"{split}_labels.npy").astype(np.int64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="dir containing train/dev/test_{feats,labels}.npy")
    p.add_argument("--cs", default="0.01,0.1,1,10,100")
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    meter = RunMeter("linear_probe")
    set_seed(0)

    d = Path(args.dir)
    x_tr, y_tr = load_split(d, "train")
    x_dv, y_dv = load_split(d, "dev")
    x_te, y_te = load_split(d, "test")

    cw = None if args.class_weight == "none" else "balanced"
    grid = []
    best = None
    for c in [float(s) for s in args.cs.split(",")]:
        clf = LogisticRegression(C=c, max_iter=args.max_iter, class_weight=cw)
        clf.fit(x_tr, y_tr)
        dv = compute_metrics(y_dv, clf.predict(x_dv))
        grid.append({"C": c, "dev_acc": dv["acc"], "dev_balanced_acc": dv["balanced_acc"]})
        print(f"C={c:<6} dev acc={dv['acc']:.4f} bacc={dv['balanced_acc']:.4f}", flush=True)
        if best is None or dv["balanced_acc"] > best[1]["balanced_acc"]:
            best = (c, dv, clf)

    c, dv, clf = best
    te = compute_metrics(y_te, clf.predict(x_te))
    out = {"dir": str(d), "class_weight": args.class_weight, "C": c, "dev": dv, "test": te, "grid": grid}
    out["run"] = meter.finish()
    print(f"[best C={c}] test acc={te['acc']:.4f} bacc={te['balanced_acc']:.4f} macro_f1={te['macro_f1']:.4f}")
    print("per-class recall:", {k: round(v, 3) for k, v in te["per_class_recall"].items()})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()
