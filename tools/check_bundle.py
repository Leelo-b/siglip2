#!/usr/bin/env python
"""Validate the local migration bundle (data zips, weights, code) before pushing to servers.

    python tools/check_bundle.py           # 快速检查（不读整个 zip 内容，只看目录表）
    python tools/check_bundle.py --md5     # 另外对两个 zip 做 md5 校验（约 12G 读完，30-60s）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import sys
import zipfile
from pathlib import Path

EXPECTED_FILES = {"NCT-CRC-HE-100K.zip": 100000, "CRC-VAL-HE-7K.zip": 7180}
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
REQUIRED_WEIGHTS = ["siglip2-base-patch16-224", "siglip2-so400m-patch14-384"]
OPTIONAL_WEIGHTS = ["siglip2-so400m-patch14-224"]


def md5_of(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_md5_tsv(p: Path) -> dict:
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                out[parts[0]] = parts[2]
    return out


def check_data(raw: Path, do_md5: bool) -> bool:
    ok = True
    want_md5 = load_md5_tsv(raw / "_files.tsv")
    for name, expected in EXPECTED_FILES.items():
        p = raw / name
        if not p.exists():
            print(f"  [MISSING] {name}")
            ok = False
            continue
        try:
            with zipfile.ZipFile(p) as z:
                files = [n for n in z.namelist() if not n.endswith("/")]
        except zipfile.BadZipFile:
            print(f"  [BAD ZIP] {name}")
            ok = False
            continue
        counts = collections.Counter(Path(n).parts[-2] for n in files if len(Path(n).parts) >= 2)
        size_gb = p.stat().st_size / 1e9
        good = len(files) == expected and all(counts.get(c, 0) > 0 for c in CLASSES)
        print(f"  [{'OK' if good else 'FAIL'}] {name}  {size_gb:.2f} GB  files={len(files)} (expect {expected})")
        print("          " + " ".join(f"{c}:{counts.get(c, 0)}" for c in CLASSES))
        ok = ok and good
        if do_md5:
            if name in want_md5:
                got = md5_of(p)
                same = got == want_md5[name]
                print(f"          md5 {'OK' if same else 'MISMATCH'} ({got})")
                ok = ok and same
            else:
                print("          (no md5 in _files.tsv, skip)")
    return ok


def weight_ok(d: Path) -> bool:
    return (d / "config.json").is_file() and any(d.glob("*.safetensors"))


def check_weights(wdir: Path) -> bool:
    ok = True
    for name in REQUIRED_WEIGHTS:
        d = wdir / name
        if not d.is_dir():
            print(f"  [MISSING] weights/{name}  ->  bash tools/fetch_weights_local.sh")
            ok = False
        elif not weight_ok(d):
            print(f"  [INCOMPLETE] weights/{name}（缺 config.json 或 *.safetensors，重跑 fetch_weights_local.sh 续传）")
            ok = False
        else:
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
            print(f"  [OK] weights/{name}  {size:.2f} GB")
    for name in OPTIONAL_WEIGHTS:
        d = wdir / name
        if d.is_dir() and weight_ok(d):
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
            print(f"  [ok-optional] weights/{name}  {size:.2f} GB")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--md5", action="store_true")
    args = ap.parse_args()
    bundle = Path(args.bundle).resolve()
    print("bundle:", bundle)

    print("\n[1] 代码与文档")
    code = bundle / "code" / "nctcrc_exp"
    need = ["finetune.py", "zeroshot.py", "prepare_manifest.py", "common.py", "env_setup.sh"]
    miss = [f for f in need if not (code / f).is_file()]
    print(f"  code/nctcrc_exp: {len(list(code.glob('*')))} 个文件" + (f", 缺 {miss}" if miss else " OK"))
    print("  docs:", [p.name for p in (bundle / "docs").glob("*")] or "(空)")

    print("\n[2] 数据 data/nctcrc/raw")
    data_ok = check_data(bundle / "data" / "nctcrc" / "raw", args.md5)

    print("\n[3] 权重 weights/")
    weights_ok = check_weights(bundle / "weights")

    print("\n[4] 其它")
    for d in ["data", "weights", "code", "docs"]:
        p = bundle / d
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0
        print(f"  {d:8s} {size:6.2f} GB")

    ok = not miss and data_ok and weights_ok
    print("\nRESULT:", "PASS - 可以打包推到服务器" if ok else "NOT READY - 先解决上面标 [MISSING]/[FAIL]/[INCOMPLETE] 的项")
    if not weights_ok:
        print("提示：bash tools/fetch_weights_local.sh  （权重没下完不影响先推数据与代码，push 脚本会跳过空的 weights/）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
