#!/usr/bin/env bash
# Download NCT-CRC-HE-100K + CRC-VAL-HE-7K from Zenodo and unzip.
# 用法: bash download_nctcrc.sh [目标目录，默认 ~/siglip2/data/nctcrc]
set -euo pipefail

DATA_DIR="${1:-$HOME/siglip2/data/nctcrc}"
ZENODO="https://zenodo.org/records/1214456/files"
mkdir -p "$DATA_DIR/raw"
cd "$DATA_DIR/raw"

# 不确定文件名时先看清单（也可浏览器打开 https://zenodo.org/records/1214456）
if command -v curl >/dev/null 2>&1; then
  echo "== files listed by Zenodo API =="
  curl -s "https://zenodo.org/api/records/1214456" \
    | python3 -c "import sys,json; [print(f['key'], round(f['size']/1e9,2),'GB') for f in json.load(sys.stdin).get('files',[])]" \
    || echo "(API 查询失败，手动核对文件名)"
fi

for f in NCT-CRC-HE-100K.zip CRC-VAL-HE-7K.zip; do
  if [ ! -s "$f" ]; then
    echo "== downloading $f =="
    # wget -c 支持断点续传；若文件已存在但残缺，可先删掉或让 -c 接着传
    wget -c --tries=20 --timeout=60 --waitretry=5 -O "$f" "$ZENODO/$f?download=1"
  fi
done

echo "== unzip =="
for f in NCT-CRC-HE-100K.zip CRC-VAL-HE-7K.zip; do
  unzip -q -o "$f" -d "$DATA_DIR"
done

echo "== done; layout should look like: =="
ls -la "$DATA_DIR"
find "$DATA_DIR" -maxdepth 2 -type d | head -30
