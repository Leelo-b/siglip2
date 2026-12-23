#!/usr/bin/env bash
# 本地机器（Windows Git Bash / macOS / Linux）下载 NCT-CRC 两个 zip，并用 Zenodo 提供的 md5 校验。
# 用法: bash download_nctcrc_local.sh [目标目录，默认 ~/Downloads/nctcrc]
set -euo pipefail

DEST="${1:-$HOME/Downloads/nctcrc}"
mkdir -p "$DEST"
cd "$DEST"

API="https://zenodo.org/api/records/1214456"
echo "== 查询 Zenodo record 文件清单 =="
curl -fsSL "$API" -o _record.json

PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then echo "需要 python3 来解析 JSON；没有的话直接浏览器打开 https://zenodo.org/records/1214456 手动下载"; exit 1; fi

"$PY" - <<'PY' > _files.tsv
import json
rec = json.load(open("_record.json", encoding="utf-8"))
for f in rec.get("files", []):
    ck = f.get("checksum", "")
    md5 = ck.split(":", 1)[1] if ck.startswith("md5:") else ""
    print(f["key"], f["size"], md5, f["links"]["self"], sep="\t")
PY
cat _files.tsv | awk -F'\t' '{printf "  %-28s %8.2f GB  md5=%s\n", $1, $2/1e9, $3}'

for f in NCT-CRC-HE-100K.zip CRC-VAL-HE-7K.zip; do
  line=$(awk -F'\t' -v key="$f" '$1==key' _files.tsv || true)
  if [ -z "$line" ]; then echo "!! 清单里没有 $f，请检查上面的文件名后改脚本里的文件名"; exit 1; fi
  url=$(echo "$line" | cut -f4)
  md5=$(echo "$line" | cut -f3)
  sz=$(echo "$line" | cut -f2)

  if [ -f "$f" ]; then
    have=$(stat -c %s "$f" 2>/dev/null || stat -f %z "$f")
  else
    have=0
  fi

  if [ "$have" != "$sz" ]; then
    if command -v aria2c >/dev/null 2>&1; then
      echo "== 用 aria2c 多连接下载/续传 $f =="
      aria2c -c -x 16 -s 16 -k 1M --retry-wait=5 -m 0 -d "$DEST" -o "$f" "$url"
    else
      echo "== 用 curl 单连接下载/续传 $f（装 aria2c 可多线程提速）=="
      curl -L -C - --retry 20 --retry-delay 5 --retry-all-errors -o "$f" "$url"
    fi
  else
    echo "== $f 已完整存在，跳过下载 =="
  fi

  if [ -n "$md5" ]; then
    got=$(md5sum "$f" | cut -d' ' -f1)
    if [ "$got" != "$md5" ]; then echo "!! $f md5 不符: got=$got want=$md5，删除后重下"; exit 1; fi
    echo "OK  $f  md5 校验通过"
  fi

  echo "-- zip 内容统计 --"
  unzip -l "$f" | tail -1
done

echo "== 完成，文件在 $DEST =="
ls -lh "$DEST"/*.zip
