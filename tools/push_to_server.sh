#!/usr/bin/env bash
# 把本目录（代码 / 文档 / 权重 / 数据）推送到一台 Linux 服务器，并在远端解压数据。
# 用法：
#   bash tools/push_to_server.sh <user@host> <SIGLIP_HOME> [--no-code] [--no-data] [--no-unzip] [--no-weights]
# 例：
#   bash tools/push_to_server.sh user@gpu-server /data/siglip2
#   bash tools/push_to_server.sh user@gpu-server /mnt/data/siglip2
#
# 远端最终布局：
#   <SIGLIP_HOME>/code/nctcrc_exp/           实验脚本
#   <SIGLIP_HOME>/docs/                      规划文档
#   <SIGLIP_HOME>/weights/<短名>/            权重（普通目录，可直接当 --model 路径）
#   <SIGLIP_HOME>/data/nctcrc/raw/*.zip      压缩包
#   <SIGLIP_HOME>/data/nctcrc/{NCT-CRC-HE-100K,CRC-VAL-HE-7K}/   解压结果
set -euo pipefail

if [ $# -lt 2 ]; then sed -n '2,10p' "$0"; exit 1; fi
TARGET="$1"; HOME_DIR="$2"; shift 2
PUSH_CODE=1; PUSH_DATA=1; PUSH_WEIGHTS=1; DO_UNZIP=1
for a in "$@"; do
  case "$a" in
    --no-code) PUSH_CODE=0 ;;
    --no-data) PUSH_DATA=0 ;;
    --no-weights) PUSH_WEIGHTS=0 ;;
    --no-unzip) DO_UNZIP=0 ;;
    *) echo "未知参数: $a"; exit 1 ;;
  esac
done

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$HOME_DIR" in
  /*) ;;
  *) echo "SIGLIP_HOME 必须是绝对路径（/ 开头）"; exit 1 ;;
esac

echo "== 连接 $TARGET =="
ssh -o ConnectTimeout=10 "$TARGET" "echo connected: \$(hostname); df -h '$HOME_DIR' 2>/dev/null | tail -1 || echo '(目录还没建)'"

echo "== 远端建目录 =="
ssh "$TARGET" "mkdir -p '$HOME_DIR/code' '$HOME_DIR/docs' '$HOME_DIR/weights' '$HOME_DIR/data/nctcrc/raw'"

if [ "$PUSH_CODE" = 1 ]; then
  echo "== 推送代码与文档 =="
  tar -C "$BUNDLE_DIR/code" -cf - nctcrc_exp | ssh "$TARGET" "tar -C '$HOME_DIR/code' -xf -"
  tar -C "$BUNDLE_DIR/docs" -cf - . | ssh "$TARGET" "tar -C '$HOME_DIR/docs' -xf -"
fi

if [ "$PUSH_WEIGHTS" = 1 ]; then
  if [ -d "$BUNDLE_DIR/weights" ] && [ -n "$(ls -A "$BUNDLE_DIR/weights" 2>/dev/null)" ]; then
    echo "== 推送权重（$(du -sh "$BUNDLE_DIR/weights" | cut -f1)）=="
    tar -C "$BUNDLE_DIR/weights" -cf - . | ssh "$TARGET" "tar -C '$HOME_DIR/weights' -xf -"
  else
    echo "== weights/ 为空，跳过（本地先跑 bash tools/fetch_weights_local.sh）=="
  fi
fi

if [ "$PUSH_DATA" = 1 ]; then
  echo "== 推送数据 zip（按大小判断是否已在远端）=="
  for f in NCT-CRC-HE-100K.zip CRC-VAL-HE-7K.zip; do
    lf="$BUNDLE_DIR/data/nctcrc/raw/$f"
    [ -f "$lf" ] || { echo "!! 本地缺 $lf"; exit 1; }
    lsize=$(stat -c %s "$lf" 2>/dev/null || stat -f %z "$lf")
    rsize=$(ssh "$TARGET" "stat -c %s '$HOME_DIR/data/nctcrc/raw/$f' 2>/dev/null || echo 0" || echo 0)
    if [ "$lsize" = "$rsize" ]; then
      echo "-- 远端已有 $f（大小一致），跳过"
    else
      echo "-- scp $f ($((lsize / 1024 / 1024)) MB) ..."
      scp "$lf" "$TARGET:$HOME_DIR/data/nctcrc/raw/$f"
    fi
  done

  if [ "$DO_UNZIP" = 1 ]; then
    echo "== 远端解压并核对 =="
    ssh "$TARGET" bash -s -- "$HOME_DIR" <<'REMOTE'
set -e
D="$1"
cd "$D/data/nctcrc"
for z in raw/*.zip; do
  [ -f "$z" ] || continue
  echo "unzip $z"
  unzip -q -o "$z" -d . || python3 -m zipfile -e "$z" .
done
echo "train files: $(find NCT-CRC-HE-100K -type f 2>/dev/null | wc -l)  (expect 100000)"
echo "val   files: $(find CRC-VAL-HE-7K -type f 2>/dev/null | wc -l)  (expect 7180)"
REMOTE
  fi
fi

cat <<EOF

== 推到 $TARGET 完成。登录后（每台都做）==
  ssh $TARGET
  export SIGLIP_HOME=$HOME_DIR
  export HF_HOME=\$SIGLIP_HOME/hf
  cd \$SIGLIP_HOME/code/nctcrc_exp
  bash env_setup.sh                                   # 第一次约 10-20 分钟
  PY=\$SIGLIP_HOME/envs/siglip2/bin/python
  \$PY check_env.py --model \$SIGLIP_HOME/weights/siglip2-base-patch16-224
  \$PY prepare_manifest.py --data-root \$SIGLIP_HOME/data/nctcrc --out-dir \$SIGLIP_HOME/work/nctcrc
  \$PY zeroshot.py --model \$SIGLIP_HOME/weights/siglip2-base-patch16-224 \\
      --manifest \$SIGLIP_HOME/work/nctcrc/test.csv --label-style full --template-mode multi \\
      --out \$SIGLIP_HOME/work/nctcrc/results/zs_b16_full.json
（权重目录直接当 --model 传即可，无需联网、无需 HF 缓存）
EOF
