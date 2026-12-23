#!/usr/bin/env bash
# 在本地 Git Bash 里跑：把 SigLIP 2 权重下载到 <bundle>/weights/<短名>（普通目录，无软链，拷到 Linux 即可当本地模型路径）。
#
# 用法：
#   bash tools/fetch_weights_local.sh            # 只下必需的 2 个（B/16-224、So400M-384）
#   bash tools/fetch_weights_local.sh --all      # 追加可选对照（So400M-224）
#   bash tools/fetch_weights_local.sh google/siglip2-base-patch16-naflex   # 额外任选 repo（也可写 repo:目录名）
#
# 网络：
#   默认先用国内镜像 https://hf-mirror.com，失败自动回退 https://huggingface.co。
#   想强制直连官方： HF_ENDPOINT=https://huggingface.co bash tools/fetch_weights_local.sh
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_DIR="$BUNDLE_DIR/weights"
mkdir -p "$WEIGHTS_DIR"

# ---------- 代理处理 ----------
# 常见坑：Windows 用户环境变量里留着 HTTP_PROXY=http://127.0.0.1:7890，但代理软件没开，
# pip / huggingface_hub 会报 WinError 10061（目标计算机积极拒绝）。
# 默认清掉这些环境变量直连镜像；确实要用代理时：SIGLIP_PROXY=http://127.0.0.1:7890 bash tools/...
if [ -n "${SIGLIP_PROXY:-}" ]; then
  export http_proxy="$SIGLIP_PROXY" https_proxy="$SIGLIP_PROXY" HTTP_PROXY="$SIGLIP_PROXY" HTTPS_PROXY="$SIGLIP_PROXY"
  unset NO_PROXY no_proxy 2>/dev/null || true
else
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY 2>/dev/null || true
  export NO_PROXY="*" no_proxy="*"
fi

REQUIRED_SPECS=(
  "google/siglip2-base-patch16-224:siglip2-base-patch16-224"
  "google/siglip2-so400m-patch14-384:siglip2-so400m-patch14-384"
)
OPTIONAL_SPECS=(
  "google/siglip2-so400m-patch14-224:siglip2-so400m-patch14-224"
)
EXTRA_SPECS=()
ALL=0
for a in "$@"; do
  case "$a" in
    --all) ALL=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    -*) echo "未知参数: $a"; exit 1 ;;
    *)
      repo="${a%%:*}"
      if [ "$repo" != "$a" ]; then name="${a##*:}"; else name="${a##*/}"; fi
      EXTRA_SPECS+=("$repo:$name")
      ;;
  esac
done

# ---------- 找一个可用的系统 python，建一个只装 huggingface_hub 的轻量 venv ----------
SYS_PY=""
for cand in python python3 py; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; assert sys.version_info >= (3, 9)" >/dev/null 2>&1; then SYS_PY="$cand"; break; fi
  fi
done
if [ -z "$SYS_PY" ]; then
  echo "!! 没找到可用的 Python(>=3.9)。先装：winget install Python.Python.3.12，重开 Git Bash 再试。"
  exit 1
fi

VENV="$BUNDLE_DIR/.tools_venv"
if [ -x "$VENV/Scripts/python.exe" ]; then
  DLPY="$VENV/Scripts/python.exe"
elif [ -x "$VENV/bin/python" ]; then
  DLPY="$VENV/bin/python"
else
  echo "== 创建轻量下载 venv（只装 huggingface_hub，不是训练环境）=="
  "$SYS_PY" -m venv "$VENV"
  if [ -x "$VENV/Scripts/python.exe" ]; then DLPY="$VENV/Scripts/python.exe"; else DLPY="$VENV/bin/python"; fi
fi

if ! "$DLPY" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "== 安装 huggingface_hub =="
  "$DLPY" -m pip install -q -U huggingface_hub -i https://pypi.tuna.tsinghua.edu.cn/simple \
    || "$DLPY" -m pip install -q -U huggingface_hub -i https://mirrors.aliyun.com/pypi/simple/ \
    || { echo "!! pip 装 huggingface_hub 失败，改用纯 curl 下载器"; exec bash "$BUNDLE_DIR/tools/fetch_weights_curl.sh" "$@"; }
fi

export HF_HOME="$BUNDLE_DIR/.hf_home"
export HF_HUB_DISABLE_TELEMETRY=1

if [ -n "${HF_ENDPOINT:-}" ]; then
  ENDPOINTS=("$HF_ENDPOINT")
else
  ENDPOINTS=("https://hf-mirror.com" "https://huggingface.co")
fi

download_one() {
  local spec="$1" repo name dst ep
  repo="${spec%%:*}"
  name="${spec##*:}"
  dst="$WEIGHTS_DIR/$name"
  if [ -f "$dst/config.json" ] && ls "$dst"/*.safetensors >/dev/null 2>&1; then
    echo "-- 已有 weights/$name，跳过"
    return 0
  fi
  for ep in "${ENDPOINTS[@]}"; do
    echo "== 下载 $repo -> weights/$name （endpoint: $ep）"
    if HF_ENDPOINT="$ep" "$DLPY" "$BUNDLE_DIR/tools/_fetch_one.py" "$repo" "$dst"; then
      echo "OK  weights/$name"
      return 0
    fi
    echo "[warn] $ep 失败，尝试下一个 endpoint"
  done
  echo "!! $repo 下载失败（镜像和官方都没成功），稍后重跑可续传"
  return 1
}

FAIL=0
SPECS=("${REQUIRED_SPECS[@]}")
if [ "$ALL" = "1" ]; then SPECS+=("${OPTIONAL_SPECS[@]}"); fi
if [ "${#EXTRA_SPECS[@]}" -gt 0 ]; then SPECS+=("${EXTRA_SPECS[@]}"); fi

for spec in "${SPECS[@]}"; do
  download_one "$spec" || FAIL=$((FAIL + 1))
done

echo "== weights/ 当前内容 =="
du -sh "$WEIGHTS_DIR"/* 2>/dev/null || true
if [ "$FAIL" -gt 0 ]; then
  echo "!! 有 $FAIL 个模型没下成功，重跑本脚本会跳过已完成的"
  exit 1
fi
echo "全部权重就绪。下一步： python tools/check_bundle.py"
