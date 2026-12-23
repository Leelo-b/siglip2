#!/usr/bin/env bash
# 纯 curl 版权重下载器（不依赖 pip / huggingface_hub，绕开失效的本地代理）。
#
# 用法（Git Bash）：
#   bash tools/fetch_weights_curl.sh                      # 必需 2 个：B/16-224 与 So400M-384
#   bash tools/fetch_weights_curl.sh --all                # 追加 So400M-224
#   bash tools/fetch_weights_curl.sh google/siglip2-base-patch16-naflex   # 任选 repo（repo:目录名 也可）
#
# 代理：
#   脚本默认忽略 HTTP(S)_PROXY 等环境变量直连，先走 hf-mirror.com，失败（且允许时）再试 huggingface.co。
#   如果确实要靠本地代理才能上网（如代理软件已开启），指定：
#     SIGLIP_PROXY=http://127.0.0.1:7890 bash tools/fetch_weights_curl.sh
set -uo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_DIR="$BUNDLE_DIR/weights"
mkdir -p "$WEIGHTS_DIR"

# ---------- 代理处理：默认清掉失效代理直连 ----------
if [ -n "${SIGLIP_PROXY:-}" ]; then
  export http_proxy="$SIGLIP_PROXY" https_proxy="$SIGLIP_PROXY" HTTP_PROXY="$SIGLIP_PROXY" HTTPS_PROXY="$SIGLIP_PROXY"
  export NO_PROXY="" no_proxy=""
else
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY 2>/dev/null || true
  export NO_PROXY="*" no_proxy="*"
fi

if [ -n "${HF_ENDPOINT:-}" ]; then
  ENDPOINTS=("${HF_ENDPOINT}")
else
  ENDPOINTS=("https://hf-mirror.com" "https://huggingface.co")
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
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    -*) echo "未知参数: $a"; exit 1 ;;
    *)
      repo="${a%%:*}"
      if [ "$repo" != "$a" ]; then name="${a##*:}"; else name="${a##*/}"; fi
      EXTRA_SPECS+=("$repo:$name")
      ;;
  esac
done

SPECS=("${REQUIRED_SPECS[@]}")
if [ "$ALL" = "1" ]; then SPECS+=("${OPTIONAL_SPECS[@]}"); fi
if [ "${#EXTRA_SPECS[@]}" -gt 0 ]; then SPECS+=("${EXTRA_SPECS[@]}"); fi

# 已知文件的兜底清单（API 拿不到时用）
FALLBACK_FILES=(
  "config.json"
  "preprocessor_config.json"
  "special_tokens_map.json"
  "tokenizer.json"
  "tokenizer.model"
  "tokenizer_config.json"
  "model.safetensors"
)
KEEP_RE='^(config\.json|preprocessor_config\.json|special_tokens_map\.json|tokenizer\.json|tokenizer\.model|tokenizer_config\.json|model\.safetensors)$'

have_python() { command -v python >/dev/null 2>&1 || command -v python3 >/dev/null 2>&1; }
PYBIN="$(command -v python || command -v python3 || true)"

# 从 API 拿 (path,size) 列表，输出每行 "path<TAB>size"
list_files() {
  local ep="$1" repo="$2"
  if [ -z "$PYBIN" ]; then return 1; fi
  local json
  json="$(curl -s -m 30 --retry 3 "$ep/api/models/$repo/tree/main?recursive=true")" || return 1
  [ -z "$json" ] && return 1
  printf '%s' "$json" | "$PYBIN" -c '
import sys, json, re
pat = re.compile(sys.argv[1])
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(1)
if not isinstance(data, list):
    sys.exit(1)
out = [(x.get("path", ""), int(x.get("size") or 0))
       for x in data if x.get("type") == "file" and pat.match(x.get("path", ""))]
if not out:
    sys.exit(1)
for p, s in out:
    print(f"{p}\t{s}")
' "$KEEP_RE"
}

human() { numfmt --to=iec --suffix=B "$1" 2>/dev/null || echo "$1 B"; }

# 远端文件字节数（跟随重定向取最终 Content-Length）
remote_size() {
  curl -sIL -m 30 --retry 2 "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{if(v!="")print v}'
}

fetch_repo() {
  local spec="$1" repo name dst ep ok=0
  repo="${spec%%:*}"; name="${spec##*:}"
  dst="$WEIGHTS_DIR/$name"
  mkdir -p "$dst"

  for ep in "${ENDPOINTS[@]}"; do
    echo "== [$name] 文件清单 <- $ep"
    local listing=""
    listing="$(list_files "$ep" "$repo")" || listing=""
    if [ -z "$listing" ]; then
      echo "   [warn] API 清单不可用，改用内置文件清单"
      listing="$(for f in "${FALLBACK_FILES[@]}"; do printf '%s\t0\n' "$f"; done)"
    fi

    local failed=0 line path size target cur
    while IFS=$'\t' read -r path size; do
      path="${path%$'\r'}"; size="${size%$'\r'}"   # Windows 下 python 输出是 CRLF，去掉行尾 \r
      [ -z "$path" ] && continue
      target="$dst/$path"
      mkdir -p "$(dirname "$target")"
      # 清单里没给 size（走了兜底清单）时用 HEAD 补一次
      if [ "$size" = "0" ]; then
        size="$(remote_size "$ep/$repo/resolve/main/$path" || true)"
        [ -z "$size" ] && size=0
      fi
      cur=0
      [ -f "$target" ] && cur=$(stat -c %s "$target" 2>/dev/null || echo 0)
      if [ "$size" != "0" ] && [ "$cur" = "$size" ]; then
        echo "   skip $path (已完整 $(human "$size"))"
        continue
      fi
      echo "   get  $path ($(human "$size"))"
      # 小文件用短重试；大文件分多次重试以便续传
      # 终端里显示进度条；重定向到日志时安静些
      local PROG=""; [ -t 2 ] || PROG="-sS"
      if ! curl $PROG -fL --retry 5 --retry-delay 3 --retry-all-errors -C - \
           --connect-timeout 30 --speed-time 60 --speed-limit 10240 \
           -o "$target" "$ep/$repo/resolve/main/$path"; then
        cur=$([ -f "$target" ] && stat -c %s "$target" 2>/dev/null || echo 0)
        if [ "$size" != "0" ] && [ "$cur" = "$size" ]; then
          echo "   ok $path (已完整)"
        else
          echo "   !! $path 失败"; failed=1
        fi
      fi
    done <<< "$listing"

    if [ "$failed" = "0" ]; then ok=1; break; fi
    echo "   [warn] $ep 未全部完成，换下一个 endpoint 继续（已下的文件会续传/跳过）"
  done

  if [ "$ok" = "1" ] && [ -f "$dst/config.json" ] && ls "$dst"/*.safetensors >/dev/null 2>&1; then
    echo "OK  weights/$name"
    return 0
  fi
  echo "!! $name 未下载完整，重跑本脚本会续传"
  return 1
}

FAIL=0
for spec in "${SPECS[@]}"; do
  fetch_repo "$spec" || FAIL=$((FAIL + 1))
done

echo "== weights/ 当前内容 =="
du -sh "$WEIGHTS_DIR"/* 2>/dev/null || true
if [ "$FAIL" -gt 0 ]; then
  echo "!! 有 $FAIL 个模型未下完整，重跑本脚本可续传"
  exit 1
fi
echo "全部权重就绪。下一步： python tools/check_bundle.py"
