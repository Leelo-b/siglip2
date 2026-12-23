#!/usr/bin/env bash
# 建实验环境：conda 环境、缓存与临时目录全部落在 $SIGLIP_HOME 下（需先 export SIGLIP_HOME）。
set -euo pipefail
: "${SIGLIP_HOME:?set SIGLIP_HOME first (e.g. export SIGLIP_HOME=/path/to/siglip2)}"

ENV_DIR="$SIGLIP_HOME/envs/siglip2"
mkdir -p "$SIGLIP_HOME/envs" "$SIGLIP_HOME/hf" "$SIGLIP_HOME/logs" \
         "$SIGLIP_HOME/tmp" "$SIGLIP_HOME/.conda_pkgs" "$SIGLIP_HOME/.pip_cache"
export CONDA_PKGS_DIRS="$SIGLIP_HOME/.conda_pkgs"
export TMPDIR="$SIGLIP_HOME/tmp"
export PIP_CACHE_DIR="$SIGLIP_HOME/.pip_cache"

if [ ! -x "$ENV_DIR/bin/python" ]; then
  conda create -y -p "$ENV_DIR" python=3.11
fi

PIP="$ENV_DIR/bin/pip"
# 访问 pypi 慢时可加镜像： export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
$PIP install -U pip

# PyTorch cu126（Ampere 及更新的显卡支持 bf16 + SDPA；脚本按 CUDA 12.x 驱动编写）
$PIP install torch torchvision --index-url https://download.pytorch.org/whl/cu126

$PIP install "transformers>=4.50" accelerate peft bitsandbytes "scikit-learn>=1.3" pandas pillow numpy tqdm "huggingface_hub[cli]"

echo "env ready: $ENV_DIR"
echo "PY=$ENV_DIR/bin/python"
