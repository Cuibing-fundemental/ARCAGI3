#!/bin/bash
set -eo pipefail
D9=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$D9/../train_env.sh"
cd "$D9"
export ARC_STUDY="$ROOT/pass-20261215" ARC_MODELS="$ROOT/models/modelscope"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 REACH4_GRAPHS=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${GPU:-1}
mkdir -p runs/logs
export CUDA_HOME=/usr/local/cuda
export PATH="$(dirname "$PY"):$CUDA_HOME/bin:$PATH"
export FLASHINFER_WORKSPACE_BASE="$ROOT/cache/flashinfer"
