#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export BASE_MODEL="${BASE_MODEL:-$root/../models/modelscope/Qwen3.5-4B}"
if [[ -d "$root/../deps/peft" ]]; then
    export PYTHONPATH="$root/../deps${PYTHONPATH:+:${PYTHONPATH}}"
fi
if [[ -x /root/miniconda3/envs/llm-cby/bin/python ]]; then
    export PATH="/root/miniconda3/envs/llm-cby/bin:$PATH"
fi
exec python "$root/summarize.py" "$@"
