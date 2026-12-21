#!/usr/bin/env bash
# Run the base and supervised conditions serially on a single GPU.
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then echo "Please select one GPU"; exit 2; fi
if [[ -f ../train_env.sh && -d ../official-mixed-v1/data ]]; then
    source ../train_env.sh
    cd "$here"
else
    PY="${PY:-python}"
    "$PY" pack.py
    "$PY" -m zipfile -e inputs.zip .
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root="${1:-runs/reproduction}"
seed="${2:-4711}"
if [[ -e "$root" ]]; then echo "Output path already exists"; exit 2; fi
mkdir -p "$root"
"$PY" world.py
"$PY" induction.py
"$PY" perception.py
"$PY" branches.py
"$PY" test_integrity.py
"$PY" verify.py --split
for size in 4B 9B; do
    if [[ "$size" == 4B ]]; then batch=4; infer=16; else batch=2; infer=10; fi
    dir="$root/$size"
    args=(--size "$size" --precision bf16 --seed "$seed" --batch "$batch" --inference "$infer")
    "$PY" evaluate.py "${args[@]}" --out "$dir/base"
    "$PY" supervised.py "${args[@]}" --out "$dir"
    "$PY" verify.py --options "$dir/base" "$dir/sft" "$dir"/epoch{1,2,3}
done
