#!/usr/bin/env bash
# One lock covers every stage. CUDA never sees more than one GPU.
set -euo pipefail
exec 9>gpu0.lock
flock 9
prior="$1"
shift
test -s "$prior.done"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
select_device() {
    local pair id free need="$1"
    while true; do
        pair="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | sort -k2nr | head -n1)"
        read -r id free <<< "$pair"
        if [[ "$free" -ge "$need" ]]; then
            export CUDA_VISIBLE_DEVICES="$id"
            echo "Device $id available memory $free MiB"
            date -u
            return
        fi
        echo "Waiting for one device with $need MiB"
        sleep 90
    done
}
size="$1"
out="$2"
seed="$3"
shift 3
if [[ "$size" == 4B ]]; then batch=4; infer=16; need=18500; else batch=2; infer=10; need=28600; fi
args=(--size "$size" --inference "$infer" --batch "$batch" --seed "$seed")
for phase in "$@"; do
    echo "Phase $phase $out"
    select_device "$need"
    case "$phase" in
        base) "$PY" evaluate.py "${args[@]}" --out "$out/base" ;;
        sft) "$PY" supervised.py "${args[@]}" --out "$out" ;;
        rl) "$PY" reinforce.py "${args[@]}" --out "$out" ;;
        alt-base) "$PY" aligned.py validate; "$PY" aligned.py base "${args[@]}" --out "$out/base" ;;
        alt-sft) "$PY" aligned.py sft "${args[@]}" --out "$out" ;;
        alt-rl) "$PY" aligned.py rl "${args[@]}" --out "$out" ;;
        hierarchical) "$PY" switch_readout.py "${args[@]}" --out "$out" ;;
        checks) "$PY" intervene.py "${args[@]}" --out "$out" ;;
        *) echo "Unrecognized stage"; exit 2 ;;
    esac
    date -u
done
echo success > "$JOB.done"
