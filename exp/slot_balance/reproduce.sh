#!/usr/bin/env bash
# Run from the repository root. Use a fresh output directory.
set -euo pipefail
root=${1:?Specify a new output directory}
archive=${2:-/mnt/raid0/RecursiveCompressor/experiments/soft-logkv-20261216}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
# One process per device. DEVICE_LIST can be e.g. 0,1,2,3,4,5.
IFS=, read -ra devices <<< "${DEVICE_LIST:-${CUDA_VISIBLE_DEVICES:-0}}"
mkdir "$root"
"$python_bin" -m exp.slot_balance.reference "$archive" "$root"
for seed in {0..7}; do
    "$python_bin" -m exp.soft_logkv.audit "$root" --replay dialogue "$seed"
done
for seed in 0 1; do
    "$python_bin" -m exp.soft_logkv.audit "$root" --replay selective "$seed"
done
"$python_bin" -c 'from exp.slot_balance.audit import JOBS
for job in JOBS:
    if job[1] != "mild-post":
        print(*job)' > "$root/jobs"

run_experiment() {
    local task=$1 variant=$2 seed=$3 folder="$root/$1-$2-$3"
    if [[ ! -f "$folder/final.pt" ]]; then
        "$python_bin" -m exp.slot_balance.train "$variant" "$seed" "$folder" --task "$task" > "$folder.log" 2>&1
    fi
    if [[ "$task" == selective ]]; then
        "$python_bin" -m exp.slot_balance.selective "$folder" > "$folder/eval.log" 2>&1
    else
        if [[ ! -f "$folder/dialogue/summary.json" ]]; then
            "$python_bin" -m exp.slot_balance.evaluate "$folder" > "$folder/eval.log" 2>&1
        fi
        "$python_bin" -m exp.slot_balance.diagnose "$folder" > "$folder/diag.log" 2>&1
        "$python_bin" -m exp.slot_balance.conditional "$folder"
    fi
}

pids=()
for index in "${!devices[@]}"; do
    (
        export CUDA_VISIBLE_DEVICES="${devices[index]}"
        awk -v i="$index" -v k="${#devices[@]}" '(NR-1)%k==i' "$root/jobs" |
            while read -r task variant seed; do
                run_experiment "$task" "$variant" "$seed"
            done
    ) &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi

"$python_bin" -m exp.slot_balance.intervene "$root" {0..7}
"$python_bin" -m exp.slot_balance.audit "$root" "$root/report"
"$python_bin" -m exp.slot_balance.plot "$root/report"
"$python_bin" -m exp.slot_balance.aggregate "$root/report"
"$python_bin" -m exp.slot_balance.confirm "$root/dialogue-mild-2" "$root/confirmation"
cp "$root/confirmation/summary.json" "$root/report/confirmation.json"
