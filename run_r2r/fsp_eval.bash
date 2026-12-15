#!/usr/bin/env bash
# Run from the repository root. No argument = unchanged baseline.
set -euo pipefail
export FSP_CHECKPOINT=${FSP_CHECKPOINT:-data/logs/checkpoints/release_r2r/ckpt.iter14000.pth}
export FSP_STOP_BIAS=${1:-0}
export FSP_TRACE_P0=1
export NUM_GPUS=${NUM_GPUS:-1}
if [[ $# -gt 1 || ! "$FSP_STOP_BIAS" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
    echo "Usage: bash run_r2r/fsp_eval.bash [STOP_LOGIT_BIAS]" >&2
    exit 2
fi
checkpoint_name=$(basename "$FSP_CHECKPOINT")
prefix=${FSP_RUN_PREFIX:-fsp_${checkpoint_name%.pth}}
baseline_name="${prefix}_baseline"
export FSP_EXP_NAME="$baseline_name"
if [[ ! "$FSP_STOP_BIAS" =~ ^-?0+([.]0+)?$ ]]; then
    export FSP_EXP_NAME="${prefix}_bias_${FSP_STOP_BIAS}"
fi

bash run_r2r/main.bash eval "${MASTER_PORT:-29500}"
results=data/logs/eval_results
current=()
baseline=()
for ((rank=0; rank<NUM_GPUS; rank++)); do
    file="p0_${checkpoint_name}_val_unseen_r${rank}.jsonl"
    current+=("$results/$FSP_EXP_NAME/$file")
    baseline+=("$results/$baseline_name/$file")
done
args=("${current[@]}")
if [[ "$FSP_EXP_NAME" != "$baseline_name" && -f "${baseline[0]}" ]]; then
    args+=(--baseline "${baseline[@]}")
fi
summary="$results/$FSP_EXP_NAME/summary.json"
python fsp_diagnostics.py "${args[@]}" | tee "$summary"
echo "Report: $summary"
