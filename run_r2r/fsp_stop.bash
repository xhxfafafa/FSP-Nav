#!/usr/bin/env bash
# From the repository root: train S4 once, then evaluate S4 and S5 with the same head.
set -euo pipefail
export GLOG_minloglevel=2 MAGNUM_LOG=quiet
mode=${1:-}
variant=${2:-S4}
case "$mode:$variant" in
    train:S2|train:S3|train:S4|eval:S2|eval:S3|eval:S4|eval:S5) ;;
    *) echo "Usage: bash run_r2r/fsp_stop.bash train [S2|S3|S4] or eval [S2|S3|S4|S5]" >&2; exit 2 ;;
esac
base=${FSP_CHECKPOINT:-data/logs/checkpoints/release_r2r/ckpt.iter14000.pth}
iters=${FSP_ITERS:-2000}
interval=${FSP_SAVE_EVERY:-200}
gpus=${NUM_GPUS:-1}
envs=${NUM_ENVIRONMENTS:-4}
port=${MASTER_PORT:-29500}
for number in "$iters" "$interval" "$gpus" "$envs"; do
    [[ "$number" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer: $number" >&2; exit 2; }
done
[[ -f "$base" ]] || { echo "Missing ETPNav checkpoint: $base" >&2; exit 1; }
prefix=${FSP_RUN_PREFIX:-fsp_stop}
train_variant=$variant
if [[ "$variant" == S5 ]]; then train_variant=S4; fi
train_name="${prefix}_${train_variant}"
name="$train_name"
ids="[0"
for ((i=1; i<gpus; i++)); do ids+=",$i"; done
ids+="]"
opts=(SIMULATOR_GPU_IDS "$ids" TORCH_GPU_IDS "$ids" GPU_NUMBERS "$gpus"
      NUM_ENVIRONMENTS "$envs" IL.back_algo control IL.is_requeue False
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True FSP.MODE "$variant")
weights=${FSP_WEIGHTS:-}
if [[ "$mode" == train ]]; then
    opts+=(IL.load_from_ckpt True IL.ckpt_to_load "$base" IL.iters "$iters"
           IL.log_every "$interval" IL.lr "${FSP_LR:-0.0001}" IL.waypoint_aug False)
else
    weights=${weights:-data/logs/checkpoints/$train_name/stop.iter$iters.pt}
    name="${prefix}_${variant}_$(basename "$weights" .pt)"
    opts+=(EVAL.CKPT_PATH_DIR "$base" EVAL.fast_eval False)
    export FSP_TRACE_P0=1 FSP_STOP_BIAS=0
fi
if [[ -n "$weights" ]]; then
    [[ -f "$weights" ]] || { echo "Missing stop adapter: $weights" >&2; exit 1; }
    opts+=(FSP.WEIGHTS "$weights")
fi
python -m torch.distributed.launch --nproc_per_node="$gpus" --master_port "$port" run.py \
    --exp_name "$name" --run-type "$mode" --exp-config run_r2r/iter_train.yaml "${opts[@]}"
if [[ "$mode" == eval ]]; then
    folder="data/logs/eval_results/$name"
    traces=()
    baseline=()
    file="p0_$(basename "$base")_val_unseen"
    for ((rank=0; rank<gpus; rank++)); do
        traces+=("$folder/${file}_r${rank}.jsonl")
        if [[ -n "${FSP_BASELINE_DIR:-}" ]]; then
            baseline+=("$FSP_BASELINE_DIR/${file}_r${rank}.jsonl")
        fi
    done
    if [[ -n "${FSP_BASELINE_DIR:-}" ]]; then traces+=(--baseline "${baseline[@]}"); fi
    python fsp_diagnostics.py "${traces[@]}" | tee "$folder/summary.json"
    echo "Report: $folder/summary.json"
fi
