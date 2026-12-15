export GLOG_minloglevel=2
export MAGNUM_LOG=quiet
NUM_GPUS=${NUM_GPUS:-1}
NUM_ENVIRONMENTS=${NUM_ENVIRONMENTS:-8}
GPU_IDS="[0"
for ((gpu_id = 1; gpu_id < NUM_GPUS; gpu_id++)); do
      GPU_IDS+=",${gpu_id}"
done
GPU_IDS+="]"

flag1="--exp_name release_r2r
      --run-type train
      --exp-config run_r2r/iter_train.yaml
      SIMULATOR_GPU_IDS ${GPU_IDS}
      TORCH_GPU_IDS ${GPU_IDS}
      GPU_NUMBERS ${NUM_GPUS}
      NUM_ENVIRONMENTS ${NUM_ENVIRONMENTS}
      IL.iters 15000
      IL.lr 1e-5
      IL.log_every 200
      IL.ml_weight 1.0
      IL.sample_ratio 0.75
      IL.decay_interval 3000
      IL.load_from_ckpt False
      IL.is_requeue True
      IL.waypoint_aug  True
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True
      MODEL.pretrained_path pretrained/ETP/mlm.sap_r2r/ckpts/model_step_82500.pt
      "

eval_checkpoint=${FSP_CHECKPOINT:-data/logs/checkpoints/release_r2r/ckpt.iter12000.pth}
eval_name=${FSP_EXP_NAME:-release_r2r}
flag2=" --run-type eval
      --exp-config run_r2r/iter_train.yaml
      SIMULATOR_GPU_IDS ${GPU_IDS}
      TORCH_GPU_IDS ${GPU_IDS}
      GPU_NUMBERS ${NUM_GPUS}
      NUM_ENVIRONMENTS ${NUM_ENVIRONMENTS}
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True
      IL.back_algo control
      "

flag3="--exp_name release_r2r
      --run-type inference
      --exp-config run_r2r/iter_train.yaml
      SIMULATOR_GPU_IDS ${GPU_IDS}
      TORCH_GPU_IDS ${GPU_IDS}
      GPU_NUMBERS ${NUM_GPUS}
      NUM_ENVIRONMENTS ${NUM_ENVIRONMENTS}
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True
      INFERENCE.CKPT_PATH data/logs/checkpoints/release_r2r/ckpt.iter12000.pth
      INFERENCE.PREDICTIONS_FILE preds.json
      IL.back_algo control
      "

mode=$1
case $mode in 
      train)
      echo "###### train mode ######"
      python -m torch.distributed.launch --nproc_per_node="${NUM_GPUS}" --master_port "$2" run.py $flag1
      ;;
      eval)
      echo "###### eval mode ######"
      if [[ -n "${FSP_CHECKPOINT:-}" && ! -f "$eval_checkpoint" ]]; then
            echo "Missing FSP_CHECKPOINT: $eval_checkpoint" >&2
            exit 1
      fi
      python -m torch.distributed.launch --nproc_per_node="${NUM_GPUS}" --master_port "$2" run.py \
            --exp_name "$eval_name" $flag2 EVAL.CKPT_PATH_DIR "$eval_checkpoint"
      ;;
      infer)
      echo "###### infer mode ######"
      python -m torch.distributed.launch --nproc_per_node="${NUM_GPUS}" --master_port "$2" run.py $flag3
      ;;
esac
