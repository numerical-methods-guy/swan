#!/bin/bash -l
#SBATCH --export=USER,LOGNAME,HOME,MAIL,PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
#SBATCH --job-name=tkdv_train_amse_cont2
#SBATCH --account=eccc_pegasus_mrd__gpu_a100
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:2
#SBATCH --mem=256G
#SBATCH --time=13:30:00
#SBATCH --output=/fs/hestia_Heccc/rpnatm/avg000/work/logs/%j.log
#SBATCH --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04"

set -euo pipefail

REPO="/home/avg000/swan"
PY="/home/avg000/miniconda3/envs/swan/bin/python"
BASE_SAVEDIR="/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_datasets/upstream/train_weights"

DATE="$(date +%Y%m%d)"
RUN_IDX=1
while [[ -d "$BASE_SAVEDIR/${DATE}_run${RUN_IDX}" ]]; do
  RUN_IDX=$((RUN_IDX + 1))
done
SAVEDIR="$BASE_SAVEDIR/${DATE}_run${RUN_IDX}"
mkdir -p "$SAVEDIR"

LOGDIR="/fs/hestia_Heccc/rpnatm/avg000/work/logs"
mkdir -p "$LOGDIR"

UPSTREAM_DIR="/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_datasets/samples"
FOLD="tkdv_gibbs_dt1.0_dtsolver0.01_20261115"

cd "$REPO"

TS="$(date +%Y%m%d_%H%M%S)"
LOGFILE="$LOGDIR/tkdv_train_upstream_5_multi_amse_cont2_${TS}.log"
GPU_LOGFILE="$LOGDIR/tkdv_train_upstream_5_multi_amse_cont2_${TS}_gpu.log"
FAIL_SUMMARY="$LOGDIR/failures_tkdv_train_upstream_5_multi_amse_cont2_${TS}.txt"
: > "$FAIL_SUMMARY"
: > "$GPU_LOGFILE"

echo "Host: $(hostname)"        | tee -a "$LOGFILE"
echo "Job ID: $SLURM_JOB_ID"   | tee -a "$LOGFILE"
echo "Time: $(date)"           | tee -a "$LOGFILE"
echo "GPU:"                    | tee -a "$LOGFILE"
nvidia-smi 2>&1                | tee -a "$LOGFILE" || true

$PY -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())" 2>&1 | tee -a "$LOGFILE"

log_gpu_usage() {
  while true; do
    echo "=== GPU SNAPSHOT: $(date) ===" >> "$GPU_LOGFILE"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory \
      --format=csv,noheader,nounits >> "$GPU_LOGFILE" 2>/dev/null || true
    sleep 30
  done
}
log_gpu_usage &
GPU_MONITOR_PID=$!
echo "GPU monitor PID: $GPU_MONITOR_PID  log: $GPU_LOGFILE" | tee -a "$LOGFILE"

cp "$0" "$SAVEDIR/tkdv_train_upstream_5_multi_amse_cont2_${TS}.slurm"
mkdir -p "$REPO/old_scripts/${DATE}" || true
cp "$0" "$REPO/old_scripts/${DATE}/tkdv_train_upstream_5_multi_amse_cont2_${TS}.slurm" || true

export PYTHONPATH="$REPO"
srun --cpus-per-task=2 $PY Training/tkdv_train.py \
  --config config_tkdv.yaml \
  --training.save_dir "$SAVEDIR" \
  --experiment.name tkdv_train_upstream_5_multi_amse_cont2_${TS} \
  --training.pretrain_epochs 1000 \
  --training.finetune_epochs 0 \
  --training.learning_rate 0.000002 \
  --start_ckpt "/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_datasets/upstream/train_weights/20261223_run3/tkdv_train_upstream_5_multi_amse_cont1_20261223_072637/version_0/checkpoints/pretrain-epoch=999-val_loss=0.0001.ckpt" \
  --data.batch_size 16 \
  --model.paradis.hidden_dim 48 \
  --model.paradis.num_layers 4 \
  --model.paradis.num_encoder_layers 4 \
  --model.paradis.num_vels 8 \
  --model.paradis.diffusion_size 12 \
  --model.paradis.reaction_size 6 \
  --model.paradis.bias_channels 3 \
  --loss.loss_function amse_1d \
  --n_rollout_steps 12 \
  --input_step_idx 0 \
  --train_ic_dict '{"seed_0": [256, "'"$UPSTREAM_DIR"'/seed_0/'"$FOLD"'"], "seed_1": [256, "'"$UPSTREAM_DIR"'/seed_1/'"$FOLD"'"], "seed_2": [256, "'"$UPSTREAM_DIR"'/seed_2/'"$FOLD"'"], "seed_3": [256, "'"$UPSTREAM_DIR"'/seed_3/'"$FOLD"'"], "seed_4": [256, "'"$UPSTREAM_DIR"'/seed_4/'"$FOLD"'"], "seed_5": [256, "'"$UPSTREAM_DIR"'/seed_5/'"$FOLD"'"], "seed_6": [256, "'"$UPSTREAM_DIR"'/seed_6/'"$FOLD"'"]}' \
  --val_ic_dict   '{"seed_7": [256, "'"$UPSTREAM_DIR"'/seed_7/'"$FOLD"'"]}' \
  --devices 2 \
  --data.num_workers 2 \
  --training.gradient_checkpointing true \
  2>&1 | tee -a "$LOGFILE"

RC=$?
kill "$GPU_MONITOR_PID" 2>/dev/null || true
wait "$GPU_MONITOR_PID" 2>/dev/null || true

if [[ $RC -ne 0 ]]; then
  echo "[FAIL] $(date) rc=$RC" | tee -a "$LOGFILE" >> "$FAIL_SUMMARY"
  echo "Training failed but job exiting cleanly." | tee -a "$LOGFILE"
else
  echo "[OK] $(date) rc=0" | tee -a "$LOGFILE"
fi

echo "DONE: $(date)" | tee -a "$LOGFILE"
exit 0
