#!/bin/bash
REPO="/home/avg000/swan"
PY="/home/avg000/miniconda3/envs/swan/bin/python"

CKPT="/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_datasets/upstream/train_weights/20261214_run1/tkdv_train_upstream_5_multi_amse_20261214_130505/version_0/checkpoints/pretrain-epoch=350-val_loss=0.0002.ckpt"
STATS="/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_datasets/upstream/train_weights/20261214_run1/stats.pt"
IC_FOLDER="/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_datasets/samples_unstable_initial_condition/seed_0/tkdv_gibbs_dt1.0_dtsolver0.01_20261211"
OUT="/fs/hestia_Heccc/rpnatm/avg000/work/tkdv_forecast_results/amse/upstream_unstable"

mkdir -p "$OUT"

sbatch --job-name="fc_amse_ups_unstab" \
  --account=eccc_pegasus_mrd__gpu_a100 \
  --partition=gpu_a100 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
  --mem=32G --time=00:20:00 \
  --output="/fs/hestia_Heccc/rpnatm/avg000/work/logs/fc_amse_upstream_unstable_%j.log" \
  --comment="image=registry.maze.science.gc.ca/ssc-hpcs/generic-job:ubuntu22.04" \
  --wrap="cd $REPO && PYTHONPATH=$REPO $PY tkdv_forecast.py \
    --config config_tkdv.yaml \
    --checkpoint '$CKPT' \
    --stats_path '$STATS' \
    --ic_type precomputed \
    --precomputed_folder '$IC_FOLDER' \
    --num_ics 30 \
    --ic_start_index 0 \
    --autoreg_steps 40 \
    --output_dir '$OUT' \
    --device cuda \
    --model.paradis.hidden_dim 48 \
    --model.paradis.num_layers 4 \
    --model.paradis.num_encoder_layers 4 \
    --model.paradis.num_vels 8 \
    --model.paradis.diffusion_size 12 \
    --model.paradis.reaction_size 6 \
    --model.paradis.bias_channels 3"
echo "Submitted amse forecast: upstream_unstable"
