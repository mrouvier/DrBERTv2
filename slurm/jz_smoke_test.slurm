#!/bin/bash
#SBATCH --job-name=drbert-smoke
#SBATCH --account=xxx@h100
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#
# Vérifie l'installation sur un GPU H100 avec le corpus jouet (quelques minutes) :
#   mkdir -p logs && sbatch slurm/jz_smoke_test.slurm
# Test multi-GPU / multi-nœuds ensuite, avec un petit modèle :
#   sbatch --qos=qos_gpu_h100-dev --time=00:30:00 --nodes=2 slurm/jz_pretrain.slurm \
#     configs/debug/tiny_rtd.yaml training.micro_batch_size=4 training.precision=bf16 output_dir=debug_run/runs/rtd_multinode

cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh h100 || exit 1
PRECISION=bf16 bash scripts/smoke_test.sh
