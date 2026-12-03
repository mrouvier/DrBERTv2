#!/bin/bash
#SBATCH --job-name=drbert
#SBATCH --account=xxx@h100             # votre projet (ou : export SBATCH_ACCOUNT=abc@h100)
#SBATCH --constraint=h100              # nœuds 4 x H100 80 Go
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4            # une tâche (un processus) par GPU
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24             # 96 cœurs / 4 GPU
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu_h100-t3          # t3 : 20 h max | t4 : 100 h | dev : 2 h
#SBATCH --time=20:00:00
#SBATCH --signal=USR1@600              # SIGUSR1 10 min avant la fin : checkpoint puis sortie propre
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#
# Usage (depuis la racine du dépôt) :
#   mkdir -p logs
#   sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml [cle=valeur ...]
#   sbatch --nodes=8 slurm/jz_pretrain.slurm configs/pretrain/mlm.yaml training.micro_batch_size=32
#   bash slurm/jz_chain.sh 5 slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml   # 5 jobs enchaînés
# global_batch_size doit être divisible par micro_batch_size x nombre de GPU ;
# l'accumulation de gradient est calculée automatiquement.

CONFIG=$1
if [ -z "$CONFIG" ]; then echo "usage: sbatch $0 <config.yaml> [cle=valeur ...]"; exit 1; fi
shift
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh h100 || exit 1
python -m drbert.env_check || exit 1

OUTPUT_DIR=$(python -m drbert.pretrain --config "$CONFIG" --print-config "$@" \
  | python -c "import sys, yaml; print(yaml.safe_load(sys.stdin)['output_dir'])") || exit 1
if [ -f "$OUTPUT_DIR/DONE" ]; then
  echo "Entraînement déjà terminé ($OUTPUT_DIR/DONE) : rien à faire."
  exit 0
fi

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
echo "Job $SLURM_JOB_ID | $SLURM_NNODES nœud(s), $SLURM_NTASKS GPU | $CONFIG -> $OUTPUT_DIR | master $MASTER_ADDR:$MASTER_PORT"

srun --kill-on-bad-exit=1 python -u -m drbert.pretrain --config "$CONFIG" "$@"
