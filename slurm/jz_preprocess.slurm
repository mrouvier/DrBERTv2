#!/bin/bash
#SBATCH --job-name=drbert-preprocess
#SBATCH --account=xxx@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.out
#
# Usage :
#   sbatch slurm/jz_preprocess.slurm configs/preprocess/corpus.yaml                   # un seul job
#   sbatch --array=0-15 slurm/jz_preprocess.slurm configs/preprocess/corpus.yaml 16   # 16 shards
# Avec N shards, les fichiers d'entrée sont répartis entre les jobs et chaque job écrit
# <output_prefix>_<shard> (cf. data.train: [".../train_?????"] dans la config de pré-entraînement).

CONFIG=$1
NUM_SHARDS=${2:-1}
if [ -z "$CONFIG" ]; then echo "usage: sbatch [--array=0-(N-1)] $0 <config.yaml> [N] [cle=valeur ...]"; exit 1; fi
shift $(( $# >= 2 ? 2 : 1 ))
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh cpu || exit 1
python -m drbert.env_check || exit 1
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -u -m drbert.preprocess --config "$CONFIG" --num-shards "$NUM_SHARDS" "$@"
