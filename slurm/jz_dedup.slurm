#!/bin/bash
#SBATCH --job-name=drbert-dedup
#SBATCH --account=xxx@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#
# Usage :
#   sbatch slurm/jz_dedup.slurm configs/dedup/corpus.yaml [cle=valeur ...]
# Un seul job : les doublons sont cherchés sur tout le corpus à la fois (les fichiers sont répartis
# entre les CPU du nœud).

CONFIG=$1
if [ -z "$CONFIG" ]; then echo "usage: sbatch $0 <config.yaml> [cle=valeur ...]"; exit 1; fi
shift
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh cpu || exit 1
python -m drbert.env_check || exit 1

python -u -m drbert.dedup --config "$CONFIG" "$@"
