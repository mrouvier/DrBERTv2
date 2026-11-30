#!/bin/bash
# Soumet N jobs enchaînés (--dependency=afterany). Chaque job reprend du dernier checkpoint
# (training.resume=auto) ; un job qui démarre après la fin de l'entraînement (fichier DONE)
# s'arrête immédiatement.
#
#   export SBATCH_ACCOUNT=abc@h100          # optionnel : remplace --account des scripts
#   bash slurm/jz_chain.sh 5 slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml [cle=valeur ...]
set -e
if [ $# -lt 3 ]; then
  echo "usage: $0 <nb_jobs> <script.slurm> <config.yaml> [cle=valeur ...]"
  exit 1
fi
N=$1
SCRIPT=$2
shift 2
mkdir -p logs
PREV=""
for i in $(seq 1 "$N"); do
  if [ -n "$PREV" ]; then
    PREV=$(sbatch --parsable --dependency=afterany:"$PREV" "$SCRIPT" "$@")
  else
    PREV=$(sbatch --parsable "$SCRIPT" "$@")
  fi
  echo "job $i/$N : $PREV"
done
