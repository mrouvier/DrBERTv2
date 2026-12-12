#!/bin/bash
#SBATCH --job-name=drbert-masking-vocab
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
# Table de masquage des stratégies pmi, difference et domain_pmi (objective.masking.strategy) :
#   sbatch slurm/jz_masking_vocab.slurm configs/pretrain/mlm_pmi.yaml [cle=valeur ...]
# Lit la config de pré-entraînement elle-même. Compte les n-grammes du corpus du domaine
# (masking.domain_frequencies), et pour difference / domain_pmi ceux d'un corpus généraliste
# (masking.reference_frequencies), puis écrit masking.vocabulary_path (+ un listing .tsv).
# Les comptes existants sont réutilisés : lancer pmi puis domain_pmi ne recompte pas le corpus.
# Pas d'internet sur les nœuds : difference.embedding_model doit être un dossier local.

CONFIG=$1
if [ -z "$CONFIG" ]; then echo "usage: sbatch $0 <config.yaml> [cle=valeur ...]"; exit 1; fi
shift
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh cpu || exit 1
python -m drbert.env_check || exit 1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -u -m drbert.masking_vocab --config "$CONFIG" "$@"
