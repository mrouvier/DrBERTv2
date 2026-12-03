#!/bin/bash
#SBATCH --job-name=drbert-tokenizer
#SBATCH --account=xxx@cpu              # heures CPU du projet (ou : sbatch -A abc@cpu ...)
#SBATCH --partition=prepost            # nœuds pré/post-traitement à grande mémoire ; sinon cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#
# Usage : mkdir -p logs && sbatch slurm/jz_train_tokenizer.slurm configs/tokenizer/wordpiece_32k.yaml [cle=valeur ...]
# La mémoire nécessaire croît avec le nombre de mots distincts de l'échantillon : quelques Go
# de texte (corpus.max_characters / corpus.sample_rate) suffisent pour 32k tokens.

CONFIG=$1
if [ -z "$CONFIG" ]; then echo "usage: sbatch $0 <config.yaml> [cle=valeur ...]"; exit 1; fi
shift
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh cpu || exit 1
python -m drbert.env_check || exit 1

python -u -m drbert.train_tokenizer --config "$CONFIG" num_threads="$SLURM_CPUS_PER_TASK" "$@"
