#!/bin/bash
#SBATCH --job-name=drbert-synthesize
#SBATCH --account=xxx@h100             # votre projet (ou : export SBATCH_ACCOUNT=abc@h100)
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1                   # un GPU par shard (llm.tensor_parallel_size=N avec --gres=gpu:N)
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.out
#
# Usage (depuis la racine du dépôt) :
#   sbatch --array=0-15 slurm/jz_synthesize.slurm configs/synthetic/rephrase.yaml 16 [cle=valeur ...]
#   sbatch slurm/jz_synthesize.slurm configs/synthetic/translate_pubmed.yaml          # un seul shard
# Les documents sont répartis entre les N shards ; un shard qui n'a pas fini en 20 h reprend au lot
# suivant quand on relance le même array (les shards finis s'arrêtent tout de suite).
# vLLM doit être installé dans l'env Python : de préférence un env à part (export DRBERT_ENV=...),
# car vLLM impose sa propre version de torch.

CONFIG=$1
NUM_SHARDS=${2:-1}
if [ -z "$CONFIG" ]; then echo "usage: sbatch [--array=0-(N-1)] $0 <config.yaml> [N] [cle=valeur ...]"; exit 1; fi
shift $(( $# >= 2 ? 2 : 1 ))
if [ "$NUM_SHARDS" -gt 1 ] && [ -z "$SLURM_ARRAY_TASK_ID" ]; then
  echo "N=$NUM_SHARDS shards : soumettez avec --array=0-$((NUM_SHARDS - 1))"; exit 1
fi
if [ -n "$SLURM_ARRAY_TASK_COUNT" ] && [ "$SLURM_ARRAY_TASK_COUNT" != "$NUM_SHARDS" ]; then
  echo "--array a $SLURM_ARRAY_TASK_COUNT tâches mais N=$NUM_SHARDS : utilisez --array=0-$((NUM_SHARDS - 1))"; exit 1
fi
cd "$SLURM_SUBMIT_DIR" || exit 1
source slurm/jz_env.sh h100 || exit 1
# caches de vLLM et de ses noyaux hors de $HOME (quota très faible) ; pas de statistiques d'usage
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SCRATCH/.cache/vllm} XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/.cache}
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

python -u -m drbert.synthesize --config "$CONFIG" --num-shards "$NUM_SHARDS" "$@"
