#!/bin/bash
# Environnement Jean Zay commun aux scripts SLURM.
#   source slurm/jz_env.sh h100   # nœuds GPU H100
#   source slurm/jz_env.sh cpu    # nœuds CPU (tokenizer, prétraitement)
#
# À VÉRIFIER sur Jean Zay : `module avail pytorch-gpu` donne les versions disponibles ;
# changez DRBERT_PYTORCH_MODULE (ou exportez-la avant sbatch) si la version par défaut
# n'existe pas. Le toolkit n'a besoin que de torch>=2.1, transformers, tokenizers,
# numpy et pyyaml (tous fournis par les modules pytorch-gpu de l'IDRIS).

KIND=${1:-h100}
module purge
if [ "$KIND" = "h100" ]; then
  module load arch/h100   # donne accès aux modules compilés pour la partition H100
fi
module load "${DRBERT_PYTORCH_MODULE:-pytorch-gpu/py3/2.6.0}"

export DRBERT_ROOT=${DRBERT_ROOT:-$SLURM_SUBMIT_DIR}
export PYTHONPATH="$DRBERT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

# Pas d'accès internet depuis les nœuds de calcul
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline

# Caches hors de $HOME (quota très faible)
export HF_HOME=${HF_HOME:-$WORK/.cache/huggingface}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SCRATCH/.cache/torchinductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCRATCH/.cache/triton}
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true
