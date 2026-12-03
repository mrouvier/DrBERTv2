#!/bin/bash
# Environnement Jean Zay commun aux scripts SLURM.
#   source slurm/jz_env.sh h100   # nœuds GPU H100
#   source slurm/jz_env.sh cpu    # nœuds CPU (tokenizer, prétraitement)
#
# Deux façons d'avoir Python / PyTorch, à ne JAMAIS mélanger (sinon : paquets d'une autre
# version de Python, ou erreur du type "libtorch_cuda.so: undefined symbol: ncclCommResume") :
#
#  1. Module IDRIS (par défaut). À VÉRIFIER : `module avail pytorch-gpu` donne les versions ;
#     exportez DRBERT_PYTORCH_MODULE=pytorch-gpu/py3/<version> si la valeur par défaut n'existe pas.
#  2. Votre propre env (venv ou conda) : export DRBERT_ENV=$WORK/envs/DrBERTv2 avant sbatch.
#     Aucun module n'est alors chargé ; l'env doit contenir torch, transformers, tokenizers,
#     numpy et pyyaml (pip install dans l'env, sans --user).
#
# Vérification : python -m drbert.env_check

KIND=${1:-h100}
export DRBERT_ROOT=${DRBERT_ROOT:-$SLURM_SUBMIT_DIR}

module purge
if [ -n "$DRBERT_ENV" ]; then
  if [ ! -x "$DRBERT_ENV/bin/python" ]; then
    echo "DRBERT_ENV=$DRBERT_ENV : $DRBERT_ENV/bin/python introuvable" >&2
    return 1 2>/dev/null || exit 1
  fi
  export PATH="$DRBERT_ENV/bin:$PATH"
  export PYTHONNOUSERSITE=1            # ignore ~/.local (paquets installés avec --user)
  export PYTHONPATH="$DRBERT_ROOT"     # ignore tout PYTHONPATH hérité du shell
else
  if [ "$KIND" = "h100" ]; then
    module load arch/h100   # donne accès aux modules compilés pour la partition H100
  fi
  module load "${DRBERT_PYTORCH_MODULE:-pytorch-gpu/py3/2.6.0}"
  export PYTHONPATH="$DRBERT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONUNBUFFERED=1

# Pas d'accès internet depuis les nœuds de calcul
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline

# Caches hors de $HOME (quota très faible)
export HF_HOME=${HF_HOME:-$WORK/.cache/huggingface}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SCRATCH/.cache/torchinductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCRATCH/.cache/triton}
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true
