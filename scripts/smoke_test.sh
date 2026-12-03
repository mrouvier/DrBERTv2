#!/bin/bash
# Vérifie toute la chaîne sur un corpus jouet (quelques minutes sur CPU) :
# corpus -> tokenizer -> prétraitement -> MLM -> RTD -> RTD+BWR (générateur gelé) -> MoE -> export HF
#
#   bash scripts/smoke_test.sh                       # CPU ou 1 GPU (bash, pas sh)
#   LAUNCHER="torchrun --nproc_per_node=4" PRECISION=bf16 bash scripts/smoke_test.sh
#   Jean Zay (QoS dev) : sbatch slurm/jz_smoke_test.slurm
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${PYTHON:-python}
LAUNCHER=${LAUNCHER:-$PYTHON}
PRECISION=${PRECISION:-fp32}

$PYTHON -m drbert.env_check   # stops here if the Python environment is inconsistent
rm -rf debug_run
$PYTHON -m drbert.data.toy debug_run/corpus/corpus.txt 20000
$PYTHON -m drbert.train_tokenizer --config configs/debug/tokenizer.yaml
$PYTHON -m drbert.preprocess --config configs/debug/preprocess.yaml

for cfg in tiny_mlm tiny_rtd tiny_rtd_bwr tiny_moe_rtd; do
  echo "=================== $cfg"
  $LAUNCHER -m drbert.pretrain --config configs/debug/$cfg.yaml training.precision=$PRECISION
done

$PYTHON -m drbert.export_hf --checkpoint debug_run/runs/mlm --output debug_run/hf/mlm
$PYTHON -m drbert.export_hf --checkpoint debug_run/runs/rtd --part discriminator --output debug_run/hf/rtd
$PYTHON -m drbert.export_hf --checkpoint debug_run/runs/rtd_bwr --part discriminator --output debug_run/hf/rtd_bwr
$PYTHON - <<'EOF'
from transformers import AutoModel, AutoTokenizer, pipeline
tok = AutoTokenizer.from_pretrained("debug_run/hf/rtd_bwr")
model = AutoModel.from_pretrained("debug_run/hf/rtd_bwr")
print("HF discriminator:", type(model).__name__, model(**tok("Le patient présente une fièvre.", return_tensors="pt")).last_hidden_state.shape)
fill = pipeline("fill-mask", model="debug_run/hf/mlm")
print(fill("Le patient présente une [MASK] artérielle.")[:3])
EOF
echo "Smoke test OK"
