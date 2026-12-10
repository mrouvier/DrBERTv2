# DrBERTv2 — toolkit de pré-entraînement d'encodeurs DeBERTaV3 / CamemBERTaV2

Toolkit PyTorch pour pré-entraîner des encodeurs de type BERT avec l'architecture
**DeBERTaV3** (celle de **CamemBERTaV2**), configurable entièrement en **YAML**, et lançable en
**multi-GPU / multi-nœuds** (DDP, `srun` sur Jean Zay ou `torchrun`).

| Objectif (`objective.type`) | Description |
|---|---|
| `mlm` | Masked Language Modeling (80/10/10, masquage par token ou par mot entier, EMD optionnel) |
| `rtd` | Replaced Token Detection, ELECTRA / DeBERTaV3 : générateur MLM entraîné conjointement, partage d'embeddings GDES / ES |
| `rtd_bwr` | RTD + Boundary-Window Reconstruction, recette [ModernELECTRA](https://arxiv.org/abs/2611.31495) : générateur pré-entraîné **gelé** + reconstruction de fenêtres |

L'option **Mixture-of-Experts** (`model.moe.enabled: true`) est orthogonale : elle se combine
avec n'importe quel objectif (`moe_mlm.yaml`, `moe_rtd.yaml`, `moe_rtd_bwr.yaml`).

## Sommaire

1. [Installation](#installation)
2. [Pipeline](#pipeline) : tokenizer → prétraitement → pré-entraînement → export
3. [Configuration YAML](#configuration-yaml)
4. [Multi-GPU sur Jean Zay](#multi-gpu-sur-jean-zay)
5. [Détails d'implémentation](#détails-dimplémentation)
6. [Tests](#tests)
7. [À vérifier / limites](#à-vérifier--limites)

```
drbert/
  config.py                 schémas des configs (dataclasses), héritage YAML, surcharges
  tokenization/             entraînement du tokenizer (HF tokenizers), infos de vocabulaire
  data/                     lecture du corpus, prétraitement binaire, dataset packé, masquage
  model/deberta.py          encodeur DeBERTa-v2/v3 (identique à transformers.DebertaV2Model)
  model/moe.py              couche Mixture-of-Experts
  model/heads.py            têtes MLM (+EMD), RTD, BWR
  objectives/               MLM, RTD / RTD+BWR
  training/                 boucle DDP, optimiseur/schedulers, checkpoints, logs
  train_tokenizer.py  preprocess.py  pretrain.py  export_hf.py  env_check.py   (points d'entrée)
configs/  tokenizer/ preprocess/ pretrain/ debug/
slurm/    scripts Jean Zay (tokenizer, prétraitement, pré-entraînement, chaînage, smoke test)
tests/    70 tests (équivalence avec transformers, MoE, données, runs complets, DDP, signaux)
```

## Installation

Dépendances : `torch>=2.1`, `transformers`, `tokenizers`, `numpy`, `pyyaml` (+ `tensorboard`,
`wandb`, `pyarrow` optionnels). Elles sont fournies par les modules `pytorch-gpu` de l'IDRIS :
**aucune installation n'est nécessaire** sur Jean Zay, les scripts ajoutent le dépôt au
`PYTHONPATH`.

```bash
git clone https://github.com/mrouvier/DrBERTv2.git $WORK/DrBERTv2 && cd $WORK/DrBERTv2
mkdir -p logs
```

**Environnement Python sur Jean Zay : l'un OU l'autre, jamais les deux.** Charger un module IDRIS
et activer en plus un env personnel provoque deux types d'erreurs :
- des paquets d'une autre version de Python récupérés via `PYTHONPATH` ;
- des erreurs comme `libtorch_cuda.so: undefined symbol: ncclCommResume`, quand la NCCL du module
  passe devant celle de torch.

1. **Module IDRIS** (par défaut) : `module avail pytorch-gpu`, puis
   `export DRBERT_PYTORCH_MODULE=pytorch-gpu/py3/<version>` avant `sbatch`. La valeur par défaut est
   dans `slurm/jz_env.sh`.
2. **Env personnel** (venv ou conda) : il doit contenir torch, transformers, tokenizers, numpy et
   pyyaml. Faites `export DRBERT_ENV=$WORK/envs/DrBERTv2` avant `sbatch`. Aucun module n'est alors
   chargé, et le `PYTHONPATH` hérité comme `~/.local` sont ignorés.

`python -m drbert.env_check` vérifie l'environnement (versions, chemins, NCCL). Les scripts SLURM et
le smoke test l'exécutent au démarrage.

Le compte de projet se règle avec `export SBATCH_ACCOUNT=<projet>@h100`, avec `sbatch -A ...`, ou en
éditant `--account` dans les scripts.

Hors Jean Zay : `pip install -e .` (ou simplement `PYTHONPATH=$PWD`).

Vérification rapide de toute la chaîne sur un corpus jouet (quelques minutes, CPU ou GPU) :

```bash
bash scripts/smoke_test.sh            # local
sbatch slurm/jz_smoke_test.slurm      # Jean Zay, QoS dev, 1 H100
```

## Pipeline

### Étape 1 — Tokenizer

`configs/tokenizer/wordpiece_32k.yaml` reproduit le tokenizer de CamemBERTaV2 :
- WordPiece 32 768, avec `[PAD]=0 [CLS]=1 [SEP]=2 [UNK]=3 [MASK]=4` ;
- tokens `\n` et `\t` ;
- séquences d'emojis découpées ;
- nombres en groupes de 2 chiffres ;
- élisions `l'`, `qu'`, `lorsqu'` conservées avec leur apostrophe.

Les types `unigram` / `bpe` (style SentencePiece, DeBERTaV3) et `bytelevel_bpe` (RoBERTa /
ModernBERT) sont aussi disponibles.

```bash
# éditer corpus.files et output_dir, puis :
sbatch slurm/jz_train_tokenizer.slurm configs/tokenizer/wordpiece_32k.yaml
# ou en local : python -m drbert.train_tokenizer --config configs/tokenizer/wordpiece_32k.yaml vocab_size=50000
```

Formats d'entrée :
- `.txt` : 1 document par ligne, ou documents séparés par une ligne vide (`txt_mode: paragraph`) ;
- `.jsonl` : champ `text` ;
- `.parquet` ;
- versions `.gz` acceptées.

Le dossier de sortie est un tokenizer Hugging Face standard (`AutoTokenizer.from_pretrained`). Il
contient aussi `drbert_tokenizer_stats.json` (tokens par mot, taux d'`[UNK]`), utile pour comparer
des tokenizers. Un tokenizer existant convient aussi, par exemple celui d'`almanach/camembertav2-base`
téléchargé au préalable : il suffit d'indiquer son dossier dans `tokenizer:`.

### Étape 2 — Prétraitement

Le corpus est tokenisé une fois pour toutes en un flux binaire `uint16` (`.bin/.idx/.json`) lu en
memmap pendant l'entraînement. Il n'y a pas de padding : les séquences sont des fenêtres contiguës
`[CLS] … [SEP]`, et les documents sont séparés par `[SEP]`, comme le FULL-SENTENCES de RoBERTa.

```bash
sbatch slurm/jz_preprocess.slurm configs/preprocess/corpus.yaml                   # 1 job
sbatch --array=0-15 slurm/jz_preprocess.slurm configs/preprocess/corpus.yaml 16   # 16 shards en parallèle
```

Avec `valid_every: 2000`, un document sur 2000 va dans `<prefix>_valid`. Avec N shards, utilisez
`data.train: [".../train_?????"]` et `data.valid: [".../train_?????_valid"]`.

### Étape 3 — Pré-entraînement

```bash
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm.yaml             # MLM
sbatch slurm/jz_pretrain.slurm configs/pretrain/debertav3/mlm.yaml   # MLM, hyper-paramètres de DeBERTa-v3 Base
sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml             # RTD (DeBERTaV3 / CamemBERTaV2)

sbatch slurm/jz_pretrain.slurm configs/pretrain/generator_mlm.yaml   # RTD+BWR (ModernELECTRA) : 1) générateur
sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd_bwr.yaml         #                           2) discriminateur

sbatch slurm/jz_pretrain.slurm configs/pretrain/moe_rtd.yaml         # MoE (+ moe_mlm, moe_rtd_bwr)
sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd_stage2_1024.yaml # étape 2 « contexte 1024 » de CamemBERTaV2
```

N'importe quelle valeur se surcharge en fin de ligne :
`sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml training.max_steps=50000 model.moe.enabled=true`.

Un run produit dans `output_dir` :
- `config.yaml` (config résolue) ;
- `metrics.jsonl` et `tensorboard/` ;
- `checkpoint-XXXXXXXX/` (les `keep_last` derniers), plus le pointeur `latest` ;
- `DONE` à la fin.

### Étape 4 — Export Hugging Face

```bash
python -m drbert.export_hf --checkpoint $SCRATCH/drbertv2/runs/base-rtd --part discriminator --output $WORK/drbertv2/hf/drbertv2-base
python -m drbert.export_hf --checkpoint $SCRATCH/drbertv2/runs/base-mlm --output $WORK/drbertv2/hf/drbertv2-base-mlm
```

Le modèle exporté (`deberta-v2`, avec le tokenizer) se charge avec
`AutoModel.from_pretrained(...)`, comme `almanach/camembertav2-base`. L'export recalcule les
sorties avec `transformers` et vérifie l'écart (~1e-6) :
- pour le RTD, les embeddings GDES `E_G + E_Δ` sont fusionnés ;
- `--part generator` exporte le générateur.

**Modèles MoE.** `transformers` n'a pas de DeBERTa à experts. Un modèle MoE est donc exporté avec
le code de ses classes (`trust_remote_code`) : `configuration_drbert_moe.py`,
`modeling_drbert_moe.py`, plus `deberta.py` et `moe.py`, copiés du toolkit. Il se charge avec
`AutoModel`, `AutoModelForMaskedLM`, `AutoModelForTokenClassification` ou
`AutoModelForSequenceClassification`, en passant `trust_remote_code=True`.
- L'export vérifie les sorties deux fois : en mémoire, puis une fois le modèle rechargé depuis le
  dossier.
- Le routage exporté est `dropless` : la sortie d'un token ne dépend pas des autres tokens du
  batch.
- Pendant le fine-tuning, la perte de la tâche inclut la perte auxiliaire des couches MoE, avec
  les poids du pré-entraînement (`moe.aux_loss_weight` et `moe.z_loss_weight` dans
  `config.json` ; mettez 0 pour l'enlever).
- Pour ne fine-tuner que les parties non MoE, mettez `"freeze": true` dans `moe` de
  `config.json`. Le routeur et les experts gardent alors leurs poids pré-entraînés : ils
  sont chargés sans gradient, et le `Trainer` les laisse hors de son optimiseur. Faites-le
  dans une copie de l'export : DrBenchmark la traite comme un autre modèle, avec ses propres
  runs.
- `drbert.export.load_native_model(<checkpoint>)` recharge toujours le modèle natif.

**Évaluation avec [DrBenchmark](https://github.com/DrBenchmark/DrBenchmark).** Le dossier exporté
s'utilise comme un modèle du Hub, sans téléchargement (mode hors ligne). On l'ajoute aux encodeurs
de `models.yaml`, avec un chemin absolu, puis on le désigne par son nom court :

```yaml
encoders:
  DrBERTv2-base: /chemin/absolu/drbertv2/hf/drbertv2-base
```

- Le chemin entre dans le nom des runs : choisissez-le définitivement avant de lancer les runs.
  Écrivez-le en toutes lettres : un YAML ne remplace pas `$WORK`.
- Un modèle MoE exécute son propre code. DrBenchmark ne l'accepte que si `config.yaml` le nomme,
  par le même chemin absolu, sans `/` final. Sinon, DrBenchmark refuse le modèle et affiche la
  ligne à ajouter :

  ```yaml
  trust_remote_code:
    - /chemin/absolu/drbertv2/hf/drbertv2-base-moe
  ```
- DrBenchmark demande transformers < 5. Faites l'export dans un environnement qui respecte cette
  contrainte, par exemple celui de DrBenchmark (il a tout ce que l'export utilise). Le
  tokenizer est de toute façon écrit pour être relu par transformers 4 comme 5.
- Les 34 tâches de DrBenchmark ont été vérifiées sur données synthétiques avec un discriminateur
  RTD, un modèle MLM et un modèle MLM à experts exportés.

## Configuration YAML

- **Héritage** : `inherit: base.yaml` ou `inherit: [rtd.yaml, fragments/moe.yaml]`, avec fusion
  récursive. Chaque config d'objectif ne contient que ce qui diffère de `base.yaml`.
- **Variables d'environnement** : `$SCRATCH`, `${WORK}`… sont développées. Un avertissement
  apparaît si l'une d'elles n'est pas définie.
- **Vérification stricte** : une clé inconnue (faute de frappe) ou une valeur invalide arrête le
  lancement, avec la liste des clés valides.
- `python -m drbert.pretrain --config X.yaml --print-config [surcharges]` affiche la config
  résolue sans rien lancer.

Les schémas complets, avec leurs valeurs par défaut, sont dans [`drbert/config.py`](drbert/config.py).
Les options principales :

| Section | Clés importantes |
|---|---|
| `data` | `train`/`valid` (préfixes, glob, `{path, repeat}` pour sur-échantillonner), `max_seq_length`, `num_workers` |
| `model` | architecture DeBERTa (`hidden_size`, `num_hidden_layers`, `position_buckets`, `share_att_key`, `embedding_size`…), `attention_implementation: sdpa\|eager`, `gradient_checkpointing`, `moe.*` |
| `objective.masking` | `mask_prob`, `mask_token_prob`, `random_token_prob`, `whole_word` |
| `objective.generator` | `mode: joint\|frozen`, `model` (surcharges : générateur = discriminateur + surcharges), `checkpoint` (mode frozen), `loss_weight`, `enhanced_mask_decoder` |
| `objective.rtd` | `loss_weight` (50 DeBERTaV3, 1 ModernELECTRA), `embedding_sharing: gdes\|es\|copy\|none`, `head: debertav3\|electra\|modernelectra`, `temperature` / `temperature_schedule` |
| `objective.bwr` | `loss_weight` (0.003), `min_width`/`max_width` (3/12), `transform`, `target_fraction`, `chunk_size` |
| `optimizer` | AdamW (`lr`, `betas`, `eps`, `weight_decay`, `lr_multipliers` par sous-chaîne de nom) |
| `scheduler` | `constant`, `linear`, `cosine`, `polynomial` (`power`), `wsd` (`decay_ratio`, `decay_shape: linear\|sqrt\|cosine`), `warmup_steps`, `min_lr_ratio` |
| `training` | `max_steps`, `global_batch_size`, `micro_batch_size`, `precision: bf16\|fp16\|fp32`, `grad_clip`, `compile`, `eval_every`, `save_every`, `resume`, `init_from` |

## Multi-GPU sur Jean Zay

- **Un processus par GPU** : `srun` lance 4 tâches par nœud H100. Le toolkit lit `SLURM_PROCID`,
  `SLURM_LOCALID` et `SLURM_NTASKS`, sans `idr_torch` ni `torchrun`. `torchrun` reste possible
  hors SLURM.
- **Taille de batch indépendante du nombre de GPU.** `global_batch_size` est le nombre de
  séquences par pas d'optimisation. L'accumulation vaut `global_batch_size / (micro_batch_size × nb_GPU)`
  et doit être entière. On passe de 4 à 8 nœuds avec `sbatch --nodes=8 …` sans changer la config,
  et les résultats restent comparables.
- **Données déterministes et reprenables.** L'ordre des séquences ne dépend que de
  `(seed, position)`, grâce à une permutation pseudo-aléatoire en O(1) mémoire. Une reprise au pas
  `s` repart exactement de là, même avec un autre nombre de GPU.
- **Fin d'allocation.** `#SBATCH --signal=USR1@600` prévient le job 10 min avant la limite. Le run
  sauvegarde un checkpoint et sort proprement ; les workers du DataLoader ignorent ce signal.
- **Enchaînement.** `bash slurm/jz_chain.sh 5 slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml`
  soumet 5 jobs dépendants. Chacun reprend du dernier checkpoint (`training.resume: auto`), et ceux
  qui démarrent après `DONE` s'arrêtent tout de suite.
- **Logs.** Le log affiche `loss`, les métriques de l'objectif, `lr`, `grad_norm`, `tokens_per_sec`
  et `max_mem_gb`. Chaque objectif a ses métriques :
  - MLM : `mlm_acc` ;
  - RTD : `rtd_acc`, `rtd_precision`, `rtd_recall`, `replaced_ratio`, `temperature` ;
  - BWR : `bwr_acc` ;
  - MoE : `moe_balance_loss`, `moe_z_loss`, `moe_max_load`.

  TensorBoard est disponible ; W&B fonctionne en mode offline, puis `wandb sync` depuis un frontal.
- **Test multi-nœuds rapide** (QoS dev, après le smoke test) :

  ```bash
  sbatch --qos=qos_gpu_h100-dev --time=00:30:00 --nodes=2 slurm/jz_pretrain.slurm \
    configs/debug/tiny_rtd.yaml training.micro_batch_size=4 training.precision=bf16 output_dir=debug_run/runs/rtd_2nodes
  ```

## Détails d'implémentation

### DeBERTaV3

`drbert/model/deberta.py` reprend l'architecture de `DebertaV2Model` (Hugging Face) avec les
**mêmes noms de paramètres** :
- attention désentrelacée c2p + p2c ;
- buckets logarithmiques de positions relatives ;
- `share_att_key` ;
- LayerNorm sur les embeddings relatifs ;
- embeddings factorisés optionnels.

Les tests vérifient l'égalité numérique avec `transformers`, sur 7 variantes d'architecture et
avec du padding : écart 0 en `eager`, ~1e-6 en `sdpa`.

Les termes c2p/p2c sont calculés sur des tenseurs `[B, H, L, 2k]`, puis rassemblés avec des
indices partagés par toutes les couches. En `sdpa`, ils sont passés en biais additif au noyau
fusionné `scaled_dot_product_attention`, ce qui évite de stocker la softmax.

### Objectifs

- **RTD.**
  - Toutes les positions masquées sont remplacées par un échantillon du générateur (Gumbel-max, température T).
  - Un token échantillonné égal à l'original compte comme « original ».
  - La perte BCE porte sur tous les tokens non-padding.
  - GDES : `E_D = sg(E_G) + E_Δ`, avec `E_Δ` initialisé à 0.
  - Le générateur peut utiliser l'**Enhanced Mask Decoder** du code officiel DeBERTaV3 (`enhanced_mask_decoder: true`).
- **BWR** (ModernELECTRA, éq. 4–7).
  - Pour chaque token cible, une fenêtre `[l, r]` de largeur `w ∈ [3, 12]` le contient strictement.
  - Sa représentation est `b = LN((1−α) h_l + α h_r)`, avec `α = (i−l)/(w−1)`.
  - Les logits sont `E_D · τ(φ(b)) + β`, où `τ` est une copie gelée de la transformation LM du générateur.
  - La projection sur le vocabulaire est faite par blocs avec checkpointing.
  - La tête est jetée à l'export.
- **MoE.**
  - Routage top-k par token, avec un routeur en fp32.
  - Perte d'équilibrage de Switch Transformer et z-loss de ST-MoE.
  - Experts partagés optionnels.
  - Deux implémentations : `dropless` (exacte ; tous les experts restent dans le graphe, ce que DDP exige) et `capacity` (formes statiques, compatible `torch.compile`).

## Tests

```bash
python -m pytest tests -q        # 70 tests, ~1 min sur CPU
```

Couverture :
- égalité avec `transformers` (buckets, encodeur, gradients sdpa/eager, checkpointing) ;
- MoE comparé à une référence naïve ;
- tokenizer, prétraitement, permutation, sampler distribué, masquage, fenêtres BWR ;
- runs complets MLM / RTD (gdes, es, none) / RTD+BWR avec générateur gelé / MoE ;
- reprise, export HF, DDP à 2 processus, arrêt par `SIGUSR1`.

Les chemins bf16 / fp16 / `torch.compile` ont été exécutés sur CPU. Le premier run sur H100
(`slurm/jz_smoke_test.slurm`) reste la vérification CUDA / NCCL.

## À vérifier / limites

- **Paramètres Jean Zay.** La documentation IDRIS n'était pas accessible pendant l'écriture. Les
  valeurs suivantes viennent de la connaissance de la machine et sont à confirmer : `-C h100`,
  `module load arch/h100`, 24 cœurs par GPU, QoS `qos_gpu_h100-t3/t4/dev`, partitions
  `prepost` / `cpu_p1`, comptes `@h100` / `@cpu`, version du module `pytorch-gpu`.
- **Hyper-paramètres de `base.yaml`.** lr 7e-4, betas (0.878, 0.974) et décroissance polynomiale
  0.5 sont ceux rapportés pour CamemBERTaV2 dans la table 6 de
  [CamemBERT 2.0](https://arxiv.org/abs/2411.08868), lus via un résumé : à vérifier. La taille du
  générateur RTD de CamemBERTaV2 n'est pas documentée publiquement ; `rtd.yaml` suit DeBERTaV3
  (même largeur, moitié de la profondeur).
- **ModernELECTRA** utilise StableAdamW sans écrêtage. Ici c'est AdamW avec écrêtage à 1.0.
- **Export HF des modèles MoE** : testé avec transformers 4.57. Le code exporté vise aussi
  transformers 5, sans y avoir été exécuté.
- **Pistes de performance** :
  - FlexAttention pour calculer le biais DeBERTa sans matrice L×L ;
  - experts MoE en grouped-GEMM ;
  - FSDP pour les très gros modèles (aujourd'hui DDP, suffisant jusqu'à ~1B paramètres sur H100 80 Go).

Références : [DeBERTa](https://github.com/microsoft/DeBERTa),
[CamemBERTa](https://gitlab.inria.fr/almanach/CamemBERTa),
[CamemBERT 2.0](https://arxiv.org/abs/2411.08868),
[ModernELECTRA](https://arxiv.org/abs/2611.31495).
