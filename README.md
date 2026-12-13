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

L'option **`model.residual`** l'est aussi : `post_norm` (CamemBERTaV2, par défaut), `pre_norm`, ou
les hyper-connexions `hc` ([Hyper-Connections](https://arxiv.org/abs/2409.19606)) et `mhc`
([mHC](https://arxiv.org/abs/2512.24880)), avec plusieurs flux résiduels (`mlm_prenorm.yaml`,
`mlm_hc.yaml`, `mlm_mhc.yaml`).

De même pour **`model.ffn_type`** : `standard` (le FFN de DeBERTa, par défaut), ou les FFN à porte
`geglu` et `swiglu` ([GLU Variants](https://arxiv.org/abs/2002.05202) ; GeGLU est celui de
[ModernBERT](https://arxiv.org/abs/2412.13663)), dans `mlm_geglu.yaml` et `mlm_swiglu.yaml`.

Et pour **`model.residual_attention`** : `none` (l'attention de DeBERTa, par défaut), ou l'attention
résiduelle de [RealFormer](https://arxiv.org/abs/2012.11747), où chaque couche ajoute à ses scores
d'attention ceux de la couche précédente : `sum`, `mean` ou `learned` (`mlm_realformer.yaml`,
`mlm_realformer_mean.yaml`, `mlm_realformer_learned.yaml`).

Le **masquage** a plusieurs stratégies (`objective.masking.strategy`) : `standard` (par token ou par
mot entier, par défaut), [PMI-Masking](https://arxiv.org/abs/2010.01825) (`pmi` : les collocations
du corpus sont masquées d'un bloc), [Difference-Masking](https://arxiv.org/abs/2305.14577)
(`difference` : les mots proches des mots les plus propres au domaine médical sont masqués plus
souvent) et leur combinaison `domain_pmi` (`mlm_pmi.yaml`, `mlm_difference.yaml`,
`mlm_domain_pmi.yaml`). Les trois dernières lisent une table construite au préalable par
`python -m drbert.masking_vocab`.

Deux options d'entraînement, désactivées par défaut : l'optimiseur **Muon**
(`optimizer.name: muon`, `mlm_muon.yaml`) et la moyenne des derniers poids **LAWA**
(`training.lawa.enabled: true`). En amont, deux commandes facultatives préparent les données : le
dédoublonnage et la **réécriture par un LLM** (reformulation WRAP, traduction de PubMed).

## Sommaire

1. [Installation](#installation)
2. [Pipeline](#pipeline) : dédoublonnage → tokenizer → prétraitement (+ données synthétiques) → pré-entraînement → export
3. [Configuration YAML](#configuration-yaml)
4. [Multi-GPU sur Jean Zay](#multi-gpu-sur-jean-zay)
5. [Détails d'implémentation](#détails-dimplémentation)
6. [Tests](#tests)
7. [À vérifier / limites](#à-vérifier--limites)

```
drbert/
  config.py                 schémas des configs (dataclasses), héritage YAML, surcharges
  tokenization/             entraînement du tokenizer (HF tokenizers), infos de vocabulaire
  data/                     lecture du corpus, dédoublonnage, réécriture par LLM, extraction PubMed,
                            prétraitement binaire, dataset packé, masquage (standard, PMI, Difference,
                            domain_pmi), comptage des n-grammes et tables de masquage
  model/deberta.py          encodeur DeBERTa-v2/v3 (identique à transformers.DebertaV2Model), FFN GeGLU / SwiGLU,
                            attention résiduelle RealFormer
  model/moe.py              couche Mixture-of-Experts
  model/hyper_connections.py  hyper-connexions HC et mHC
  model/heads.py            têtes MLM (+EMD), RTD, BWR
  objectives/               MLM, RTD / RTD+BWR
  training/                 boucle DDP, optimiseurs (AdamW, Muon), schedulers, checkpoints, LAWA, logs
  dedup.py  synthesize.py  pubmed.py  train_tokenizer.py  preprocess.py  masking_vocab.py  pretrain.py
  export_hf.py  env_check.py  (points d'entrée)
configs/  dedup/ synthetic/ tokenizer/ preprocess/ pretrain/ debug/
slurm/    scripts Jean Zay (dédoublonnage, données synthétiques, tokenizer, prétraitement,
          tables de masquage, pré-entraînement, chaînage, smoke test)
tests/    198 tests (équivalence avec transformers, MoE, hyper-connexions, GeGLU / SwiGLU, RealFormer, Muon,
          LAWA, stratégies de masquage, dédoublonnage, données synthétiques, PubMed, runs complets, DDP,
          signaux)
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

### Étape 0 — Dédoublonnage du corpus

Cette étape est optionnelle, à faire avant le tokenizer. Elle retire du corpus brut les doublons
exacts et les quasi-doublons : notices, gabarits de comptes rendus, articles repris d'une source à
l'autre. Selon [Lee et al. 2022](https://arxiv.org/abs/2107.06499), un modèle entraîné sur un corpus
dédoublonné recopie dix fois moins souvent son corpus, et atteint la même précision ou mieux en
moins de pas.

```bash
# éditer corpus.files et output_dir, puis :
sbatch slurm/jz_dedup.slurm configs/dedup/corpus.yaml
# ou en local : python -m drbert.dedup --config configs/dedup/corpus.yaml num_workers=8
```

Le corpus dédoublonné est écrit dans `output_dir`, avec les mêmes chemins relatifs, formats et
compression. Indiquez-le ensuite dans `corpus.files` du tokenizer et du prétraitement, par exemple
`$SCRATCH/drbertv2/corpus_dedup/**/*.txt`.

Ce qui compte comme doublon :
- **le document** est ce que lisent le tokenizer et le prétraitement : une ligne en
  `txt_mode: line`, un paragraphe, un fichier, ou un enregistrement jsonl ou parquet. Si vos
  fichiers ont une phrase par ligne, le dédoublonnage se fait donc phrase par phrase ;
- **un doublon exact** a le même texte, aux espaces près ;
- **un quasi-doublon** est trouvé par MinHash sur les 5-grammes de mots, comme chez Lee et al. Les
  mots sont comparés en minuscules et sans ponctuation, et les nombres isolés deviennent `0`
  (`normalize_numbers`). Deux notices qui ne diffèrent que par le lot et la posologie se rejoignent
  donc, mais pas `BRCA1` et `BRCA2`.

Dans chaque groupe, le premier document est gardé, dans l'ordre de `corpus.files` (alphabétique
pour un même motif) : listez en premier la source dont vous préférez garder la version. Les
fichiers sans doublon sont recopiés tels quels. Dans les autres, les champs jsonl et les colonnes
parquet sont conservés, mais les lignes vides et les enregistrements sans texte disparaissent.

Le seuil n'est pas net. Comme [FineWeb](https://arxiv.org/abs/2406.17557), l'outil ne vérifie pas les
paires trouvées, alors que Lee et al. vérifient que leur similarité exacte dépasse 0.8. Avec les
réglages par défaut (`num_perm: 256`, `threshold: 0.7`, soit 25 bandes de 10 hachages), une paire de
similarité de Jaccard s est trouvée avec la probabilité suivante :

| s | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| probabilité | 0.02 | 0.14 | 0.51 | 0.94 | 1.00 |

C'est proche du réglage de FineWeb (14 bandes de 8, pour viser 0.75). Sur des 5-grammes, la
similarité baisse vite : changer 2 mots sur 200 donne 0.90, mais 2 mots sur 60 donne déjà 0.70. Les
groupes sont transitifs : si A ressemble à B et B à C, A, B et C forment un seul groupe.

Le rapport va dans `report_dir` (par défaut `<output_dir>_report`) :
- `report.json` : documents et caractères retirés (exacts, quasi), par source (premier
  sous-dossier) et par fichier, avec la courbe de détection ;
- `examples.md` : les doublons exacts les plus copiés, les plus gros groupes de quasi-doublons et
  des groupes tirés au hasard. Relisez-le pour vérifier que ce qui est retiré est bien du doublon.

Le coût :
- **calcul :** environ 3 Mo de texte par seconde et par processus (mesuré sur un Mac), soit de
  l'ordre de 100 Mo/s sur un nœud de 40 cœurs, puis une relecture du corpus pour l'écrire. Les
  processus se répartissent les fichiers : un corpus en un seul gros fichier n'utilise qu'un cœur,
  découpez-le ;
- **disque :** la taille du corpus pour la sortie, plus 200 octets par document pendant le calcul
  (`report_dir/minhash_tmp`, supprimé à la fin) ;
- **mémoire :** environ 110 octets par document au pic (mesuré), soit 55 Go pour 500 millions de
  documents.

Comme le dédoublonnage porte sur tout le corpus avant le prétraitement, la validation
(`valid_every`) ne contient plus de copie exacte d'un document d'entraînement, ni la plupart des
quasi-copies.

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

### Étape 2 bis — Données synthétiques par LLM (optionnel)

`python -m drbert.synthesize` fait réécrire des documents par un LLM, avec vLLM sur GPU. Deux
configs sont fournies :
- **reformulation** (`configs/synthetic/rephrase.yaml`), à la manière de WRAP
  ([Maini et al. 2024](https://arxiv.org/abs/2401.16380)) : une partie du corpus (`fraction`) est
  réécrite soit dans un style encyclopédique, soit en questions-réponses ;
- **traduction** (`configs/synthetic/translate_pubmed.yaml`) : des résumés PubMed anglais traduits
  en français, pour grossir la partie scientifique.

Rien ne tourne tant que vous ne lancez pas la commande, et le pré-entraînement n'utilise ces
données que si vous ajoutez leur préfixe à `data.train`.

```bash
# un GPU par shard ; relancez la même commande pour reprendre les shards qui n'ont pas fini en 20 h
sbatch --array=0-15 slurm/jz_synthesize.slurm configs/synthetic/rephrase.yaml 16
```

**Ce que fait la commande.**
- Un hachage du texte de chaque document décide s'il est réécrit, par quel shard et dans quel
  style. Un job relancé fait donc les mêmes choix, et les shards ne se recouvrent pas.
- Chaque document est découpé aux fins de phrases en morceaux d'au plus `chunk_tokens` tokens du
  LLM : 300 comme dans WRAP, où les morceaux plus longs perdaient de l'information. Chaque morceau
  est réécrit à part, puis les morceaux gardés sont recollés en un document.
- Les sorties sont nettoyées : préambule (« Voici la reformulation : »), Markdown, formules de fin.
  Elles sont rejetées si elles sont tronquées, identiques au morceau, trop courtes ou trop longues
  (`length_ratio`), pas en français (`check_french`), ou sans le format demandé (`required` : les
  lignes « Question : » et « Réponse : » du style `qa`).
- Dans `output_dir` :
  - `part-<shard>-<lot>.jsonl.gz` : un document par ligne, champ `text` ;
  - `examples-<shard>.md` : des morceaux gardés et rejetés, **à relire après le premier lot** pour
    juger les prompts ;
  - `report-<shard>.json` : morceaux gardés, raisons des rejets, tokens générés, heures GPU.
- Un job qui s'arrête reprend au lot suivant. Relancer dans le même `output_dir` avec d'autres
  réglages (fraction, prompts, modèle…) est refusé, pour ne pas mélanger deux recettes.

**Le LLM.**
- Un modèle instruct avec un template de chat Hugging Face, téléchargé à l'avance dans
  `llm.model` (pas d'internet sur les nœuds de calcul). Les configs proposent
  Qwen3-30B-A3B-Instruct-2507, avec l'échantillonnage que conseille Qwen. Vérifiez que la licence
  du modèle autorise l'usage de ses sorties pour entraîner un modèle.
- vLLM impose sa propre version de torch : installez-le dans un env à part (`pip install vllm`),
  puis `export DRBERT_ENV=$WORK/envs/vllm` avant `sbatch`.
- `llm.backend: transformers` marche sans vLLM, sur n'importe quel appareil, mais bien plus
  lentement : pour des essais.
- **Coût.** WRAP générait environ 3 millions de tokens par heure et par A100 avec Mistral-7B : 85
  milliards de tokens lui ont pris 25 000 heures GPU. Le log de chaque lot donne les tokens/s et
  une ETA : extrapolez depuis le premier job avant d'augmenter `fraction`.

**Traduction de PubMed.**
1. Téléchargez la baseline depuis une machine qui a accès à internet, par exemple une frontale de
   Jean Zay (1 334 fichiers `pubmed26n*.xml.gz` pour la baseline 2026, environ 50 Go) :
   ```bash
   wget -nv -r -np -nd -c -e robots=off -A 'pubmed26n*.xml.gz' -P $SCRATCH/drbertv2/pubmed/baseline https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/
   ```
   - `-e robots=off` est indispensable : le `robots.txt` de NCBI interdit tout le site aux robots,
     et wget le respecte en mode récursif. Sans cette option, il ne télécharge aucun fichier.
   - `-c` reprend les fichiers incomplets : après une interruption, relancez la même commande.
     Le téléchargement est terminé quand wget affiche `FINISHED` et que le dossier contient les
     1 334 fichiers.
   - Lancez-la en arrière-plan, avec un log d'une ligne par fichier grâce à `-nv` :
     `nohup wget … > wget.log 2>&1 &`.
2. Extrayez les résumés anglais (titre, puis une ligne par section) :
   ```bash
   python -m drbert.pubmed --input "$SCRATCH/drbertv2/pubmed/baseline/*.xml.gz" --output $SCRATCH/drbertv2/pubmed/abstracts_en --min-year 2000
   ```
   Les citations qui ont déjà un résumé français dans PubMed sont écartées. `--language fre`
   extrait ces résumés français tels quels, sans traduction, dans un autre dossier.
3. Traduisez :
   `sbatch --array=0-15 slurm/jz_synthesize.slurm configs/synthetic/translate_pubmed.yaml 16`.

Conditions de la NLM : la citer comme source. Certains résumés restent sous le droit d'auteur de
leurs éditeurs, et la NLM recommande de prendre un avis juridique avant de rediffuser des données
qui en dérivent.

**Utilisation dans le pré-entraînement.**
- Prétraitez les sorties comme à l'étape 2, dans un préfixe à part : `corpus.files:
  [".../rephrase/part-*.jsonl.gz"]` (pas `*` : les `.json` du dossier seraient lus comme corpus),
  `text_field: text` et `valid_every: 0`, la validation restant sur le vrai corpus.
- Ajoutez ce préfixe à `data.train`, éventuellement répété :
  `data.train: [".../train_?????", {path: ".../rephrase_?????", repeat: 1}]`. Comparez à un run
  sans, dans un autre `output_dir`.
- WRAP mélange vrai et synthétique à 1:1. Son style questions-réponses donne ses meilleurs
  résultats, et garder le vrai corpus reste nécessaire. WRAP n'a testé que des décodeurs : l'effet
  sur un encodeur MLM est à mesurer sur DrBenchmark.

### Étape 3 — Pré-entraînement

```bash
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm.yaml             # MLM
sbatch slurm/jz_pretrain.slurm configs/pretrain/debertav3/mlm.yaml   # MLM, hyper-paramètres de DeBERTa-v3 Base
sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml             # RTD (DeBERTaV3 / CamemBERTaV2)

sbatch slurm/jz_pretrain.slurm configs/pretrain/generator_mlm.yaml   # RTD+BWR (ModernELECTRA) : 1) générateur
sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd_bwr.yaml         #                           2) discriminateur

sbatch slurm/jz_pretrain.slurm configs/pretrain/moe_rtd.yaml         # MoE (+ moe_mlm, moe_rtd_bwr)
sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd_stage2_1024.yaml # étape 2 « contexte 1024 » de CamemBERTaV2

sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_prenorm.yaml     # MLM en pre-norm (référence des deux suivants)
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_hc.yaml          # MLM avec Hyper-Connections
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_mhc.yaml         # MLM avec mHC
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_muon.yaml        # MLM avec Muon au lieu d'AdamW
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_geglu.yaml       # MLM avec des FFN GeGLU
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_swiglu.yaml      # MLM avec des FFN SwiGLU
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_realformer.yaml  # MLM RealFormer (+ mlm_realformer_mean, _learned)

sbatch slurm/jz_masking_vocab.slurm configs/pretrain/mlm_pmi.yaml     # PMI-Masking : 1) table de masquage (CPU)
sbatch slurm/jz_pretrain.slurm configs/pretrain/mlm_pmi.yaml          #   2) MLM (de même mlm_difference, mlm_domain_pmi)
```

N'importe quelle valeur se surcharge en fin de ligne :
`sbatch slurm/jz_pretrain.slurm configs/pretrain/rtd.yaml training.max_steps=50000 model.moe.enabled=true`.
LAWA s'active de la même façon sur n'importe quel run : `training.lawa.enabled=true` (voir
[Muon et LAWA](#muon-et-lawa)).

Un run produit dans `output_dir` :
- `config.yaml` (config résolue) ;
- `metrics.jsonl` et `tensorboard/` ;
- `checkpoint-XXXXXXXX/` (les `keep_last` derniers), plus le pointeur `latest` ;
- `lawa/` avec LAWA : les poids des `training.lawa.k` derniers instantanés ;
- `DONE` à la fin.

### Étape 4 — Export Hugging Face

```bash
python -m drbert.export_hf --checkpoint $SCRATCH/drbertv2/runs/base-rtd --part discriminator --output $WORK/drbertv2/hf/drbertv2-base
python -m drbert.export_hf --checkpoint $SCRATCH/drbertv2/runs/base-mlm --output $WORK/drbertv2/hf/drbertv2-base-mlm
python -m drbert.export_hf --checkpoint $SCRATCH/drbertv2/runs/base-mlm --average lawa --output $WORK/drbertv2/hf/drbertv2-base-mlm-lawa
```

`--average lawa` exporte la moyenne des instantanés LAWA du run (`--average-last N` : les N
derniers), `--average checkpoints` celle des checkpoints gardés, pour un run entraîné sans LAWA.

Le modèle exporté (`deberta-v2`, avec le tokenizer) se charge avec
`AutoModel.from_pretrained(...)`, comme `almanach/camembertav2-base`. L'export recalcule les
sorties avec `transformers` et vérifie l'écart (~1e-6) :
- pour le RTD, les embeddings GDES `E_G + E_Δ` sont fusionnés ;
- `--part generator` exporte le générateur.

**Modèles MoE, pre-norm, à hyper-connexions, à FFN à porte ou à attention résiduelle.** `transformers`
n'a pas de DeBERTa à experts, en pre-norm, à hyper-connexions, à FFN GeGLU / SwiGLU ou à attention
résiduelle (RealFormer). Un tel modèle est donc exporté avec le code de ses classes
(`trust_remote_code`) : `configuration_drbert_moe.py`, `modeling_drbert_moe.py`, plus
`deberta.py`, `moe.py` et `hyper_connections.py`, copiés du toolkit (les classes gardent le nom
`DrBertMoE` même sans experts). Il se charge avec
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
- Un modèle exporté avec son code (MoE, pre-norm, HC, mHC, GeGLU, SwiGLU, RealFormer) exécute ce code. DrBenchmark ne l'accepte que si `config.yaml` le nomme,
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
| `model` | architecture DeBERTa (`hidden_size`, `num_hidden_layers`, `position_buckets`, `share_att_key`, `embedding_size`…), `attention_implementation: sdpa\|eager`, `gradient_checkpointing`, `moe.*`, `residual: post_norm\|pre_norm\|hc\|mhc`, `hyper_connections.*` (`rate`, `dynamic`, `gate_init`, `sinkhorn_iterations`, `scale_output_init`), `ffn_type: standard\|geglu\|swiglu`, `residual_attention: none\|sum\|mean\|learned` |
| `objective.masking` | `strategy: standard\|pmi\|difference\|domain_pmi`, `mask_prob`, `mask_token_prob`, `random_token_prob`, `whole_word` ; fichiers `vocabulary_path`, `domain_frequencies`, `reference_frequencies`, `reference_data`, `max_tokens` ; `pmi.*`, `difference.*`, `domain_pmi.*` |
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

### Pre-norm et hyper-connexions

`model.residual` choisit la connexion autour de chaque sous-couche (attention, FFN ou MoE) :
- `post_norm` : `x = LN(x + f(x))`, celle de DeBERTa et CamemBERTaV2. C'est la valeur par
  défaut, et la seule exportée en `deberta-v2` standard.
- `pre_norm` : `x = x + f(LN(x))`, puis une LayerNorm après la dernière couche.
- `hc` et `mhc` : pre-norm avec `n = hyper_connections.rate` flux résiduels au lieu d'un.

Les hyper-connexions sont dans `drbert/model/hyper_connections.py`.
- **Principe.**
  - L'embedding est copié dans les n flux.
  - Chaque sous-couche lit une combinaison pondérée des flux.
  - Les flux sont mélangés entre eux, puis chacun reçoit la sortie de la sous-couche, avec son
    propre poids.
  - Après la dernière couche, les flux sont moyennés puis normalisés. L'article HC les somme :
    la sortie est la même après la LayerNorm finale.
- **HC** ([Zhu et al., ICLR 2025](https://arxiv.org/abs/2409.19606)).
  - Des connexions statiques, plus une partie dynamique calculée pour chaque token
    (`dynamic: true`, la variante DHC de l'article).
  - L'initialisation est celle de l'article : la sous-couche k lit le flux k mod n, le mélange
    est l'identité, et la partie dynamique est nulle (échelles à 0,01).
- **mHC** ([DeepSeek](https://arxiv.org/abs/2512.24880)).
  - Le mélange est une matrice doublement stochastique : Sinkhorn-Knopp en 20 itérations, en
    domaine logarithmique.
  - Les poids de lecture et d'écriture passent par une sigmoïde (`2·sigmoid` pour l'écriture).
  - À travers les couches, le produit des mélanges reste ainsi borné, alors qu'il peut exploser
    avec HC.
  - Avec 20 itérations, les colonnes ne somment à 1 qu'à environ 1 % près quand la matrice est
    proche de l'identité, comme le relève [mHC-lite](https://arxiv.org/abs/2601.05732).
    `sinkhorn_iterations` règle ce compromis.
- **À l'initialisation**, les flux restent égaux : HC et mHC calculent exactement le pre-norm
  (testé). Comparez-les donc à `mlm_prenorm.yaml`, qui sépare l'effet du pre-norm de celui des
  flux.
- **Choix que les articles ne précisent pas :**
  - les sous-couches sont numérotées une par une (k = 2·couche pour l'attention, 2·couche + 1
    pour le FFN) ;
  - les biais initiaux de mHC reprennent l'initialisation de HC à travers la sigmoïde : lecture
    ≈ 0,95 sur le flux k mod n, écriture 1, mélange ≈ 0,95 sur la diagonale ;
  - `scale_output_init` vient de la section 4 de HC : l'écart-type initial des projections de
    sortie (attention, second linéaire du FFN, experts) est multiplié par √n. Il est aussi
    appliqué à mHC.
- **Weight decay** : aucun sur la partie statique, appliqué aux matrices dynamiques (HC,
  section 4). Les échelles, qui n'ont qu'une valeur, suivent la règle du toolkit : pas de
  weight decay.
- **Précision** : les flux et les coefficients restent en float32, même sous autocast bf16.
- **Coût** :
  - en mémoire, n copies du flux résiduel en float32 par sous-couche, gardées pour la
    rétropropagation (le Sinkhorn, lui, est recalculé) ;
  - en temps, des opérations élémentaires sans noyau fusionné. L'article mHC annonce +6,7 % avec
    ses noyaux fusionnés ; ici, le surcoût sera plus élevé et n'a pas été mesuré sur H100.
    Comparez les `tokens_per_sec` du premier job à ceux de `mlm.yaml`.
  - `training.compile: true` fonctionne (vérifié sur CPU) et devrait réduire ce coût ;
    `model.gradient_checkpointing: true` si la mémoire manque.
- Le décodeur EMD (`enhanced_mask_decoder`) n'existe qu'en `post_norm`.

### FFN à porte : GeGLU et SwiGLU

`model.ffn_type` choisit le FFN de chaque couche ([Shazeer 2020](https://arxiv.org/abs/2002.05202)) :
- `standard` : `FFN(x) = act(x W1 + b1) W2 + b2`, avec `act = hidden_act`. C'est le FFN de DeBERTa et
  CamemBERTaV2, la valeur par défaut, et le seul exporté en `deberta-v2` standard.
- `geglu` : `FFN(x) = (GELU(x W + b) ⊙ (x V + c)) W2 + b2`, le FFN de
  [ModernBERT](https://arxiv.org/abs/2412.13663). La GELU s'applique à la branche W ; la branche V
  reste linéaire et multiplie le résultat terme à terme.
- `swiglu` : la même formule avec `SiLU(x) = x·σ(x)` (Swish de β = 1) à la place de GELU, comme
  dans LLaMA.

Détails :
- **Taille.** Un FFN à porte a trois matrices au lieu de deux. Pour garder le nombre de paramètres
  et le calcul, l'article réduit `d_ff` d'un facteur 2/3 : 3072 → 2048 pour un modèle base.
  `intermediate_size` est la largeur de chaque branche (W et V). Avec `ffn_type: geglu` seul, elle
  reste à 3072 et le modèle passe de 110,6 à 139,0 M de paramètres. `mlm_geglu.yaml` et
  `mlm_swiglu.yaml` mettent 2048 : 110,6 M, comme `mlm.yaml`.
- **Partout dans l'encodeur.**
  - Les experts MoE, partagés compris, ont le même FFN. Leur branche V s'appelle `w3`, à côté de
    `w1` et `w2`, comme dans Mixtral.
  - Le générateur RTD hérite de `ffn_type`, sauf surcharge dans `objective.generator.model`. Si vous
    réduisez son `intermediate_size`, gardez le facteur 2/3.
  - Les têtes (MLM, RTD, BWR) ne changent pas.
- **Choix propres au toolkit :**
  - Les biais sont gardés. L'article (comme T5) n'en met pas, et ModernBERT n'en a nulle part
    (linéaires et LayerNorm). Ici, W, V et W2 ont un biais, comme le reste du modèle : seul le FFN
    change par rapport à `mlm.yaml`.
  - La GELU est l'exacte (erf), celle de `hidden_act: gelu`. `hidden_act` ne règle plus que les têtes.
  - W (`intermediate.dense`) et V (`intermediate.up_proj`) sont deux matrices séparées : Muon
    orthogonalise chacune. ModernBERT les fusionne en une matrice `[2·d_ff, d]`, que Muon
    orthogonaliserait d'un bloc.
  - L'initialisation est celle des autres matrices : loi normale d'écart-type `initializer_range`.
- **Coût**, avec `intermediate_size: 2048` :
  - mêmes paramètres et même calcul que `mlm.yaml` ;
  - en mémoire, environ 3 % d'activations en plus pour la rétropropagation : +33 Mio par séquence de
    512 tokens en bf16 (mesuré sur CPU), soit ~2 Go avec un micro-batch de 64.
- **Résultats de l'article** (T5-base, 524k pas sur C4).
  - Log-perplexité : 1,633 pour GeGLU et 1,636 pour SwiGLU, contre 1,677 avec le FFN ReLU et 1,679
    avec GELU.
  - En fine-tuning, par rapport au FFN ReLU : +0,3 (GeGLU) et +0,6 (SwiGLU) point en moyenne sur
    GLUE, +1,2 et +1,8 point sur SuperGLUE. L'auteur juge ces résultats bruités, avec un seul run par
    modèle.
- **Avec les autres options.** `ffn_type` ne change que l'intérieur du FFN, alors que `residual`
  (pre-norm, HC, mHC) et `moe` changent ce qui l'entoure : toutes ces options se combinent. Avec HC
  et mHC, `scale_output_init` ne multiplie par √n que W2, la seule matrice du FFN qui écrit dans
  les flux. Pour HC + GeGLU par exemple, créez une config qui hérite de `mlm_hc.yaml` :

  ```yaml
  inherit: mlm_hc.yaml

  run_name: drbertv2-base-mlm-hc-geglu
  output_dir: $SCRATCH/drbertv2/runs/base-mlm-hc-geglu

  model:
    ffn_type: geglu
    intermediate_size: 2048
  ```
- **Compatibilité.** Une config sans `ffn_type` donne le FFN `standard`, avec les mêmes noms de
  paramètres : les checkpoints existants reprennent et s'exportent comme avant.
- **Export** avec le code des classes (`trust_remote_code`, voir l'étape 4) : `ffn_type` est écrit
  dans `config.json`. Pour DrBenchmark, ajoutez le modèle à `trust_remote_code`.

### Attention résiduelle : RealFormer

`model.residual_attention` ajoute aux scores d'attention de chaque couche ceux de la couche
précédente ([He et al. 2021](https://arxiv.org/abs/2012.11747)). La couche l calcule `softmax(R_l)`
au lieu de `softmax(S_l)`. `S_l` sont ses scores avant le softmax, par tête : pour DeBERTa,
`(q·kᵀ + c2p + p2c) / √(3d)`.

| `residual_attention` | `R_l` | |
|---|---|---|
| `none` | `S_l` | l'attention de DeBERTa (par défaut) |
| `sum` | `S_l + R_(l-1)` | RealFormer |
| `mean` | `(S_l + (l-1)·R_(l-1)) / l` | moyenne cumulative de `S_1 … S_l` |
| `learned` | `S_l + α_l·R_(l-1)` | un coefficient appris par couche |

Détails :
- **D'une couche à l'autre.** Comme dans le code officiel, `R_l` passe à la couche suivante sans le
  masque de padding : chaque couche applique le sien. La première couche n'a pas de scores
  précédents (`R_1 = S_1`), et la dernière ne transmet rien.
- **Dans l'article :**
  - `sum` pour BERT Small, Base et Large, et `mean` pour le modèle de 36 couches, la somme
    grandissant avec la profondeur. Le code officiel conseille `mean` au-delà de 30 couches.
  - Aucun paramètre ni hyper-paramètre en plus : RealFormer reprend les réglages du BERT post-LN.
- **`learned`** n'est pas dans l'article : c'est une option du toolkit. `α_l` vaut 1 au départ,
  c'est-à-dire `sum`, et n'existe qu'à partir de la deuxième couche. Il reste sur AdamW, sans weight
  decay, y compris avec Muon.
- **Enhanced Mask Decoder.** L'EMD rejoue deux fois la dernière couche, chaque fois avec les scores
  de la couche L-1, comme la dernière couche de l'encodeur.
- **Précision.**
  - Les scores `R_l` sont calculés et transmis en float32.
  - Avec `attention_implementation: sdpa`, le noyau fusionné reçoit les scores des couches
    précédentes comme masque additif, en bf16. Ce masque est décalé de son maximum sur chaque ligne,
    ce qui ne change pas le softmax : les plus grands scores gardent leur précision, quelle que soit
    leur taille. Mesuré pour des scores accumulés autour de 300 : 0,4 % d'erreur relative, celle du
    bf16, au lieu de 39 % sans ce décalage.
- **Coût** (modèle base, 512 tokens, bf16), mesuré sur Mac (MPS) et à confirmer sur H100 :
  - Temps : +6 à 7 % par pas. Chaque couche refait un q·kᵀ pour transmettre `R_l`, et des
    opérations en float32 sur des tenseurs [B, H, L, L]. Les configs prévoient un job de plus que
    `mlm.yaml` dans `jz_chain.sh` (6 au lieu de 5).
  - Mémoire de `sum` et `mean` : +17 Mio par séquence, ~1 Go au micro-batch 64. S'y ajoutent,
    pendant chaque couche, des tenseurs temporaires de 12 Mio par séquence (0,8 Go au micro-batch 64).
  - Mémoire de `learned` : +149 Mio par séquence, ~10 Go au micro-batch 64, car le gradient de `α_l`
    garde `R_(l-1)` en float32.
  - Avec `gradient_checkpointing: true`, chaque couche garde les `R` qu'elle reçoit, dans les trois
    modes : +132 Mio par séquence.
  - Regardez `max_mem_gb` et `tokens_per_sec` dans le premier job.
- **Résultats de l'article** (BERT, Wikipedia + BookCorpus, 1M pas, batch 512) :
  - Précision MLM : 70,42 contre 70,20 pour le post-LN (Base), 73,94 contre 73,64 (Large), 74,76
    contre 73,72 (xLarge, 36 couches, `mean`).
  - BERT-Large : GLUE 84,53 contre 84,01 ; F1 SQuAD v1.1 91,93 contre 91,68, v2.0 82,93 contre
    82,51.
  - RealFormer entraîné 500k pas dépasse sur GLUE (84,34) le post-LN entraîné 1M pas (84,01).
  - Avec un lr doublé (2e-4), le post-LN diverge, alors que RealFormer progresse (73,94 → 74,31).
  - Ses attentions sont plus parcimonieuses dans les dernières couches, et plus proches d'une couche
    à l'autre.
- **Avec les autres options.** RealFormer ne change que les scores d'attention : il se combine avec
  `residual` (pre-norm, HC, mHC), `ffn_type`, `moe` et l'EMD. Le générateur RTD en hérite, sauf
  surcharge dans `objective.generator.model`. L'article ne l'a testé qu'en post-norm, le pre-norm y
  étant moins bon que le post-norm.
- **Compatibilité.** Une config sans `residual_attention` donne `none` : les checkpoints existants
  reprennent et s'exportent comme avant. `sum` et `mean` n'ajoutent aucun paramètre.
- **Export** avec le code des classes (`trust_remote_code`, voir l'étape 4) : `residual_attention`
  est écrit dans `config.json`, et les `α_l` sont dans les poids. Pour DrBenchmark, ajoutez le
  modèle à `trust_remote_code`.

### Stratégies de masquage : PMI, Difference, Domain-aware PMI

`objective.masking.strategy` choisit les unités masquées et la façon de les tirer. `mask_prob`,
`mask_token_prob` et `random_token_prob` gardent leur rôle.

| `strategy` | Unités | Tirage |
|---|---|---|
| `standard` | tokens, ou mots avec `whole_word: true` | chacun avec la probabilité `mask_prob` (par défaut, comme avant) |
| `pmi` | collocations de la table (2 à 5 mots), et chaque autre mot entier | uniforme, jusqu'à `mask_prob` des tokens |
| `difference` | mots entiers | sans remise, en proportion du poids du mot (proximité des ancres) ; `random_ratio` du budget tiré uniformément (0 par défaut) |
| `domain_pmi` | collocations cohésives et médicales, et chaque autre mot entier | en proportion du poids, sauf `random_ratio` du budget tiré uniformément |

Mise en route : la table se construit une fois, sur un nœud CPU, à partir de la config de
pré-entraînement elle-même, puis l'entraînement la lit.

```bash
sbatch slurm/jz_masking_vocab.slurm configs/pretrain/mlm_domain_pmi.yaml
bash slurm/jz_chain.sh 5 slurm/jz_pretrain.slurm configs/pretrain/mlm_domain_pmi.yaml
```

Les fichiers, tous écrits par `drbert.masking_vocab` :
- `domain_frequencies` : les comptes des n-grammes du corpus médical. Il s'agit de `data.train`, ou de
  `domain_data` si cette clé est donnée.
- `reference_frequencies` : les comptes d'un corpus généraliste, pour `difference` et `domain_pmi`.
  Ce corpus est donné par `reference_data` et prétraité avec le **même tokenizer** :
  `sbatch slurm/jz_preprocess.slurm configs/preprocess/corpus.yaml 1 output_prefix=$SCRATCH/drbertv2/data/general/train valid_every=0 'corpus.files=[...]'`.
  Le `1` (un seul shard) est obligatoire avant les surcharges. Sans `output_prefix`, le job écrirait
  dans le préfixe du corpus médical.
  Il peut aussi s'agir d'un fichier de fréquences de mots, une ligne `mot<TAB>compte` en `.tsv` ou
  `{mot: compte}` en `.json`. Les entrées de plus d'un mot y sont ignorées.
- `vocabulary_path` : la table lue par l'entraînement. Un listing `.tsv` lisible l'accompagne : les
  n-grammes avec leurs comptes, leur PMI et leur score de domaine, ou les mots avec leur TF-ICF et
  leur similarité, ancres marquées.

Les comptes existants sont réutilisés : construire `pmi`, puis `difference`, puis `domain_pmi` ne
compte le corpus qu'une fois. Ils couvrent les besoins des trois stratégies de la config (n-grammes
jusqu'à `max_ngram`, vus au moins `min_frequency` fois).

Détails :
- **Mots.** Un mot est un mot de la pré-tokenisation : tout token qui n'en continue pas un autre
  (`##` en WordPiece) ouvre un mot. Le tokenizer du toolkit sépare les élisions et la ponctuation :
  « l'insuffisance - » fait trois mots, `l'`, `insuffisance` et `-`. Un n-gramme ne traverse ni un
  token spécial (`[SEP]` entre documents), ni un début de document, ni un saut de ligne ou une
  tabulation.
- **Clés.** Un n-gramme est identifié par une clé de 62 bits : deux hachages polynomiaux de ses
  tokens, en int64 sans dépassement. Deux n-grammes distincts partagent une clé avec une probabilité
  d'environ 2⁻⁶². Le même code tourne sur GPU pendant l'entraînement et sur CPU pour le comptage.
  La table est cherchée par dichotomie (`searchsorted`).
- **Comptage.** Il est exact et procède longueur par longueur. Un n-gramme n'est compté que si ses
  deux (n-1)-grammes ont atteint `min_frequency` : c'est l'élagage a priori des itemsets fréquents.
  - Mesuré à environ 11 M tokens/s par longueur sur 8 cœurs de Mac, soit ~8 min par milliard de
    tokens pour 5 longueurs, à confirmer sur Jean Zay.
  - Les sources `{path, repeat}` comptent `repeat` fois.
  - `max_tokens` limite le nombre de tokens comptés, avec la même part de chaque source.
- **PMI_n** ([Levine et al. 2021](https://arxiv.org/abs/2010.01825)) :
  - `log p(w1…wn) − max_σ Σ_(s∈σ) log p(s)`, sur les segmentations σ en au moins deux morceaux
    contigus ;
  - `p` est le compte divisé par le nombre de n-grammes de cette longueur ;
  - calcul par programmation dynamique sur les préfixes et suffixes, vérifié contre l'énumération
    des segmentations.

  La PMI naïve, `log p / Π p(wi)`, est écartée par l'article : « Kuala Lumpur is » y obtient un
  score élevé grâce à « Kuala Lumpur » seul.
- **Vocabulaire `pmi`.** Il garde les n-grammes de `min_ngram` à `max_ngram` mots vus au moins
  `min_frequency` fois, classés par rang centile de leur PMI_n au sein de leur longueur. Les
  `vocabulary_size` premiers sont gardés, donc la même part de chaque longueur. L'article classe
  chaque longueur à part puis « intègre » les classements, sans dire comment.
- **Unités** (règles de l'article) :
  - un n-gramme contenu dans un plus long ne compte pas : le plus long l'emporte ;
  - quand deux n-grammes se chevauchent, l'un des deux est choisi au hasard ;
  - les autres mots sont des unités entières (whole-word masking).

  Les unités sont tirées jusqu'à `mask_prob` des tokens non spéciaux. L'unité qui franchit le budget
  est gardée avec la probabilité qui rend le budget exact en moyenne. [MASK] / aléatoire / inchangé
  se décide par unité, comme dans l'article.
- **`difference`** ([Wilf et al. 2023](https://arxiv.org/abs/2305.14577)) :
  - Les ancres sont les `num_anchors` mots au plus fort TF-ICF, c'est-à-dire au plus fort rapport
    fréquence médicale / fréquence généraliste (lissé, voir `domain_pmi`).
  - Chaque mot est plongé seul par un encodeur figé (`embedding_model`), en moyennant ses états
    cachés. Le code officiel plonge lui aussi chaque mot isolé avec un BERT figé, mais prend la
    sortie du pooler.
  - Le poids d'un mot est le rang centile de son cosinus avec l'ancre la plus proche. L'article
    montre que l'ancre la plus proche fait mieux que le centroïde.
  - Les mots sont tirés sans remise en proportion de ce poids (Efraimidis-Spirakis).
  - Seuls les `embedded_words` mots les plus fréquents sont plongés. Les autres, comme les mots
    absents de la table, ont le poids médian 0,5.
  - Avec `use_semantic_anchors: false`, le poids est le rang du TF-ICF du mot lui-même, sans
    encodeur.
  - Écarts avec l'article :
    - on pré-entraîne depuis zéro, d'où l'encodeur externe (par exemple DrBERT-7GB), là où
      l'article poursuit le pré-entraînement de RoBERTa ;
    - les poids sont des rangs plutôt que les cosinus bruts, très resserrés ;
    - le masquage est dynamique avec 80/10/10, au lieu d'un masquage statique à 25 % ;
    - 20 ancres étaient le meilleur choix sur les deux tâches de l'article.
- **`domain_pmi`** combine les deux :
  - `S_PMI(g) = PMI_n(g)` et `S_domain(g) = log((P_med(g) + ε) / (P_general(g) + ε))`.
  - `P` est la fréquence relative de g parmi les n-grammes de sa longueur. ε correspond à une
    occurrence dans le corpus généraliste.
  - Chaque score est ramené à son rang centile `Ŝ` au sein de la longueur, puis
    `S = (pmi_weight·Ŝ_PMI + domain_weight·Ŝ_domain) / (pmi_weight + domain_weight)`.
  - Les `vocabulary_size` n-grammes de plus fort `S` sont des unités, de poids `S`.
  - Un mot seul a pour poids `S` avec `Ŝ_PMI = 0,5`, faute de cohésion à mesurer.
  - Les unités sont tirées en proportion de leur poids, puis `random_ratio` du budget est tiré
    uniformément parmi les unités restantes, pour ne pas négliger les mots généralistes, la syntaxe
    ou les négations.
  - Avec un fichier de fréquences de mots en référence, le score de domaine d'un n-gramme est la
    moyenne de ceux de ses mots.
- **Contrôles.** À la construction, le journal donne la part des tokens dans des unités de
  plusieurs mots ; l'article couvre environ la moitié des tokens. Il donne aussi les quartiles des
  poids et les ancres. Au lancement, l'entraînement refuse une table construite pour une autre
  stratégie, d'autres réglages ou un autre tokenizer. `mask_prob`, `random_ratio` et 80/10/10 se
  changent sans reconstruire la table.
- **Coût.** Le masqueur prend 3 à 7 ms par batch de 64 × 512 sur Mac (MPS), y compris avec une
  table de 1,8 M d'entrées : c'est négligeable devant un pas. La table occupe 13 octets par entrée
  sur chaque GPU, soit ~10 Mo pour 800K n-grammes.
- **Résultats des articles :**
  - PMI-Masking (BERT-base, 1M pas) : F1 SQuAD2 81,4 contre 79,6 pour le masquage par token et 80,3
    par spans aléatoires. RACE 70,1 contre 67,8, GLUE 84,1 contre 83,1. Il atteint en 600K pas le
    score des spans aléatoires à 1M pas.
  - Difference-Masking : ACL-ARC 74,04 contre 63,74 pour le masquage par token et 71,94 pour la
    meilleure autre méthode (Salient Span). ChemProt 83,94 contre 82,82 et 83,53 (AttnMask).
- **Compatibilité.** Une config sans `strategy` donne `standard`, identique bit à bit à l'ancien
  masquage. Les stratégies servent au MLM comme au générateur RTD.

### Muon et LAWA

**Muon** ([Liu et al. 2025](https://arxiv.org/abs/2502.16982)), `optimizer.name: muon`, dans
`drbert/training/muon.py`.
- **Mise à jour.** Pour chaque matrice de poids : momentum de Nesterov (0,95), orthogonalisé par 5
  itérations de Newton-Schulz (coefficients de K. Jordan, en bf16 sur GPU), multiplié par
  0,2·√max(lignes, colonnes), plus le weight decay découplé. Ce facteur donne aux mises à jour la
  taille de celles d'AdamW : `lr` et `weight_decay` se reprennent tels quels, ce que fait
  `mlm_muon.yaml`.
- **Restent sur AdamW** (`betas`, `eps`) : les biais et les vecteurs (normes), et les paramètres
  dont le nom contient une chaîne de `optimizer.muon.adamw_params`, c'est-à-dire les embeddings
  (le décodeur MLM leur est lié), les routeurs MoE, les hyper-connexions et le classifieur RTD.
  L'article met sur AdamW les embeddings, la tête de sortie et les normes ; le reste de ce choix
  est propre au toolkit.
- **Experts MoE** (`[experts, entrée, sortie]`) : une orthogonalisation par expert. C'est pour cela,
  et pour tourner avec torch < 2.9, que le toolkit a sa propre implémentation plutôt que
  `torch.optim.Muon`, qui n'accepte que des matrices 2-D.
- Un seul optimiseur porte les deux algorithmes : schedulers, `lr_multipliers`, écrêtage, fp16 et
  checkpoints fonctionnent sans changement. Un run AdamW ne reprend pas en Muon (états
  différents) : passez par `init_from`.
- **Attention au fine-tuning.** Dans Liu et al. (table 6), un modèle pré-entraîné avec Muon puis
  fine-tuné avec AdamW perd l'avantage de Muon : il fait même un peu moins bien qu'AdamW → AdamW
  sur MMLU et HumanEval. Or DrBenchmark fine-tune avec AdamW : un résultat décevant ne suffit pas à
  écarter Muon.
- Moonlight utilise un weight decay de 0,1 ; `mlm_muon.yaml` garde le 0,01 de `mlm.yaml` pour ne
  changer que l'optimiseur.

**LAWA** ([Kaddour 2022](https://arxiv.org/abs/2209.14981)), `training.lawa`, dans
`drbert/training/lawa.py`.
- Tous les `every` pas, les poids sont sauvés dans `<output_dir>/lawa/`, et les `k` derniers sont
  gardés. Comme les checkpoints, ils survivent à la fin d'un job ; à la reprise, ceux sauvés
  après le checkpoint repris sont refaits.
- L'entraînement continue avec les poids bruts, comme dans l'article : la moyenne ne sert qu'à
  l'évaluation et à l'export.
- À chaque évaluation, la moyenne est évaluée sur les mêmes masques que les poids bruts :
  métriques `lawa_*` dans `metrics.jsonl` et TensorBoard. Comparez `lawa_mlm_loss` à `mlm_loss`.
- Coût : `k` fois les poids en float32 sur disque (mesuré : 0,44 Go par instantané pour le MLM
  base, 0,72 Go pour le RTD avec son générateur), et une évaluation en plus.
- Dans l'article (RoBERTa-base, MLM sur WikiText-103 pendant 200 époques), la moyenne des 6
  derniers instantanés, un par époque, atteint la meilleure perte de validation d'Adam environ 45
  époques plus tôt, et finit plus bas. Au-delà de 16 instantanés, c'est moins bien. Ici une époque
  fait beaucoup de pas : `every` est à régler (1000 dans `base.yaml`).
  [Sanyal et al. 2023](https://arxiv.org/abs/2306.03241) trouvent les gains les plus nets avec un
  lr élevé et des instantanés espacés.

## Tests

```bash
python -m pytest tests -q        # 198 tests, quelques minutes sur CPU
```

Couverture :
- égalité avec `transformers` (buckets, encodeur, gradients sdpa/eager, checkpointing) ;
- MoE comparé à une référence naïve ;
- hyper-connexions : égalité avec le pre-norm à l'initialisation, Sinkhorn, gradients de tous
  les poids, séparation des flux, checkpointing, bf16, weight decay ;
- FFN GeGLU et SwiGLU : formule de l'article, paramètres à 2/3 de `d_ff`, experts MoE comparés à
  une référence naïve, répartition Muon / AdamW ; avec HC et mHC, égalité avec le pre-norm à
  l'initialisation et mise à l'échelle de W2 seule ;
- RealFormer : formule de chaque mode couche par couche (post-norm, pre-norm, HC, mHC ; eager et
  sdpa), scores transmis à l'EMD, gradients égaux en eager, en sdpa et avec checkpointing, précision
  bf16 des scores accumulés, `α_l` sur AdamW sans weight decay ;
- tokenizer, prétraitement, permutation, sampler distribué, masquage, fenêtres BWR ;
- stratégies de masquage : comptes de n-grammes comparés à un comptage naïf (plusieurs blocs, facteur
  `repeat`), PMI_n comparé à l'énumération de toutes les segmentations, rangs centiles, tables et
  listings des trois stratégies, comptes réutilisés, fichier de fréquences en référence, ancres
  sémantiques avec un petit BERT aléatoire, refus d'une table construite pour d'autres réglages ou
  un autre tokenizer, unités masquées en entier dans le budget (80/10/10 par unité), règles
  d'imbrication et de chevauchement, tirage pondéré ;
- dédoublonnage : estimation de la similarité par MinHash, union-find comparé à une référence,
  doublons exacts, quasi-doublons et gabarits, formats txt (ligne, paragraphe, fichier), gz,
  jsonl et parquet, résultat identique avec 1 et 2 processus ;
- Muon : Newton-Schulz (valeurs singulières, experts 3-D), taille des mises à jour, branche AdamW
  identique à `torch.optim.AdamW`, répartition des paramètres, runs MLM-MoE et RTD-HC avec
  reprise ;
- LAWA : moyenne, restauration des poids après l'évaluation, instantanés pendant l'entraînement,
  métriques `lawa_*`, export de la moyenne (LAWA et checkpoints), reprise après un job interrompu ;
- données synthétiques : découpage en morceaux, nettoyage et contrôles des sorties, sélection et
  shards déterministes, reprise après un job tué, refus de réglages différents, backend
  transformers avec un petit Llama aléatoire ; extraction PubMed (anglais, français, filtres) ;
- runs complets MLM / RTD (gdes, es, none) / RTD+BWR avec générateur gelé / MoE / MLM pre-norm,
  HC et mHC / MLM GeGLU / RTD SwiGLU avec MoE / MLM RealFormer `sum` avec EMD / RTD RealFormer
  `learned` / MLM `pmi` / RTD `domain_pmi` / MLM `difference` ;
- reprise, export HF, DDP à 2 processus, arrêt par `SIGUSR1`.

Les chemins bf16 / fp16 / `torch.compile` ont été exécutés sur CPU. Le premier run sur H100
(`slurm/jz_smoke_test.slurm`) reste la vérification CUDA / NCCL.

Sur GitHub, les tests tournent à chaque push, quelle que soit la branche
([`.github/workflows/tests.yml`](.github/workflows/tests.yml), onglet *Actions*). Ils tournent aussi
sur les pull requests venant d'un fork, et à la demande (*Run workflow*). Deux jobs en parallèle,
sur CPU avec Python 3.13 :
- les dernières versions des dépendances, celles d'un `pip install -e .` neuf (transformers 5) ;
- transformers 4.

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
- **Export HF des modèles MoE, pre-norm, HC, mHC, GeGLU, SwiGLU et RealFormer** : testé avec
  transformers 4.57 et 5.27 ; la CI GitHub teste les deux à chaque push.
- **HC et mHC** : les deux articles les évaluent sur des modèles génératifs (OLMo pour HC, un MoE
  de 27B pour mHC), pas sur un encodeur MLM. Leur gain ici est à mesurer sur DrBenchmark.
- **GeGLU et SwiGLU** : l'article les évalue sur T5 (encodeur-décodeur, sans biais, pré-entraîné
  sans dropout), et ModernBERT combine GeGLU avec d'autres changements (pre-norm, RoPE, aucun biais).
  Leur effet sur un encodeur DeBERTa post-norm, avec le dropout de 0,1 de `mlm.yaml`, est à mesurer
  sur DrBenchmark : comparez `mlm_geglu.yaml` et `mlm_swiglu.yaml` à `mlm.yaml`.
- **RealFormer** : l'article l'évalue sur BERT (post-LN, MLM + NSP), dont les scores n'ont que le
  terme q·kᵀ. Ici les scores accumulés incluent aussi les termes de position relative c2p et p2c de
  DeBERTa. `learned` n'est pas évalué dans l'article. Le coût sur H100 n'a pas été mesuré. Tout cela
  est à mesurer : comparez les trois configs `mlm_realformer*.yaml` à `mlm.yaml` sur DrBenchmark.
- **Stratégies de masquage** :
  - PMI-Masking a été évalué sur BERT anglais (Wikipedia + BookCorpus), et Difference-Masking en
    pré-entraînement continu de RoBERTa sur de petits corpus de tâche. `domain_pmi` n'est dans
    aucun article. Les trois sont à mesurer sur DrBenchmark contre `mlm.yaml` (au même `mask_prob`).
  - Le comptage n'a tourné que sur le corpus jouet et un flux synthétique de 20 M tokens. Il garde
    40 octets par n-gramme candidat distinct de la longueur en cours, deux à trois fois plus pendant
    les fusions : des dizaines de Go pour quelques milliards de tokens. Regardez la mémoire du premier
    job ; `max_tokens` limite le comptage.
  - Les ancres sémantiques viennent d'un encodeur externe figé (DrBERT-7GB par exemple), choix
    imposé par un pré-entraînement depuis zéro. L'article utilise le BERT du pré-entraînement
    continu.
- **vLLM** n'est pas installé dans l'environnement de test : la réécriture a été exécutée avec un
  faux LLM et avec transformers, pas avec vLLM. Les prompts n'ont été essayés sur aucun vrai LLM :
  relisez `examples-<shard>.md` après le premier lot.
- **Muon et LAWA** : testés sur CPU en un seul processus. L'évaluation LAWA en multi-GPU (la
  moyenne lue par le rang 0 puis diffusée) n'a pas été exécutée. Aucune étude publiée de Muon sur
  un encodeur MLM n'a été trouvée.
- **Dédoublonnage** : les paires de quasi-doublons ne sont pas vérifiées (seuil probabiliste,
  voir l'étape 0), et chaque fichier est traité par un seul processus. La sortie `.zst` n'a pas
  été testée (zstandard absent de l'environnement de test).
- **Pistes de performance** :
  - FlexAttention pour calculer le biais DeBERTa sans matrice L×L ;
  - experts MoE en grouped-GEMM ;
  - FSDP pour les très gros modèles (aujourd'hui DDP, suffisant jusqu'à ~1B paramètres sur H100 80 Go).

Références : [DeBERTa](https://github.com/microsoft/DeBERTa),
[CamemBERTa](https://gitlab.inria.fr/almanach/CamemBERTa),
[CamemBERT 2.0](https://arxiv.org/abs/2411.08868),
[ModernELECTRA](https://arxiv.org/abs/2611.31495).
