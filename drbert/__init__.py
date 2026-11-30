"""DrBERT toolkit: pre-training of DeBERTaV3 / CamemBERTaV2-style encoders.

Objectives: MLM, RTD (ELECTRA / DeBERTaV3), RTD + BWR (ModernELECTRA); dense or
Mixture-of-Experts feed-forward layers; YAML configuration; multi-GPU (DDP / SLURM).
"""

__version__ = "0.1.0"
