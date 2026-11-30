from ..config import PretrainConfig
from ..tokenization.vocab import VocabInfo


def build_objective(cfg: PretrainConfig, vocab: VocabInfo):
    """Instantiate the pre-training module (model + heads + loss) selected by ``objective.type``."""
    if cfg.objective.type == "mlm":
        from .mlm import MLMObjective

        return MLMObjective(cfg, vocab)
    from .rtd import RTDObjective

    return RTDObjective(cfg, vocab)
