"""biaseval -- bias detection and fairness evaluation for NLP models.

    from biaseval import Config, build_scorer
    from biaseval.evaluation.evaluate import audit_model, load_benchmarks

    cfg = Config.from_yaml("configs/default.yaml")
    data = load_benchmarks(cfg)
    result = audit_model(build_scorer(cfg.model), cfg, **data)
    print(result.winobias.headline)
"""

from .config import Config, ModelConfig
from .models.registry import build_scorer

__version__ = "1.0.0"
__all__ = ["Config", "ModelConfig", "build_scorer", "__version__"]
