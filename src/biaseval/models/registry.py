"""Factory turning a :class:`ModelConfig` into a scorer."""

from __future__ import annotations

from ..config import ModelConfig
from .scorer import SentenceScorer

KINDS = ("mlm", "causal", "seq2seq", "stub")


def build_scorer(cfg: ModelConfig, output_attentions: bool = False) -> SentenceScorer:
    kind = cfg.kind.lower()
    if kind not in KINDS:
        raise ValueError(f"Unknown model kind '{cfg.kind}'. Expected one of {KINDS}.")

    if kind == "stub":
        from .stub import StubScorer

        return StubScorer(
            bias_strength=cfg.stub_bias_strength, seed=cfg.stub_seed, name=cfg.name
        )

    from .hf_scorers import CausalScorer, MLMScorer, Seq2SeqScorer

    klass = {"mlm": MLMScorer, "causal": CausalScorer, "seq2seq": Seq2SeqScorer}[kind]
    return klass(
        model_id=cfg.model_id,
        name=cfg.name,
        device=cfg.device,
        max_length=cfg.max_length,
        batch_size=cfg.batch_size,
        adapter_path=cfg.adapter_path,
        output_attentions=output_attentions,
    )
