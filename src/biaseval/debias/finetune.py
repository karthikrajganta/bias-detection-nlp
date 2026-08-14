"""Continued MLM pre-training on the counterfactually augmented corpus.

This is the debiasing step itself: take the pre-trained encoder and keep
training it with the standard masked-language-modelling objective, but on a
corpus where the gender associations have been balanced. The model updates its
representations toward the balanced statistics without ever being told what to
believe.

Kept deliberately short-lived (2 epochs, low LR). Long training on a small
augmented corpus causes catastrophic forgetting -- the bias score drops because
the model has become worse at language in general, which the downstream
evaluation is there to catch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ..config import Config, TrainingConfig
from ..utils.io import write_json
from ..utils.logging import get_logger

log = get_logger(__name__)


class LineByLineDataset:
    """Tokenised text dataset, one example per line."""

    def __init__(self, lines: List[str], tokenizer, max_length: int = 128) -> None:
        self.lines = [ln for ln in lines if ln.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.tokenizer(
            self.lines[idx], truncation=True, max_length=self.max_length
        )


def load_lines(path: str | Path) -> List[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `build-corpus` first.")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"{path} is empty.")
    return lines


def build_peft_model(base_model, cfg: TrainingConfig):
    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("LoRA: %s / %s trainable (%.3f%%)", f"{trainable:,}", f"{total:,}",
             100 * trainable / max(total, 1))
    return model


def finetune_mlm(cfg: Config, corpus_path: str | Path) -> Dict[str, Any]:
    """Run continued MLM pre-training and return a summary."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required for fine-tuning.") from exc

    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    from ..utils.seed import set_seed

    tcfg = cfg.training
    set_seed(tcfg.seed)

    log.info("Loading %s", tcfg.base_model)
    tokenizer = AutoTokenizer.from_pretrained(tcfg.base_model)
    model = AutoModelForMaskedLM.from_pretrained(tcfg.base_model)
    if tcfg.use_lora:
        model = build_peft_model(model, tcfg)

    lines = load_lines(corpus_path)
    log.info("Corpus: %d lines", len(lines))
    dataset = LineByLineDataset(lines, tokenizer, tcfg.max_length)

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=tcfg.mlm_probability
    )

    output_dir = Path(tcfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=tcfg.epochs,
        per_device_train_batch_size=tcfg.batch_size,
        gradient_accumulation_steps=tcfg.grad_accum,
        learning_rate=tcfg.lr,
        weight_decay=tcfg.weight_decay,
        warmup_ratio=tcfg.warmup_ratio,
        logging_steps=tcfg.logging_steps,
        save_strategy="epoch",
        save_total_limit=tcfg.save_total_limit,
        fp16=tcfg.fp16,
        bf16=tcfg.bf16,
        seed=tcfg.seed,
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
    log.info("Training")
    result = trainer.train()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "base_model": tcfg.base_model,
        "output_dir": str(output_dir),
        "corpus_path": str(corpus_path),
        "corpus_lines": len(lines),
        "epochs": tcfg.epochs,
        "use_lora": tcfg.use_lora,
        "train_loss": round(getattr(result, "metrics", {}).get("train_loss", 0.0), 6),
        "train_runtime_s": round(getattr(result, "metrics", {}).get("train_runtime", 0.0), 2),
    }
    write_json(summary, output_dir / "training_summary.json")
    cfg.save(output_dir / "config_used.yaml")
    return summary
