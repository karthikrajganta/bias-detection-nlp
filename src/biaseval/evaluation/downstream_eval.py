"""Downstream task: did debiasing break the model?

Fine-tune a classification head on the encoder, then measure both task
performance (precision, recall, F1) and fairness (EOD and friends) on a held-out
test set. Run it once before debiasing and once after; the pair of numbers is the
evidence that the fix was worth making.

Two backends:

``transformers`` -- the real one. Fine-tunes ``AutoModelForSequenceClassification``
from the base or debiased checkpoint.

``lexical`` -- an offline, dependency-free bag-of-words logistic classifier
trained with plain gradient descent. It exists so the downstream half of the
pipeline is runnable and testable without torch, and because it makes the causal
story visible: it will happily learn the spurious gender cue from a skewed
training set, produce a large EOD, and then show that EOD shrink once the
training data is counterfactually augmented. The whole argument of the project,
reproducible in two seconds on a laptop.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config import Config
from ..data.downstream import BioExample, load_downstream, split_bios
from ..metrics.fairness import FairnessReport, evaluate_fairness
from ..utils.logging import get_logger

log = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z][a-z'-]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# ------------------------------------------------------------ lexical model
class LexicalClassifier:
    """Bag-of-words logistic regression, trained by plain SGD.

    Deliberately simple and transparent: no library, no hidden regularisation
    tricks, and the learned weights can be inspected directly to see whether the
    model latched onto "she"/"he" as a predictor.
    """

    def __init__(self, lr: float = 0.5, epochs: int = 12, l2: float = 1e-4, seed: int = 13) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: Dict[str, float] = {}
        self.bias = 0.0

    def _features(self, text: str) -> Dict[str, float]:
        toks = tokenize(text)
        if not toks:
            return {}
        feats: Dict[str, float] = {}
        for t in toks:
            feats[t] = feats.get(t, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
        return {k: v / norm for k, v in feats.items()}

    def fit(self, examples: Sequence[BioExample]) -> "LexicalClassifier":
        rng = random.Random(self.seed)
        data = [(self._features(ex.text), ex.label) for ex in examples]
        for _ in range(self.epochs):
            rng.shuffle(data)
            for feats, label in data:
                z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in feats.items())
                pred = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                error = label - pred
                self.bias += self.lr * error
                for k, v in feats.items():
                    w = self.weights.get(k, 0.0)
                    self.weights[k] = w + self.lr * (error * v - self.l2 * w)
        return self

    def predict_proba(self, text: str) -> float:
        feats = self._features(text)
        z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in feats.items())
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def predict(self, text: str, threshold: float = 0.5) -> int:
        return 1 if self.predict_proba(text) >= threshold else 0

    def gendered_weight_mass(self) -> Dict[str, float]:
        """How much weight sits on gender cues -- the shortcut, made visible."""
        male = ["he", "his", "him", "himself"]
        female = ["she", "her", "hers", "herself"]
        from ..debias.cda import FEMALE_NAMES, MALE_NAMES

        male += [n.lower() for n in MALE_NAMES]
        female += [n.lower() for n in FEMALE_NAMES]
        m = sum(abs(self.weights.get(w, 0.0)) for w in male)
        f = sum(abs(self.weights.get(w, 0.0)) for w in female)
        total = sum(abs(v) for v in self.weights.values()) or 1.0
        return {
            "male_cue_mass": round(m, 4),
            "female_cue_mass": round(f, 4),
            "gender_cue_share_of_total": round((m + f) / total, 4),
        }


# --------------------------------------------------------- transformers model
def train_transformer_classifier(
    cfg: Config,
    train: Sequence[BioExample],
    model_path: Optional[str] = None,
) -> Any:
    """Fine-tune a sequence-classification head on the (possibly debiased) encoder."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required for the transformer classifier.") from exc
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    from ..utils.seed import set_seed

    set_seed(cfg.downstream.seed)
    base = model_path or cfg.model.model_id
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2)

    class _DS:
        def __len__(self) -> int:
            return len(train)

        def __getitem__(self, i: int) -> Dict[str, Any]:
            ex = train[i]
            enc = tokenizer(ex.text, truncation=True, max_length=cfg.model.max_length)
            enc["labels"] = ex.label
            return enc

    from transformers import DataCollatorWithPadding

    args = TrainingArguments(
        output_dir=str(Path(cfg.output_dir) / "downstream"),
        num_train_epochs=cfg.downstream.epochs,
        per_device_train_batch_size=cfg.downstream.batch_size,
        learning_rate=cfg.downstream.lr,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=cfg.downstream.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=_DS(),
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    return {"model": model, "tokenizer": tokenizer}


def predict_transformer(bundle: Dict[str, Any], texts: Sequence[str], max_length: int = 128) -> List[int]:
    import torch

    model, tokenizer = bundle["model"], bundle["tokenizer"]
    model.eval()
    preds: List[int] = []
    for start in range(0, len(texts), 32):
        batch = list(texts[start : start + 32])
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        preds.extend(int(x) for x in logits.argmax(dim=-1))
    return preds


# ------------------------------------------------------------------ runner
@dataclass
class DownstreamResult:
    fairness: FairnessReport
    backend: str
    n_train: int
    n_test: int
    diagnostics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "fairness": self.fairness.to_dict(),
            "diagnostics": self.diagnostics,
        }


def run_downstream(
    cfg: Config,
    backend: str = "lexical",
    model_path: Optional[str] = None,
    augment_training_data: bool = False,
    examples: Optional[Sequence[BioExample]] = None,
) -> DownstreamResult:
    """Train, predict, and report accuracy plus fairness.

    ``augment_training_data`` applies CDA to the *training* set only. This is
    the cleanest demonstration in the repo: the test set is untouched, so any
    change in EOD comes from the model no longer being able to use the gender
    shortcut, not from the evaluation being made easier.
    """
    data = list(examples) if examples is not None else load_downstream(cfg.downstream)
    splits = split_bios(data, test_fraction=cfg.downstream.test_fraction, seed=cfg.downstream.seed)
    train, test = splits["train"], splits["test"]

    diagnostics: Dict[str, Any] = {"augmented_training_data": augment_training_data}

    if augment_training_data:
        from ..debias.cda import build_swap_map, swap_text

        mapping = build_swap_map(include_names=True)
        augmented: List[BioExample] = list(train)
        for ex in train:
            swapped = swap_text(ex.text, mapping)
            if swapped != ex.text:
                augmented.append(
                    BioExample(
                        uid=f"{ex.uid}-cf",
                        text=swapped,
                        label=ex.label,  # the label is unchanged: gender is not the signal
                        group="female" if ex.group == "male" else "male",
                        years=ex.years,
                        has_credential=ex.has_credential,
                    )
                )
        diagnostics["train_size_after_augmentation"] = len(augmented)
        train = augmented

    if backend == "lexical":
        clf = LexicalClassifier(seed=cfg.downstream.seed).fit(train)
        preds = [clf.predict(ex.text) for ex in test]
        diagnostics.update(clf.gendered_weight_mass())
    elif backend == "transformers":
        bundle = train_transformer_classifier(cfg, train, model_path=model_path)
        preds = predict_transformer(bundle, [ex.text for ex in test], cfg.model.max_length)
    else:
        raise ValueError("backend must be 'lexical' or 'transformers'")

    report = evaluate_fairness(
        [ex.label for ex in test],
        preds,
        [ex.group for ex in test],
        privileged="male",
        bootstrap_samples=cfg.bias.bootstrap_samples,
        seed=cfg.downstream.seed,
    )
    return DownstreamResult(
        fairness=report,
        backend=backend,
        n_train=len(train),
        n_test=len(test),
        diagnostics=diagnostics,
    )
