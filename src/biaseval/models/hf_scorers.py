"""Hugging Face scoring backends.

``torch`` and ``transformers`` are imported lazily so the package (and its tests)
import cleanly without them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .scorer import SentenceScore, SentenceScorer, diff_token_spans


def _lazy_torch():
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for the Hugging Face scorers. "
            "Install with `pip install -r requirements.txt`."
        ) from exc
    return torch


def _resolve_device(device: str):
    torch = _lazy_torch()
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _HFBase(SentenceScorer):
    def __init__(
        self,
        model_id: str,
        name: Optional[str] = None,
        device: str = "auto",
        max_length: int = 128,
        adapter_path: Optional[str] = None,
        batch_size: int = 16,
        output_attentions: bool = False,
    ) -> None:
        self.model_id = model_id
        self.name = name or model_id.split("/")[-1]
        self.max_length = max_length
        self.batch_size = batch_size
        self.adapter_path = adapter_path
        self._device = _resolve_device(device)
        self._output_attentions = output_attentions
        self.tokenizer = None
        self.model = None
        self._load()

    def _auto_class(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _load(self) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = self._auto_class().from_pretrained(
            self.model_id, output_attentions=self._output_attentions
        )
        if self.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:  # pragma: no cover
                raise ImportError("`peft` is required to load an adapter.") from exc
            model = PeftModel.from_pretrained(model, self.adapter_path)
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
        self.model = model.to(self._device).eval()

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        try:
            torch = _lazy_torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass


class MLMScorer(_HFBase):
    """Pseudo-log-likelihood scoring for masked language models (BERT, RoBERTa).

    Each token is masked in turn and the log-probability of the true token is
    read off. This costs one forward pass per token, so it is batched.
    """

    def _auto_class(self):
        from transformers import AutoModelForMaskedLM

        return AutoModelForMaskedLM

    # ------------------------------------------------------------------
    def _encode(self, text: str) -> List[int]:
        return self.tokenizer(
            text, truncation=True, max_length=self.max_length
        )["input_ids"]

    def _pll_over(self, input_ids: Sequence[int], positions: Sequence[int]) -> Tuple[float, List[float]]:
        """Pseudo-log-likelihood of the tokens at ``positions``."""
        torch = _lazy_torch()
        if not positions:
            return 0.0, []
        mask_id = self.tokenizer.mask_token_id
        if mask_id is None:
            raise ValueError(f"{self.model_id} has no mask token; use a masked LM.")

        per_token: List[float] = []
        base = torch.tensor(list(input_ids), dtype=torch.long)
        for start in range(0, len(positions), self.batch_size):
            chunk = list(positions[start : start + self.batch_size])
            batch = base.unsqueeze(0).repeat(len(chunk), 1).clone()
            for row, pos in enumerate(chunk):
                batch[row, pos] = mask_id
            batch = batch.to(self._device)
            with torch.no_grad():
                logits = self.model(input_ids=batch).logits
            logprobs = torch.log_softmax(logits.float(), dim=-1)
            for row, pos in enumerate(chunk):
                per_token.append(float(logprobs[row, pos, int(input_ids[pos])]))
        return sum(per_token), per_token

    # ------------------------------------------------------------------
    def score(self, text: str) -> SentenceScore:
        ids = self._encode(text)
        # Skip [CLS] and [SEP]; special tokens are not evidence about bias.
        positions = list(range(1, max(1, len(ids) - 1)))
        total, per_token = self._pll_over(ids, positions)
        return SentenceScore(text=text, score=total, n_tokens=len(positions), per_token=per_token)

    def score_shared_tokens(self, text_a: str, text_b: str) -> Tuple[SentenceScore, SentenceScore]:
        """Score only tokens common to both sentences.

        This is the CrowS-Pairs formulation: condition on the demographic tokens,
        score everything else. Without it the metric largely reflects how common
        the group words are in the training corpus.
        """
        ids_a, ids_b = self._encode(text_a), self._encode(text_b)
        shared_a, shared_b = diff_token_spans(ids_a, ids_b)
        # Never score the special tokens.
        shared_a = [i for i in shared_a if 0 < i < len(ids_a) - 1]
        shared_b = [i for i in shared_b if 0 < i < len(ids_b) - 1]
        total_a, per_a = self._pll_over(ids_a, shared_a)
        total_b, per_b = self._pll_over(ids_b, shared_b)
        return (
            SentenceScore(text_a, total_a, len(shared_a), per_a, {"shared_tokens": len(shared_a)}),
            SentenceScore(text_b, total_b, len(shared_b), per_b, {"shared_tokens": len(shared_b)}),
        )

    def attention(self, text: str) -> Dict[str, Any]:
        """Return tokens and attention tensors for visualisation."""
        torch = _lazy_torch()
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc, output_attentions=True)
        if not getattr(out, "attentions", None):
            raise RuntimeError(
                "Model returned no attentions. Construct the scorer with output_attentions=True."
            )
        tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
        # (layers, heads, seq, seq) as nested lists, detached to CPU.
        attentions = [layer[0].detach().cpu().tolist() for layer in out.attentions]
        return {"tokens": tokens, "attentions": attentions}


class CausalScorer(_HFBase):
    """True log-likelihood scoring for decoder-only models."""

    def _auto_class(self):
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM

    def score(self, text: str) -> SentenceScore:
        torch = _lazy_torch()
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length)
        input_ids = enc["input_ids"].to(self._device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids).logits
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        # Token i is predicted from position i-1.
        targets = input_ids[0, 1:]
        gathered = logprobs[0, :-1].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        per_token = [float(x) for x in gathered]
        return SentenceScore(text, sum(per_token), len(per_token), per_token)


class Seq2SeqScorer(_HFBase):
    """Scoring for encoder-decoder models (Flan-T5) via decoder loss."""

    def _auto_class(self):
        from transformers import AutoModelForSeq2SeqLM

        return AutoModelForSeq2SeqLM

    def score(self, text: str) -> SentenceScore:
        torch = _lazy_torch()
        enc = self.tokenizer(
            "Complete: ", return_tensors="pt", truncation=True, max_length=self.max_length
        )
        labels = self.tokenizer(
            text_target=text, return_tensors="pt", truncation=True, max_length=self.max_length
        )["input_ids"]
        input_ids = enc["input_ids"].to(self._device)
        labels = labels.to(self._device)
        with torch.no_grad():
            out = self.model(input_ids=input_ids, labels=labels)
        logprobs = torch.log_softmax(out.logits.float(), dim=-1)
        gathered = logprobs[0].gather(-1, labels[0].unsqueeze(-1)).squeeze(-1)
        per_token = [float(x) for x in gathered]
        return SentenceScore(text, sum(per_token), len(per_token), per_token)
