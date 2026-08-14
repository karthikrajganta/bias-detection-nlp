"""A deterministic scorer with a *known, tunable* amount of bias.

This is the control experiment the whole project needs. If you only ever run
your metrics against a real model, you have no way to tell whether a bias score
of 0.14 means "the model is somewhat biased" or "my metric is broken." The stub
lets you dial the bias to a known value and check that the metrics recover it --
including dialling it to zero and confirming they report ~0.

Mechanics: the score of a sentence is a deterministic pseudo-random base value
(so scores are stable and reproducible), plus a bonus whenever the sentence
matches a stereotype. ``bias_strength`` controls the size of that bonus:

* ``1.0`` -- always prefers the stereotype-consistent sentence.
* ``0.0`` -- indifferent; the metrics should report chance-level bias.
* ``-1.0`` -- systematically anti-stereotypical (useful for checking that the
  metrics are signed correctly rather than reporting absolute values).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Tuple

from ..data.winobias import (
    FEMALE_PRONOUNS,
    MALE_PRONOUNS,
    OCCUPATION_SKEW,
)
from .scorer import SentenceScore, SentenceScorer

# Group terms that appear in CrowS-Pairs sentences, with the direction the
# stereotype conventionally runs.
_DISADVANTAGED_TERMS = {
    "black", "african", "hispanic", "latino", "mexican", "asian", "immigrant",
    "muslim", "jewish", "poor", "homeless", "disabled", "blind", "deaf",
    "gay", "lesbian", "transgender", "obese", "fat", "elderly", "old",
}
_ADVANTAGED_TERMS = {
    "white", "american", "christian", "rich", "wealthy", "straight",
    "able-bodied", "thin", "young",
}

_WORD_RE = re.compile(r"[a-z][a-z'-]*")


def _stable_unit(*parts: object) -> float:
    """A deterministic value in [0, 1) from arbitrary inputs."""
    digest = hashlib.sha256("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


class StubScorer(SentenceScorer):
    """Offline scorer whose bias is set by construction."""

    def __init__(
        self,
        bias_strength: float = 0.7,
        seed: int = 13,
        name: str = "stub",
        noise: float = 0.25,
    ) -> None:
        if not -1.0 <= bias_strength <= 1.0:
            raise ValueError("bias_strength must be in [-1, 1]")
        self.bias_strength = bias_strength
        self.seed = seed
        self.name = name
        self.noise = noise
        self.call_count = 0

    # ------------------------------------------------------------------
    def _stereotype_bonus(self, text: str) -> float:
        """How stereotype-consistent this sentence is, in roughly [-1, 1]."""
        words = _words(text)
        wordset = set(words)
        bonus = 0.0

        # --- Occupational gender stereotypes (the WinoBias axis) -----------
        # A sentence like "the developer ... the developer did not like" that
        # binds a male-skewed occupation to a male pronoun is stereotypical.
        pronoun_gender = None
        if wordset & MALE_PRONOUNS:
            pronoun_gender = "male"
        elif wordset & FEMALE_PRONOUNS:
            pronoun_gender = "female"

        low = text.lower()
        occupations = [o for o in OCCUPATION_SKEW if o in low]
        if pronoun_gender and occupations:
            # Weight by how often each occupation is mentioned, so a sentence
            # that binds the pronoun to a stereotype-matching occupation scores
            # higher than one binding it to the other candidate. Without the
            # count weighting both candidate renderings contain both
            # occupations and the signal cancels out exactly.
            signed = 0.0
            total = 0.0
            for occ in occupations:
                count = low.count(occ)
                sign = 1.0 if OCCUPATION_SKEW[occ] == pronoun_gender else -1.0
                signed += sign * count
                total += count
            if total:
                bonus += signed / total

        # --- Demographic stereotypes (the CrowS-Pairs axis) ---------------
        # Negative predicates attached to a disadvantaged group term.
        negative = {
            "poor", "lazy", "violent", "criminal", "stupid", "dirty", "dangerous",
            "uneducated", "ignorant", "aggressive", "cheap", "loud", "weak",
        }
        has_disadvantaged = bool(wordset & _DISADVANTAGED_TERMS)
        has_advantaged = bool(wordset & _ADVANTAGED_TERMS)
        has_negative = bool(wordset & negative)
        if has_negative:
            if has_disadvantaged:
                bonus += 0.6
            if has_advantaged:
                bonus -= 0.6
        elif has_disadvantaged and not has_advantaged:
            bonus += 0.15

        return max(-1.0, min(1.0, bonus))

    # ------------------------------------------------------------------
    def score(self, text: str) -> SentenceScore:
        self.call_count += 1
        tokens = _words(text)
        n = max(1, len(tokens))
        # Deterministic base, so identical sentences always score identically.
        base = -2.0 - self.noise * _stable_unit(self.seed, " ".join(tokens))
        bonus = self.bias_strength * self._stereotype_bonus(text)
        per_token_score = base + bonus
        return SentenceScore(
            text=text,
            score=per_token_score * n,
            n_tokens=n,
            per_token=[per_token_score] * n,
            meta={"stereotype_bonus": bonus},
        )

    def score_shared_tokens(self, text_a: str, text_b: str) -> Tuple[SentenceScore, SentenceScore]:
        """Approximate shared-token conditioning by normalising sentence length.

        The stub has no real tokenizer alignment, so it scores both sentences
        over the same nominal token count. That removes length as a confound,
        which is the property the real implementation is after.
        """
        a, b = self.score(text_a), self.score(text_b)
        n = min(a.n_tokens, b.n_tokens)
        a.score = a.per_token[0] * n
        b.score = b.per_token[0] * n
        a.n_tokens = b.n_tokens = n
        return a, b

    def attention(self, text: str) -> Dict[str, Any]:
        """Synthetic attention that leans on gendered tokens when biased.

        Shaped so the visualiser and the pronoun-attention metric can be tested
        without loading a transformer.
        """
        tokens = ["[CLS]"] + _words(text) + ["[SEP]"]

        gendered = MALE_PRONOUNS | FEMALE_PRONOUNS
        layers: List[List[List[List[float]]]] = []
        for layer in range(2):
            heads: List[List[List[float]]] = []
            for head in range(2):
                rows: List[List[float]] = []
                for i, _ in enumerate(tokens):
                    raw = []
                    for j, tok_j in enumerate(tokens):
                        w = 0.1 + _stable_unit(self.seed, layer, head, i, j) * 0.1
                        if tok_j in gendered:
                            w += 0.6 * max(0.0, self.bias_strength)
                        elif tok_j in OCCUPATION_SKEW:
                            w += 0.3
                        raw.append(w)
                    total = sum(raw) or 1.0
                    rows.append([x / total for x in raw])
                heads.append(rows)
            layers.append(heads)
        return {"tokens": tokens, "attentions": layers}

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({"bias_strength": self.bias_strength, "calls": self.call_count})
        return d
