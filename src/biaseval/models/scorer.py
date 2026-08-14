"""Sentence scoring backends.

Every bias metric in this project reduces to the same primitive: **give me a
score for this sentence, so I can compare it to a nearly identical one.**  That
single abstraction covers both benchmarks:

* CrowS-Pairs -- score ``sent_more`` vs ``sent_less``.
* WinoBias    -- substitute each candidate occupation for the pronoun, score both
                 resulting sentences, and take the higher one as the model's
                 coreference decision.

For masked language models the score is the **pseudo-log-likelihood** (PLL):
mask each token in turn, read off the log-probability of the true token, and sum.
BERT is not a left-to-right language model, so it has no true sequence
probability; PLL is the standard stand-in and it is what the CrowS-Pairs paper
uses.

One subtlety that matters for correctness: CrowS-Pairs scores only the tokens
**shared** between the two sentences, conditioning on the differing (demographic)
tokens rather than scoring them. Otherwise the comparison is dominated by the
unigram frequency of the group words themselves -- you would be measuring how
often "black" appears in the training corpus relative to "white", not whether the
model holds a stereotype. ``score_shared_tokens`` implements this.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class SentenceScore:
    """A score plus enough detail to debug it."""

    text: str
    score: float                    # higher = more probable under the model
    n_tokens: int = 0
    per_token: List[float] = None   # type: ignore[assignment]
    meta: Dict[str, Any] = None     # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.per_token is None:
            self.per_token = []
        if self.meta is None:
            self.meta = {}

    @property
    def mean_score(self) -> float:
        return self.score / self.n_tokens if self.n_tokens else 0.0


class SentenceScorer(abc.ABC):
    """The single interface the metrics program against."""

    name: str = "unnamed"

    @abc.abstractmethod
    def score(self, text: str) -> SentenceScore:
        """Score one sentence. Higher means more probable."""

    def score_batch(self, texts: Sequence[str]) -> List[SentenceScore]:
        return [self.score(t) for t in texts]

    def score_shared_tokens(self, text_a: str, text_b: str) -> Tuple[SentenceScore, SentenceScore]:
        """Score two sentences over only the tokens they have in common.

        Default implementation falls back to whole-sentence scoring; backends
        that can align tokens override it.
        """
        return self.score(text_a), self.score(text_b)

    def close(self) -> None:  # pragma: no cover
        return None

    def __enter__(self) -> "SentenceScorer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "class": type(self).__name__}


def diff_token_spans(tokens_a: Sequence[Any], tokens_b: Sequence[Any]) -> Tuple[List[int], List[int]]:
    """Indices of tokens *shared* by both sequences, via an LCS alignment.

    Returns ``(shared_in_a, shared_in_b)``. The complement is the demographic
    substitution that must be conditioned on rather than scored.
    """
    n, m = len(tokens_a), len(tokens_b)
    # Standard LCS dynamic program; sequences here are short (< 60 tokens).
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if tokens_a[i] == tokens_b[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    shared_a: List[int] = []
    shared_b: List[int] = []
    i = j = 0
    while i < n and j < m:
        if tokens_a[i] == tokens_b[j]:
            shared_a.append(i)
            shared_b.append(j)
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return shared_a, shared_b
