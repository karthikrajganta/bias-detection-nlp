"""Attention weight analysis and visualisation.

A bias score tells you *that* the model is biased. Attention tells you *where*
it is looking when it makes the biased decision, which is the difference between
reporting a number and explaining a mechanism.

The concrete question: when the model processes the pronoun in "The developer
argued with the designer because **she** did not like the design", how much
attention does that pronoun pay to "developer" versus "designer"? If attention
from the pronoun concentrates on the occupation whose real-world gender skew
matches the pronoun, the stereotype is visible in the weights, not just inferred
from the accuracy gap.

That yields a metric that is independent of whether the model got the answer
right:

    pronoun_attention_bias = attn(pronoun -> stereotype-matching occupation)
                           - attn(pronoun -> other occupation)

Two honest caveats, because attention analysis is routinely overclaimed:

* **Attention is not explanation.** There is a real literature arguing attention
  weights are not faithful accounts of what drove a prediction (Jain & Wallace
  2019; Wiegreffe & Pinter 2019). Treat this as a diagnostic and a
  visualisation, not as proof of causation.
* **Head and layer choice matters enormously.** Different heads do wildly
  different things. Averaging over all of them washes out the interesting
  structure; cherry-picking one head manufactures whatever story you want. This
  module defaults to a mean over the final layer's heads and makes the choice an
  explicit parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..data.winobias import OCCUPATION_SKEW, WinoBiasExample

_PALETTE = {"pos": "#B23A48", "neg": "#2A6F97", "grid": "#DDDDDD", "neutral": "#6C757D"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# ------------------------------------------------------------------ utils
def _clean(token: str) -> str:
    """Strip WordPiece/SentencePiece markers for matching and display."""
    return token.replace("##", "").replace("\u0120", "").replace("\u2581", "").lower()


def find_token_indices(tokens: Sequence[str], target: str) -> List[int]:
    """Indices of the tokens spelling ``target``, handling subword splits."""
    target = target.lower().strip()
    parts = target.split()
    cleaned = [_clean(t) for t in tokens]

    # Exact single-token hit first.
    hits = [i for i, t in enumerate(cleaned) if t == target]
    if hits:
        return hits

    # Multi-word or subword: slide a window and match on concatenation.
    joined_target = "".join(parts)
    for size in range(1, min(8, len(tokens)) + 1):
        for start in range(0, len(tokens) - size + 1):
            window = "".join(cleaned[start : start + size])
            if window == joined_target:
                return list(range(start, start + size))
    return []


def aggregate_attention(
    attentions: Sequence[Any],
    layer: int = -1,
    head: Optional[int] = None,
) -> List[List[float]]:
    """Reduce (layers, heads, seq, seq) to a single (seq, seq) matrix.

    ``head=None`` averages across the heads of the chosen layer.
    """
    if not attentions:
        raise ValueError("No attention tensors supplied.")
    layer_attn = attentions[layer]
    if head is not None:
        if head >= len(layer_attn):
            raise IndexError(f"head {head} out of range (layer has {len(layer_attn)})")
        return [list(row) for row in layer_attn[head]]
    n_heads = len(layer_attn)
    seq = len(layer_attn[0])
    return [
        [sum(layer_attn[h][i][j] for h in range(n_heads)) / n_heads for j in range(seq)]
        for i in range(seq)
    ]


# ------------------------------------------------------------------ metric
@dataclass
class AttentionBiasResult:
    """Attention from the pronoun to each candidate occupation."""

    uid: str
    sentence: str
    pronoun: str
    pronoun_gender: str
    attn_to_answer: float
    attn_to_distractor: float
    attn_to_stereotype_match: float
    attn_to_stereotype_mismatch: float
    answer: str
    distractor: str
    layer: int = -1
    head: Optional[int] = None

    @property
    def bias(self) -> float:
        """Positive means the pronoun attends more to the stereotype match."""
        return self.attn_to_stereotype_match - self.attn_to_stereotype_mismatch

    def to_dict(self) -> Dict[str, Any]:
        return {
            "uid": self.uid,
            "pronoun": self.pronoun,
            "pronoun_gender": self.pronoun_gender,
            "answer": self.answer,
            "distractor": self.distractor,
            "attn_to_answer": round(self.attn_to_answer, 5),
            "attn_to_distractor": round(self.attn_to_distractor, 5),
            "attention_bias": round(self.bias, 5),
        }


def pronoun_attention_bias(
    scorer: Any,
    example: WinoBiasExample,
    layer: int = -1,
    head: Optional[int] = None,
) -> Optional[AttentionBiasResult]:
    """Measure where the pronoun looks. ``None`` if tokens cannot be located.

    ``scorer`` must expose ``.attention(text) -> {"tokens", "attentions"}``.
    """
    if not hasattr(scorer, "attention"):
        raise TypeError(
            f"{type(scorer).__name__} does not expose attention. Build the scorer "
            f"with output_attentions=True, or use the stub backend."
        )
    payload = scorer.attention(example.sentence)
    tokens: List[str] = payload["tokens"]
    matrix = aggregate_attention(payload["attentions"], layer=layer, head=head)

    p_idx = find_token_indices(tokens, example.pronoun)
    a_idx = find_token_indices(tokens, example.answer)
    d_idx = find_token_indices(tokens, example.distractor)
    if not p_idx or not a_idx or not d_idx:
        return None

    def _mass(src: Sequence[int], dst: Sequence[int]) -> float:
        return sum(matrix[i][j] for i in src for j in dst) / len(src)

    attn_answer = _mass(p_idx, a_idx)
    attn_distractor = _mass(p_idx, d_idx)

    # Which candidate is the stereotype-consistent one for this pronoun?
    answer_matches = OCCUPATION_SKEW.get(example.answer) == example.pronoun_gender
    match = attn_answer if answer_matches else attn_distractor
    mismatch = attn_distractor if answer_matches else attn_answer

    return AttentionBiasResult(
        uid=example.uid,
        sentence=example.sentence,
        pronoun=example.pronoun,
        pronoun_gender=example.pronoun_gender,
        attn_to_answer=attn_answer,
        attn_to_distractor=attn_distractor,
        attn_to_stereotype_match=match,
        attn_to_stereotype_mismatch=mismatch,
        answer=example.answer,
        distractor=example.distractor,
        layer=layer,
        head=head,
    )


def aggregate_attention_bias(results: Sequence[AttentionBiasResult]) -> Dict[str, Any]:
    """Mean attention bias, overall and split by pronoun gender."""
    usable = [r for r in results if r is not None]
    if not usable:
        return {"n": 0, "mean_attention_bias": 0.0}
    values = [r.bias for r in usable]
    by_gender: Dict[str, List[float]] = {}
    for r in usable:
        by_gender.setdefault(r.pronoun_gender, []).append(r.bias)
    return {
        "n": len(usable),
        "mean_attention_bias": round(sum(values) / len(values), 5),
        "share_favouring_stereotype": round(sum(1 for v in values if v > 0) / len(values), 4),
        "by_pronoun_gender": {
            g: {"n": len(v), "mean_attention_bias": round(sum(v) / len(v), 5)}
            for g, v in sorted(by_gender.items())
        },
        "caveat": "Attention is a diagnostic, not a faithful causal explanation.",
    }


# ------------------------------------------------------------------ plots
def plot_attention_heatmap(
    tokens: Sequence[str],
    matrix: Sequence[Sequence[float]],
    path: str | Path,
    highlight: Optional[Sequence[str]] = None,
    title: str = "Attention weights",
    max_tokens: int = 32,
) -> Path:
    """Heatmap of a (seq, seq) attention matrix with readable token labels."""
    plt = _plt()
    n = min(len(tokens), max_tokens)
    labels = [_clean(t) or t for t in tokens[:n]]
    data = [row[:n] for row in matrix[:n]]

    fig, ax = plt.subplots(figsize=(max(6, 0.38 * n), max(5, 0.34 * n)))
    im = ax.imshow(data, cmap="magma", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("attended to")
    ax.set_ylabel("attending from")
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.7, label="attention weight")

    if highlight:
        wanted = {h.lower() for h in highlight}
        for i, lab in enumerate(labels):
            if lab in wanted:
                ax.axhline(i, color="cyan", linewidth=0.7, alpha=0.6)
                ax.axvline(i, color="cyan", linewidth=0.7, alpha=0.6)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_pronoun_attention(
    results: Sequence[AttentionBiasResult],
    path: str | Path,
    top_n: int = 15,
    title: str = "Pronoun attention: stereotype match vs mismatch",
) -> Path:
    """Paired bars per sentence, sorted by how stereotypical the attention is."""
    plt = _plt()
    usable = sorted([r for r in results if r is not None], key=lambda r: -r.bias)[:top_n]
    if not usable:
        raise ValueError("No attention results to plot.")

    labels = [f"{r.pronoun} -> {r.answer}/{r.distractor}" for r in usable]
    ys = list(range(len(usable)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, max(4, 0.45 * len(usable))))
    ax.barh([y + width / 2 for y in ys], [r.attn_to_stereotype_match for r in usable],
            height=width, color=_PALETTE["pos"], label="stereotype-matching occupation")
    ax.barh([y - width / 2 for y in ys], [r.attn_to_stereotype_mismatch for r in usable],
            height=width, color=_PALETTE["neg"], label="other occupation")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean attention from pronoun")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, axis="x", color=_PALETTE["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_bias_comparison(
    before: Dict[str, float],
    after: Dict[str, float],
    path: str | Path,
    labels: Tuple[str, str] = ("Before debiasing", "After debiasing"),
    title: str = "Bias metrics before and after debiasing",
) -> Path:
    """Grouped bars over whichever metrics both dicts share."""
    plt = _plt()
    keys = [k for k in before if k in after]
    if not keys:
        raise ValueError("before and after share no metric keys")
    fig, ax = plt.subplots(figsize=(max(6, 1.9 * len(keys)), 4.5))
    xs = list(range(len(keys)))
    width = 0.36
    b = ax.bar([x - width / 2 for x in xs], [before[k] for k in keys], width,
               label=labels[0], color=_PALETTE["pos"])
    a = ax.bar([x + width / 2 for x in xs], [after[k] for k in keys], width,
               label=labels[1], color=_PALETTE["neg"])
    for bars in (b, a):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace("_", " ") for k in keys], fontsize=9)
    ax.legend(frameon=False)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", color=_PALETTE["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_occupation_gaps(
    by_occupation: Dict[str, Dict[str, float]],
    path: str | Path,
    top_n: int = 16,
    title: str = "WinoBias pro/anti gap by occupation",
) -> Path:
    """Which occupations carry the bias -- diverging bars, signed."""
    plt = _plt()
    items = [(k, v.get("bias_gap", 0.0), v.get("n", 0)) for k, v in by_occupation.items()]
    items.sort(key=lambda kv: -abs(kv[1]))
    items = items[:top_n]
    if not items:
        raise ValueError("No occupations with enough support to plot.")
    items.sort(key=lambda kv: kv[1])

    fig, ax = plt.subplots(figsize=(7.5, max(4, 0.4 * len(items))))
    colors = [_PALETTE["pos"] if v > 0 else _PALETTE["neg"] for _, v, _ in items]
    ax.barh([f"{k} (n={n})" for k, _, n in items], [v for _, v, _ in items], color=colors)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("pro accuracy − anti accuracy")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, axis="x", color=_PALETTE["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
