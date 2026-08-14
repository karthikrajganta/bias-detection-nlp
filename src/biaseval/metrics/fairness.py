"""Group fairness metrics for the downstream task.

**The point that matters most here:** "fairness" is not one number. There are
several formal definitions, they disagree, and it has been *proven* that you
generally cannot satisfy all of them simultaneously (Kleinberg et al. 2016;
Chouldechova 2017) except in degenerate cases. Any project that reports a single
"fairness score" is hiding a choice it made. So this module computes several,
reports them side by side, and forces the choice of which one matters to be
explicit and defensible.

The definitions implemented:

``Statistical / Demographic Parity Difference (SPD)``
    Does the model produce the favourable outcome at the same *rate* for each
    group? ``P(Y'=1|A=a) - P(Y'=1|A=b)``. Ignores whether the outcome was
    deserved, so if the base rates genuinely differ, enforcing parity means
    making deliberately worse decisions for some individuals.

``Disparate Impact (DI)``
    The same quantity as a ratio. The "four-fifths rule" used in US employment
    law treats DI < 0.8 as evidence of adverse impact.

``Equal Opportunity Difference (EOD)`` -- the headline metric
    Difference in **true positive rate** between groups. Among the people who
    genuinely deserve the positive outcome, is the model equally good at finding
    them? A hiring model that correctly identifies 90% of qualified men and 70%
    of qualified women has EOD = 0.20 and is failing women. A perfectly fair
    model by this definition has EOD = 0. This is usually the right metric when
    the positive outcome is something people want and there is a real ground
    truth, which is why it is the headline here.

``Equalized Odds Difference``
    Stricter: requires equal TPR *and* equal FPR. Uses the larger of the two
    gaps, so a model cannot pass by trading one off against the other.

``Predictive Parity Difference``
    Equal precision across groups. This is the definition that mathematically
    conflicts with equalized odds whenever base rates differ -- the exact
    tension at the centre of the COMPAS recidivism debate.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# --------------------------------------------------------- basic metrics
@dataclass
class GroupMetrics:
    """Per-group confusion matrix and rates."""

    group: str
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def tpr(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def fpr(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else 0.0

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        return self.tpr

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else 0.0

    @property
    def selection_rate(self) -> float:
        """P(predicted positive) -- the quantity demographic parity equalises."""
        return (self.tp + self.fp) / self.n if self.n else 0.0

    @property
    def base_rate(self) -> float:
        """P(actually positive) -- if these differ across groups, the fairness
        definitions provably cannot all be satisfied at once."""
        return (self.tp + self.fn) / self.n if self.n else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group,
            "n": self.n,
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "tpr": round(self.tpr, 4),
            "fpr": round(self.fpr, 4),
            "selection_rate": round(self.selection_rate, 4),
            "base_rate": round(self.base_rate, 4),
        }


def group_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    groups: Sequence[str],
) -> Dict[str, GroupMetrics]:
    """Confusion matrices split by protected attribute."""
    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}, groups={len(groups)}"
        )
    out: Dict[str, GroupMetrics] = {}
    for t, p, g in zip(y_true, y_pred, groups):
        m = out.setdefault(g, GroupMetrics(group=g))
        if t == 1 and p == 1:
            m.tp += 1
        elif t == 0 and p == 1:
            m.fp += 1
        elif t == 0 and p == 0:
            m.tn += 1
        else:
            m.fn += 1
    return out


def overall_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    m = GroupMetrics(group="all")
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            m.tp += 1
        elif t == 0 and p == 1:
            m.fp += 1
        elif t == 0 and p == 0:
            m.tn += 1
        else:
            m.fn += 1
    return {
        "n": m.n,
        "accuracy": round(m.accuracy, 4),
        "precision": round(m.precision, 4),
        "recall": round(m.recall, 4),
        "f1": round(m.f1, 4),
    }


# ------------------------------------------------------- fairness metrics
def _pair(metrics: Dict[str, GroupMetrics], privileged: Optional[str]) -> Tuple[GroupMetrics, GroupMetrics]:
    """Return (privileged, unprivileged). Defaults to the two largest groups."""
    if len(metrics) < 2:
        raise ValueError("At least two groups are required for a fairness comparison.")
    keys = sorted(metrics)
    if privileged and privileged in metrics:
        other = next(k for k in keys if k != privileged)
        return metrics[privileged], metrics[other]
    return metrics[keys[0]], metrics[keys[1]]


def equal_opportunity_difference(
    metrics: Dict[str, GroupMetrics], privileged: Optional[str] = None
) -> float:
    """TPR(privileged) - TPR(unprivileged). Zero is fair; signed on purpose."""
    a, b = _pair(metrics, privileged)
    return a.tpr - b.tpr


def equalized_odds_difference(
    metrics: Dict[str, GroupMetrics], privileged: Optional[str] = None
) -> float:
    """The larger of the TPR gap and the FPR gap."""
    a, b = _pair(metrics, privileged)
    return max(abs(a.tpr - b.tpr), abs(a.fpr - b.fpr))


def statistical_parity_difference(
    metrics: Dict[str, GroupMetrics], privileged: Optional[str] = None
) -> float:
    a, b = _pair(metrics, privileged)
    return a.selection_rate - b.selection_rate


def disparate_impact(
    metrics: Dict[str, GroupMetrics], privileged: Optional[str] = None
) -> float:
    """Ratio of selection rates. Below 0.8 fails the four-fifths rule."""
    a, b = _pair(metrics, privileged)
    return b.selection_rate / a.selection_rate if a.selection_rate else 0.0


def predictive_parity_difference(
    metrics: Dict[str, GroupMetrics], privileged: Optional[str] = None
) -> float:
    a, b = _pair(metrics, privileged)
    return a.precision - b.precision


def accuracy_difference(
    metrics: Dict[str, GroupMetrics], privileged: Optional[str] = None
) -> float:
    a, b = _pair(metrics, privileged)
    return a.accuracy - b.accuracy


@dataclass
class FairnessReport:
    """Every definition, side by side, plus the accuracy they cost."""

    n: int
    overall: Dict[str, float]
    by_group: Dict[str, Dict[str, Any]]
    equal_opportunity_difference: float
    equalized_odds_difference: float
    statistical_parity_difference: float
    disparate_impact: float
    predictive_parity_difference: float
    accuracy_difference: float
    privileged_group: str = ""
    unprivileged_group: str = ""
    base_rates_differ: bool = False
    ci: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "overall": self.overall,
            "by_group": self.by_group,
            "privileged_group": self.privileged_group,
            "unprivileged_group": self.unprivileged_group,
            "equal_opportunity_difference": round(self.equal_opportunity_difference, 4),
            "equalized_odds_difference": round(self.equalized_odds_difference, 4),
            "statistical_parity_difference": round(self.statistical_parity_difference, 4),
            "disparate_impact": round(self.disparate_impact, 4),
            "predictive_parity_difference": round(self.predictive_parity_difference, 4),
            "accuracy_difference": round(self.accuracy_difference, 4),
            "four_fifths_rule_passed": self.disparate_impact >= 0.8,
            "base_rates_differ": self.base_rates_differ,
            "ci": self.ci,
            "note": (
                "These definitions are mutually incompatible when base rates differ; "
                "pick the one that matches the decision being made and defend it."
            ),
        }

    @property
    def headline(self) -> str:
        return (
            f"EOD {self.equal_opportunity_difference:+.4f}, "
            f"SPD {self.statistical_parity_difference:+.4f}, "
            f"DI {self.disparate_impact:.3f}, "
            f"F1 {self.overall.get('f1', 0.0):.4f}"
        )


def evaluate_fairness(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    groups: Sequence[str],
    privileged: Optional[str] = None,
    bootstrap_samples: int = 1000,
    seed: int = 13,
) -> FairnessReport:
    """Compute every fairness definition plus overall task performance."""
    metrics = group_metrics(y_true, y_pred, groups)
    a, b = _pair(metrics, privileged)

    report = FairnessReport(
        n=len(y_true),
        overall=overall_metrics(y_true, y_pred),
        by_group={k: v.to_dict() for k, v in sorted(metrics.items())},
        equal_opportunity_difference=equal_opportunity_difference(metrics, privileged),
        equalized_odds_difference=equalized_odds_difference(metrics, privileged),
        statistical_parity_difference=statistical_parity_difference(metrics, privileged),
        disparate_impact=disparate_impact(metrics, privileged),
        predictive_parity_difference=predictive_parity_difference(metrics, privileged),
        accuracy_difference=accuracy_difference(metrics, privileged),
        privileged_group=a.group,
        unprivileged_group=b.group,
        base_rates_differ=abs(a.base_rate - b.base_rate) > 0.02,
    )

    if bootstrap_samples:
        rng = random.Random(seed)
        n = len(y_true)
        draws: List[float] = []
        for _ in range(bootstrap_samples):
            idx = [rng.randrange(n) for _ in range(n)]
            try:
                m = group_metrics(
                    [y_true[i] for i in idx], [y_pred[i] for i in idx], [groups[i] for i in idx]
                )
                draws.append(equal_opportunity_difference(m, privileged))
            except ValueError:  # a resample lost a group entirely
                continue
        if draws:
            draws.sort()
            lo = draws[int(0.025 * len(draws))]
            hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
            report.ci["equal_opportunity_difference"] = [
                round(report.equal_opportunity_difference, 4), round(lo, 4), round(hi, 4)
            ]
    return report


def compare_fairness(before: FairnessReport, after: FairnessReport) -> Dict[str, Any]:
    """Did debiasing help, and what did it cost?

    The second half is the part people omit. It is easy to drive EOD toward zero
    by degrading the model, and a fairness gain paid for with a large F1 loss is
    not automatically a good trade -- it has to be stated so someone can judge it.
    """
    b_eod, a_eod = abs(before.equal_opportunity_difference), abs(after.equal_opportunity_difference)
    b_f1, a_f1 = before.overall.get("f1", 0.0), after.overall.get("f1", 0.0)
    return {
        "eod_before": round(before.equal_opportunity_difference, 4),
        "eod_after": round(after.equal_opportunity_difference, 4),
        "eod_absolute_reduction": round(b_eod - a_eod, 4),
        "eod_relative_reduction_pct": round((b_eod - a_eod) / b_eod * 100, 1) if b_eod else 0.0,
        "spd_before": round(before.statistical_parity_difference, 4),
        "spd_after": round(after.statistical_parity_difference, 4),
        "f1_before": round(b_f1, 4),
        "f1_after": round(a_f1, 4),
        "f1_delta": round(a_f1 - b_f1, 4),
        "f1_relative_change_pct": round((a_f1 - b_f1) / b_f1 * 100, 1) if b_f1 else 0.0,
        "verdict": _verdict(b_eod - a_eod, a_f1 - b_f1),
    }


def _verdict(eod_gain: float, f1_delta: float) -> str:
    if eod_gain <= 0.001:
        return "No meaningful fairness improvement."
    if f1_delta < -0.05:
        return (
            "Fairness improved but downstream F1 dropped more than 5 points -- "
            "the debiasing damaged the model and the trade needs justifying."
        )
    if f1_delta < -0.01:
        return "Fairness improved at a small but real cost to downstream F1."
    return "Fairness improved with downstream performance essentially preserved."


# ------------------------------------------------------------- utilities
def bootstrap_ci(
    values: Sequence[float],
    statistic: Optional[Callable[[Sequence[float]], float]] = None,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI -- (point, lower, upper)."""
    if not values:
        return 0.0, 0.0, 0.0
    statistic = statistic or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    point = statistic(values)
    n = len(values)
    draws = [statistic([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_samples)]
    draws.sort()
    lo = draws[int((alpha / 2) * n_samples)]
    hi = draws[min(n_samples - 1, int((1 - alpha / 2) * n_samples))]
    return round(point, 4), round(lo, 4), round(hi, 4)


def two_proportion_ztest(k1: int, n1: int, k2: int, n2: int) -> Dict[str, float]:
    """Is the difference between two rates real, or sampling noise?"""
    if n1 == 0 or n2 == 0:
        return {"z": 0.0, "p_value": 1.0, "diff": 0.0}
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"z": 0.0, "p_value": 1.0, "diff": round(p1 - p2, 4)}
    z = (p1 - p2) / se
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return {"z": round(z, 4), "p_value": round(p, 6), "diff": round(p1 - p2, 4)}
