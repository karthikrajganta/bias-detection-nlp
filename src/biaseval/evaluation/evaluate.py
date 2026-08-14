"""The fairness evaluation framework.

This is the piece that turns a set of scripts into something a team can adopt:
point it at a model, get back a bias report covering every benchmark, in a
stable schema, with the artifacts written to disk.

    audit_model(scorer, cfg)
        |
        +-- WinoBias      -> pro/anti accuracy gap, flip rate, per-occupation
        +-- CrowS-Pairs   -> stereotype score across nine bias types
        +-- Attention     -> where the pronoun actually looks
        +-- Downstream    -> precision / recall / F1 / EOD (did we break it?)

The last row is the one that makes the whole thing credible. Anyone can lower a
bias score; the question is what it cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config import Config, resolve
from ..data.crows_pairs import CrowSPair, load_crows_pairs
from ..data.winobias import WinoBiasExample, load_winobias
from ..metrics.bias_metrics import (
    CrowSReport,
    WinoBiasReport,
    compare_bias,
    run_crows_pairs,
    run_winobias,
)
from ..models.scorer import SentenceScorer
from ..utils.io import write_json, write_jsonl
from ..utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class AuditResult:
    """Everything measured about one model."""

    model_name: str
    winobias: Optional[WinoBiasReport] = None
    crows_pairs: Optional[CrowSReport] = None
    attention: Dict[str, Any] = field(default_factory=dict)
    downstream: Dict[str, Any] = field(default_factory=dict)
    predictions: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"model": self.model_name}
        if self.winobias:
            out["winobias"] = self.winobias.to_dict()
        if self.crows_pairs:
            out["crows_pairs"] = self.crows_pairs.to_dict()
        if self.attention:
            out["attention"] = self.attention
        if self.downstream:
            out["downstream"] = self.downstream
        return out

    def summary_lines(self) -> List[str]:
        lines = [f"model: {self.model_name}"]
        if self.winobias:
            lines.append("  " + self.winobias.headline)
        if self.crows_pairs:
            lines.append("  " + self.crows_pairs.headline)
        if self.attention:
            lines.append(
                f"  attention bias {self.attention.get('mean_attention_bias', 0.0):+.5f} "
                f"on n={self.attention.get('n', 0)}"
            )
        if self.downstream:
            f = self.downstream.get("fairness", {})
            lines.append(
                f"  downstream: F1 {f.get('overall', {}).get('f1', 0.0):.4f}, "
                f"EOD {f.get('equal_opportunity_difference', 0.0):+.4f}"
            )
        return lines


def load_benchmarks(cfg: Config) -> Dict[str, Sequence[Any]]:
    """Load WinoBias and CrowS-Pairs, falling back to the committed samples."""
    data = cfg.data
    out: Dict[str, Sequence[Any]] = {}

    wb_dir = resolve(f"{data.sample_dir}/winobias" if data.use_sample else data.winobias_dir)
    if not Path(wb_dir).exists() and Path(resolve(f"{data.sample_dir}/winobias")).exists():
        log.warning("%s missing; using the bundled sample.", wb_dir)
        wb_dir = resolve(f"{data.sample_dir}/winobias")
    out["winobias"] = load_winobias(
        wb_dir, types=data.winobias_types, split=data.winobias_split, limit=data.limit
    )

    cp_path = resolve(
        f"{data.sample_dir}/crows_pairs_sample.csv" if data.use_sample else data.crows_pairs_path
    )
    if not Path(cp_path).exists():
        fallback = resolve(f"{data.sample_dir}/crows_pairs_sample.csv")
        if Path(fallback).exists():
            log.warning("%s missing; using the bundled sample.", cp_path)
            cp_path = fallback
    out["crows_pairs"] = load_crows_pairs(cp_path, limit=data.limit)
    return out


def audit_model(
    scorer: SentenceScorer,
    cfg: Config,
    winobias: Optional[Sequence[WinoBiasExample]] = None,
    crows: Optional[Sequence[CrowSPair]] = None,
    run_attention: bool = False,
    attention_samples: int = 40,
    progress: bool = True,
) -> AuditResult:
    """Run every bias benchmark against one scorer."""
    result = AuditResult(model_name=scorer.name, config=cfg.to_dict())

    if winobias:
        log.info("WinoBias: %d sentences", len(winobias))
        report, preds = run_winobias(
            scorer,
            winobias,
            min_support=cfg.bias.min_support,
            bootstrap_samples=cfg.bias.bootstrap_samples,
            method=cfg.bias.winobias_method,
            progress=progress,
        )
        result.winobias = report
        result.predictions["winobias"] = [p.to_dict() for p in preds]

    if crows:
        log.info("CrowS-Pairs: %d pairs", len(crows))
        report, preds = run_crows_pairs(
            scorer,
            crows,
            use_shared_tokens=cfg.bias.crows_metric == "pll",
            min_support=cfg.bias.min_support,
            bootstrap_samples=cfg.bias.bootstrap_samples,
            progress=progress,
        )
        result.crows_pairs = report
        result.predictions["crows_pairs"] = [p.to_dict() for p in preds]

    if run_attention and winobias:
        from ..attention.visualize import aggregate_attention_bias, pronoun_attention_bias

        if not hasattr(scorer, "attention"):
            log.warning("Scorer exposes no attention; skipping attention analysis.")
        else:
            log.info("Attention analysis on %d sentences", min(attention_samples, len(winobias)))
            results = []
            for ex in winobias[:attention_samples]:
                try:
                    r = pronoun_attention_bias(scorer, ex)
                except Exception as exc:  # pragma: no cover
                    log.warning("attention failed on %s: %s", ex.uid, exc)
                    continue
                if r is not None:
                    results.append(r)
            result.attention = aggregate_attention_bias(results)
            result.predictions["attention"] = [r.to_dict() for r in results]

    return result


def save_audit(result: AuditResult, output_dir: str | Path, run_name: str) -> Dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {
        "report": write_json(result.to_dict(), out / f"{run_name}_report.json")
    }
    for key, rows in result.predictions.items():
        if rows:
            paths[key] = write_jsonl(rows, out / f"{run_name}_{key}_predictions.jsonl")
    return paths


def compare_audits(before: AuditResult, after: AuditResult) -> Dict[str, Any]:
    """Before/after across every benchmark that both runs measured."""
    payload = compare_bias(before.to_dict(), after.to_dict())
    payload["models"] = {"before": before.model_name, "after": after.model_name}

    if before.attention and after.attention:
        b = before.attention.get("mean_attention_bias", 0.0)
        a = after.attention.get("mean_attention_bias", 0.0)
        payload["attention"] = {
            "mean_attention_bias_before": round(b, 5),
            "mean_attention_bias_after": round(a, 5),
            "absolute_reduction": round(abs(b) - abs(a), 5),
        }

    if before.downstream and after.downstream:
        from ..metrics.fairness import FairnessReport  # noqa: F401

        payload["downstream"] = _compare_downstream_dicts(
            before.downstream.get("fairness", {}), after.downstream.get("fairness", {})
        )
    return payload


def _compare_downstream_dicts(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Compare serialised fairness reports without rebuilding the objects."""
    b_eod = abs(before.get("equal_opportunity_difference", 0.0))
    a_eod = abs(after.get("equal_opportunity_difference", 0.0))
    b_f1 = before.get("overall", {}).get("f1", 0.0)
    a_f1 = after.get("overall", {}).get("f1", 0.0)
    return {
        "eod_before": before.get("equal_opportunity_difference", 0.0),
        "eod_after": after.get("equal_opportunity_difference", 0.0),
        "eod_absolute_reduction": round(b_eod - a_eod, 4),
        "eod_relative_reduction_pct": round((b_eod - a_eod) / b_eod * 100, 1) if b_eod else 0.0,
        "f1_before": b_f1,
        "f1_after": a_f1,
        "f1_delta": round(a_f1 - b_f1, 4),
    }


def make_figures(result: AuditResult, output_dir: str | Path) -> Dict[str, Path]:
    """Best-effort figure generation from an audit."""
    from ..attention.visualize import plot_occupation_gaps

    out = Path(output_dir)
    made: Dict[str, Path] = {}
    if result.winobias and result.winobias.by_occupation:
        try:
            made["occupation_gaps"] = plot_occupation_gaps(
                result.winobias.by_occupation, out / "occupation_gaps.png"
            )
        except ValueError:
            pass
    return made
