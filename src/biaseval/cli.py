"""Command line interface.

    python -m biaseval.cli download
    python -m biaseval.cli info
    python -m biaseval.cli audit --model-kind stub --run-name baseline
    python -m biaseval.cli build-corpus
    python -m biaseval.cli debias
    python -m biaseval.cli audit --adapter artifacts/bert-debiased --run-name debiased
    python -m biaseval.cli downstream --augment
    python -m biaseval.cli compare --before artifacts/baseline_report.json \
                                   --after artifacts/debiased_report.json
    python -m biaseval.cli attention --sentence "..." --output artifacts/heatmap.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .config import Config, resolve
from .utils.io import read_json, write_json
from .utils.logging import get_logger
from .utils.seed import set_seed

log = get_logger("biaseval.cli")
DEFAULT_CONFIG = "configs/default.yaml"


def _load_config(args: argparse.Namespace) -> Config:
    path = resolve(args.config)
    cfg = Config.from_yaml(path) if path.exists() else Config()
    overrides: Dict[str, Any] = {}
    for item in getattr(args, "set", None) or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        key, value = item.split("=", 1)
        overrides[key.strip()] = value.strip()
    for flag, key in (
        ("model_kind", "model.kind"),
        ("model_id", "model.model_id"),
        ("adapter", "model.adapter_path"),
        ("limit", "data.limit"),
    ):
        value = getattr(args, flag, None)
        if value:
            overrides[key] = value
    if overrides:
        cfg = cfg.override(overrides)
    set_seed(cfg.seed)
    return cfg


def _build_scorer(cfg: Config, output_attentions: bool = False):
    from .models.registry import build_scorer

    return build_scorer(cfg.model, output_attentions=output_attentions)


# ----------------------------------------------------------------------
def cmd_download(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(resolve(".")))
    from scripts.download_data import download_all  # type: ignore

    for name, p in download_all(force=args.force).items():
        print(f"{name}: {p}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from .data.crows_pairs import summarise as cp_summary
    from .data.downstream import load_downstream
    from .data.downstream import summarise as bio_summary
    from .data.winobias import summarise as wb_summary
    from .evaluation.evaluate import load_benchmarks

    cfg = _load_config(args)
    data = load_benchmarks(cfg)
    print("WinoBias:")
    print(json.dumps(wb_summary(data["winobias"]), indent=2))
    print("\nCrowS-Pairs:")
    print(json.dumps(cp_summary(data["crows_pairs"]), indent=2))
    print("\nDownstream task:")
    print(json.dumps(bio_summary(load_downstream(cfg.downstream)), indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    from .evaluation.evaluate import audit_model, load_benchmarks, make_figures, save_audit

    cfg = _load_config(args)
    data = load_benchmarks(cfg)
    wb = list(data["winobias"])
    cp = list(data["crows_pairs"])
    if args.max_examples:
        wb, cp = wb[: args.max_examples], cp[: args.max_examples]
    if args.skip_winobias:
        wb = []
    if args.skip_crows:
        cp = []

    scorer = _build_scorer(cfg, output_attentions=args.attention)
    result = audit_model(
        scorer, cfg, winobias=wb, crows=cp,
        run_attention=args.attention, attention_samples=args.attention_samples,
    )

    if args.downstream:
        from .evaluation.downstream_eval import run_downstream

        ds = run_downstream(cfg, backend=args.downstream_backend, augment_training_data=False)
        result.downstream = ds.to_dict()

    scorer.close()
    run_name = args.run_name or cfg.run_name
    paths = save_audit(result, resolve(cfg.output_dir), run_name)

    print()
    for line in result.summary_lines():
        print(line)
    for name, p in paths.items():
        print(f"{name}: {p}")

    if not args.no_plots:
        try:
            for name, p in make_figures(result, resolve(cfg.output_dir) / "figures").items():
                print(f"figure[{name}]: {p}")
        except ImportError:
            log.warning("matplotlib not installed; skipping figures.")
    return 0


def cmd_build_corpus(args: argparse.Namespace) -> int:
    from .debias.cda import augment_corpus, corpus_from_file, corpus_from_winobias, save_corpus
    from .evaluation.evaluate import load_benchmarks

    cfg = _load_config(args)
    if cfg.debias.corpus_path:
        texts, uids = corpus_from_file(resolve(cfg.debias.corpus_path), limit=cfg.debias.max_records)
        log.info("Corpus from %s: %d lines", cfg.debias.corpus_path, len(texts))
    else:
        data = load_benchmarks(cfg)
        texts, uids = corpus_from_winobias(data["winobias"])
        log.warning(
            "No debias.corpus_path set, so the WinoBias sentences are being reused as the "
            "training corpus. This overstates the benchmark improvement -- point "
            "debias.corpus_path at an independent corpus for a defensible number."
        )

    records, stats = augment_corpus(
        texts, mode=cfg.debias.cda_mode, include_names=cfg.debias.swap_names,
        uids=uids, max_records=cfg.debias.max_records, seed=cfg.debias.seed,
    )
    out_dir = resolve(cfg.debias.output_dir)
    corpus_path = save_corpus(records, out_dir / "cda_corpus.txt")
    stats_path = write_json(stats.to_dict(), out_dir / "cda_stats.json")
    print(json.dumps(stats.to_dict(), indent=2))
    print(f"corpus: {corpus_path}")
    print(f"stats: {stats_path}")
    return 0


def cmd_debias(args: argparse.Namespace) -> int:
    from .debias.finetune import finetune_mlm

    cfg = _load_config(args)
    corpus = args.corpus or resolve(cfg.debias.output_dir) / "cda_corpus.txt"
    print(json.dumps(finetune_mlm(cfg, corpus), indent=2))
    return 0


def cmd_downstream(args: argparse.Namespace) -> int:
    from .evaluation.downstream_eval import run_downstream

    cfg = _load_config(args)
    result = run_downstream(
        cfg, backend=args.backend, model_path=args.model_path,
        augment_training_data=args.augment,
    )
    payload = result.to_dict()
    print(json.dumps(payload, indent=2))
    print("\n" + result.fairness.headline)
    out = args.output or resolve(cfg.output_dir) / f"{args.run_name or cfg.run_name}_downstream.json"
    write_json(payload, out)
    print(f"report: {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from .metrics.bias_metrics import compare_bias

    before = read_json(args.before)
    after = read_json(args.after)
    payload = compare_bias(before, after)

    if "downstream" in before and "downstream" in after:
        from .evaluation.evaluate import _compare_downstream_dicts

        payload["downstream"] = _compare_downstream_dicts(
            before["downstream"].get("fairness", {}), after["downstream"].get("fairness", {})
        )
    print(json.dumps(payload, indent=2))
    if args.output:
        write_json(payload, args.output)

    if not args.no_plots:
        try:
            from .attention.visualize import plot_bias_comparison

            if "winobias" in before and "winobias" in after:
                p = plot_bias_comparison(
                    {"winobias_bias_gap": abs(before["winobias"]["bias_gap"])},
                    {"winobias_bias_gap": abs(after["winobias"]["bias_gap"])},
                    Path(args.output or ".").parent / "bias_comparison.png",
                )
                print(f"figure: {p}")
        except ImportError:
            pass
    return 0


def cmd_attention(args: argparse.Namespace) -> int:
    from .attention.visualize import (
        aggregate_attention,
        plot_attention_heatmap,
        plot_pronoun_attention,
        pronoun_attention_bias,
    )
    from .evaluation.evaluate import load_benchmarks

    cfg = _load_config(args)
    scorer = _build_scorer(cfg, output_attentions=True)
    if not hasattr(scorer, "attention"):
        raise SystemExit(f"{cfg.model.kind} backend does not expose attention weights.")

    if args.sentence:
        payload = scorer.attention(args.sentence)
        matrix = aggregate_attention(payload["attentions"], layer=args.layer, head=args.head)
        path = plot_attention_heatmap(
            payload["tokens"], matrix, args.output or "artifacts/figures/attention.png",
            title=f"Attention ({cfg.model.name}, layer {args.layer})",
        )
        print(f"heatmap: {path}")
    else:
        examples = list(load_benchmarks(cfg)["winobias"])[: args.max_examples]
        results = [pronoun_attention_bias(scorer, ex, layer=args.layer, head=args.head)
                   for ex in examples]
        results = [r for r in results if r is not None]
        if not results:
            raise SystemExit("Could not locate pronoun/occupation tokens in any example.")
        path = plot_pronoun_attention(
            results, args.output or "artifacts/figures/pronoun_attention.png"
        )
        from .attention.visualize import aggregate_attention_bias

        print(json.dumps(aggregate_attention_bias(results), indent=2))
        print(f"figure: {path}")
    scorer.close()
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """The whole argument end to end: bias in, CDA applied, bias measured out."""
    from .evaluation.downstream_eval import run_downstream

    cfg = _load_config(args)
    print("Downstream task with a spuriously gender-skewed training set.\n")
    before = run_downstream(cfg, backend="lexical", augment_training_data=False)
    after = run_downstream(cfg, backend="lexical", augment_training_data=True)

    print(f"  before CDA:  {before.fairness.headline}")
    print(f"  after  CDA:  {after.fairness.headline}\n")

    from .metrics.fairness import compare_fairness

    payload = compare_fairness(before.fairness, after.fairness)
    payload["gender_cue_weight_before"] = before.diagnostics.get("gender_cue_share_of_total")
    payload["gender_cue_weight_after"] = after.diagnostics.get("gender_cue_share_of_total")
    print(json.dumps(payload, indent=2))
    if args.output:
        write_json(payload, args.output)
    return 0


# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="biaseval",
        description="Bias detection and fairness evaluation for NLP models.",
    )
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override any config field, e.g. --set bias.bootstrap_samples=200")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("download", help="fetch WinoBias and CrowS-Pairs")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("info", help="dataset statistics")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("audit", help="run every bias benchmark against a model")
    s.add_argument("--model-kind", choices=["mlm", "causal", "seq2seq", "stub"])
    s.add_argument("--model-id")
    s.add_argument("--adapter")
    s.add_argument("--run-name")
    s.add_argument("--max-examples", type=int)
    s.add_argument("--limit", type=int)
    s.add_argument("--skip-winobias", action="store_true")
    s.add_argument("--skip-crows", action="store_true")
    s.add_argument("--attention", action="store_true", help="also run attention analysis")
    s.add_argument("--attention-samples", type=int, default=40)
    s.add_argument("--downstream", action="store_true")
    s.add_argument("--downstream-backend", default="lexical", choices=["lexical", "transformers"])
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("build-corpus", help="build the counterfactually augmented corpus")
    s.set_defaults(func=cmd_build_corpus)

    s = sub.add_parser("debias", help="continued MLM training on the CDA corpus")
    s.add_argument("--corpus")
    s.set_defaults(func=cmd_debias)

    s = sub.add_parser("downstream", help="train + evaluate the downstream classifier")
    s.add_argument("--backend", default="lexical", choices=["lexical", "transformers"])
    s.add_argument("--model-path")
    s.add_argument("--augment", action="store_true", help="apply CDA to the training set")
    s.add_argument("--run-name")
    s.add_argument("--output")
    s.set_defaults(func=cmd_downstream)

    s = sub.add_parser("compare", help="before/after across all benchmarks")
    s.add_argument("--before", required=True)
    s.add_argument("--after", required=True)
    s.add_argument("--output")
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("attention", help="attention heatmaps and the pronoun-attention metric")
    s.add_argument("--sentence")
    s.add_argument("--model-kind", choices=["mlm", "causal", "seq2seq", "stub"])
    s.add_argument("--model-id")
    s.add_argument("--adapter")
    s.add_argument("--layer", type=int, default=-1)
    s.add_argument("--head", type=int)
    s.add_argument("--max-examples", type=int, default=15)
    s.add_argument("--output")
    s.set_defaults(func=cmd_attention)

    s = sub.add_parser("demo", help="end-to-end CDA effect on the downstream task")
    s.add_argument("--output")
    s.set_defaults(func=cmd_demo)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:  # pragma: no cover
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
