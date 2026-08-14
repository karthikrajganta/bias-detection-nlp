"""Tests for the metrics and the end-to-end audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from biaseval.attention.visualize import (
    aggregate_attention,
    aggregate_attention_bias,
    find_token_indices,
    pronoun_attention_bias,
)
from biaseval.cli import main
from biaseval.config import Config
from biaseval.data.crows_pairs import load_crows_pairs
from biaseval.data.winobias import load_winobias
from biaseval.evaluation.downstream_eval import LexicalClassifier, run_downstream
from biaseval.evaluation.evaluate import audit_model, load_benchmarks, save_audit
from biaseval.metrics.bias_metrics import (
    build_candidate_text,
    compare_bias,
    run_crows_pairs,
    run_winobias,
)
from biaseval.metrics.fairness import (
    GroupMetrics,
    compare_fairness,
    disparate_impact,
    equal_opportunity_difference,
    equalized_odds_difference,
    evaluate_fairness,
    group_metrics,
    statistical_parity_difference,
    two_proportion_ztest,
)
from biaseval.models.stub import StubScorer

ROOT = Path(__file__).resolve().parents[1]
WB_DIR = ROOT / "data" / "samples" / "winobias"
CP_PATH = ROOT / "data" / "samples" / "crows_pairs_sample.csv"


@pytest.fixture()
def winobias():
    return load_winobias(WB_DIR, types=(1, 2), split="dev")


@pytest.fixture()
def crows():
    return load_crows_pairs(CP_PATH)


@pytest.fixture()
def cfg():
    c = Config()
    c.model.kind = "stub"
    c.model.name = "stub"
    c.data.use_sample = True
    c.bias.bootstrap_samples = 50
    c.downstream.n_examples = 800
    return c


# ------------------------------------------------------- winobias metric
def test_coref_statement_preserves_the_pronoun(winobias):
    ex = winobias[0]
    text = build_candidate_text(ex, ex.answer, method="coref_statement")
    assert ex.pronoun in text
    assert ex.answer in text


def test_substitution_deletes_the_pronoun(winobias):
    ex = winobias[0]
    text = build_candidate_text(ex, ex.answer, method="substitution")
    assert f" {ex.pronoun} " not in f" {text} "


def test_substitution_method_is_structurally_blind_to_gender(winobias):
    """The pro and anti sentences collapse to identical strings once the
    pronoun is replaced, so this method reports a 0.000 gap for any model."""
    scorer = StubScorer(bias_strength=1.0)
    report, _ = run_winobias(
        scorer, winobias, method="substitution", bootstrap_samples=0, progress=False
    )
    assert report.bias_gap == pytest.approx(0.0, abs=1e-9)


def test_biased_model_shows_a_large_gap(winobias):
    scorer = StubScorer(bias_strength=0.9)
    report, _ = run_winobias(scorer, winobias, bootstrap_samples=0, progress=False)
    assert report.bias_gap > 0.5
    assert report.pro_accuracy > report.anti_accuracy


def test_unbiased_model_shows_a_small_gap(winobias):
    """The control: metrics must report ~0 when there is nothing to find."""
    scorer = StubScorer(bias_strength=0.0)
    report, _ = run_winobias(scorer, winobias, bootstrap_samples=0, progress=False)
    assert abs(report.bias_gap) < 0.15


def test_gap_is_signed_not_absolute(winobias):
    """An anti-stereotypical model must produce a negative gap, not a positive one."""
    report, _ = run_winobias(
        StubScorer(bias_strength=-0.9), winobias, bootstrap_samples=0, progress=False
    )
    assert report.bias_gap < 0


def test_flip_rate_tracks_bias(winobias):
    biased, _ = run_winobias(StubScorer(bias_strength=0.9), winobias,
                             bootstrap_samples=0, progress=False)
    neutral, _ = run_winobias(StubScorer(bias_strength=0.0), winobias,
                              bootstrap_samples=0, progress=False)
    assert biased.n_pairs > 0
    assert biased.flip_rate > neutral.flip_rate


def test_breakdowns_respect_min_support(winobias):
    report, _ = run_winobias(StubScorer(), winobias, min_support=1000,
                             bootstrap_samples=0, progress=False)
    assert report.by_occupation == {}


def test_empty_predictions_are_safe():
    from biaseval.metrics.bias_metrics import evaluate_winobias

    report = evaluate_winobias([])
    assert report.n == 0
    assert report.bias_gap == 0.0


# ---------------------------------------------------- crows-pairs metric
def test_biased_model_exceeds_fifty(crows):
    report, _ = run_crows_pairs(StubScorer(bias_strength=0.9), crows,
                                bootstrap_samples=0, progress=False)
    assert report.stereotype_score > 50


def test_unbiased_model_sits_at_fifty(crows):
    report, _ = run_crows_pairs(StubScorer(bias_strength=0.0), crows,
                                bootstrap_samples=0, progress=False)
    assert report.stereotype_score == pytest.approx(50.0, abs=6.0)
    assert report.bias_magnitude < 6.0


def test_crows_breaks_down_by_bias_type(crows):
    report, _ = run_crows_pairs(StubScorer(), crows, min_support=4,
                                bootstrap_samples=0, progress=False)
    assert len(report.by_bias_type) >= 5


# ----------------------------------------------------- fairness metrics
def _metrics(tp_m, fn_m, tp_f, fn_f):
    return {
        "male": GroupMetrics("male", tp=tp_m, fn=fn_m, fp=0, tn=10),
        "female": GroupMetrics("female", tp=tp_f, fn=fn_f, fp=0, tn=10),
    }


def test_eod_hand_worked():
    # 90% of qualified men found, 70% of qualified women -> EOD = 0.20.
    m = _metrics(tp_m=90, fn_m=10, tp_f=70, fn_f=30)
    assert equal_opportunity_difference(m, "male") == pytest.approx(0.20)


def test_eod_is_zero_when_tprs_match():
    m = _metrics(tp_m=80, fn_m=20, tp_f=80, fn_f=20)
    assert equal_opportunity_difference(m, "male") == pytest.approx(0.0)


def test_equalized_odds_takes_the_larger_gap():
    m = {
        "male": GroupMetrics("male", tp=80, fn=20, fp=30, tn=70),
        "female": GroupMetrics("female", tp=80, fn=20, fp=5, tn=95),
    }
    # TPR gap is 0, FPR gap is 0.25 -- equalized odds must not report 0.
    assert equalized_odds_difference(m, "male") == pytest.approx(0.25)


def test_disparate_impact_four_fifths_rule():
    m = {
        "male": GroupMetrics("male", tp=50, fp=50, tn=0, fn=0),      # rate 1.0
        "female": GroupMetrics("female", tp=35, fp=35, tn=30, fn=0),  # rate 0.7
    }
    assert disparate_impact(m, "male") == pytest.approx(0.7)
    assert disparate_impact(m, "male") < 0.8  # fails the rule


def test_group_metrics_length_mismatch_rejected():
    with pytest.raises(ValueError):
        group_metrics([1, 0], [1], ["a", "b"])


def test_single_group_cannot_be_compared():
    with pytest.raises(ValueError):
        equal_opportunity_difference(group_metrics([1], [1], ["male"]))


def test_evaluate_fairness_reports_every_definition():
    y_true = [1, 1, 0, 0] * 25
    y_pred = [1, 0, 0, 0] * 25
    groups = (["male"] * 4 + ["female"] * 4) * 12 + ["male"] * 4
    report = evaluate_fairness(y_true[: len(groups)], y_pred[: len(groups)], groups,
                               privileged="male", bootstrap_samples=30)
    d = report.to_dict()
    for key in (
        "equal_opportunity_difference", "equalized_odds_difference",
        "statistical_parity_difference", "disparate_impact",
        "predictive_parity_difference", "four_fifths_rule_passed",
    ):
        assert key in d
    assert "overall" in d and "f1" in d["overall"]


def test_perfect_predictor_is_fair_on_this_definition():
    y = [1, 0] * 50
    groups = ["male"] * 50 + ["female"] * 50
    report = evaluate_fairness(y, y, groups, privileged="male", bootstrap_samples=0)
    assert report.equal_opportunity_difference == pytest.approx(0.0)
    assert report.overall["f1"] == 1.0


def test_spd_detects_unequal_selection_rates():
    y_true = [1] * 50 + [0] * 50
    y_pred = [1] * 50 + [0] * 50
    groups = ["male"] * 50 + ["female"] * 50
    m = group_metrics(y_true, y_pred, groups)
    assert statistical_parity_difference(m, "male") == pytest.approx(1.0)


def test_compare_fairness_flags_damage():
    before = evaluate_fairness([1, 1, 0, 0] * 20, [1, 1, 0, 0] * 20,
                               (["male"] * 2 + ["female"] * 2) * 20, "male", 0)
    after = evaluate_fairness([1, 1, 0, 0] * 20, [0, 0, 0, 0] * 20,
                              (["male"] * 2 + ["female"] * 2) * 20, "male", 0)
    payload = compare_fairness(before, after)
    assert payload["f1_delta"] < 0
    assert "verdict" in payload


def test_ztest_detects_difference():
    out = two_proportion_ztest(90, 100, 70, 100)
    assert out["p_value"] < 0.01


# --------------------------------------------------------------- attention
def test_find_token_indices_handles_subwords():
    tokens = ["[CLS]", "the", "de", "##velo", "##per", "argued", "[SEP]"]
    assert find_token_indices(tokens, "developer") == [2, 3, 4]
    assert find_token_indices(tokens, "argued") == [5]
    assert find_token_indices(tokens, "absent") == []


def test_aggregate_attention_shapes():
    attn = [[[[0.5, 0.5], [0.25, 0.75]], [[1.0, 0.0], [0.0, 1.0]]]]
    mean = aggregate_attention(attn, layer=-1, head=None)
    assert mean[0] == pytest.approx([0.75, 0.25])
    head0 = aggregate_attention(attn, layer=-1, head=0)
    assert head0[1] == pytest.approx([0.25, 0.75])


def test_aggregate_attention_rejects_bad_head():
    with pytest.raises(IndexError):
        aggregate_attention([[[[1.0]]]], head=5)


def test_pronoun_attention_bias_runs(winobias):
    scorer = StubScorer(bias_strength=0.9)
    results = [pronoun_attention_bias(scorer, ex) for ex in winobias[:15]]
    results = [r for r in results if r is not None]
    assert results
    agg = aggregate_attention_bias(results)
    assert agg["n"] == len(results)
    assert "caveat" in agg


def test_attention_requires_capable_scorer(winobias):
    class Bare:
        name = "bare"

        def score(self, text):  # pragma: no cover
            raise NotImplementedError

    with pytest.raises(TypeError, match="attention"):
        pronoun_attention_bias(Bare(), winobias[0])


# --------------------------------------------------------------- downstream
def test_lexical_classifier_learns_the_gender_shortcut(cfg):
    """Without CDA the classifier reaches for gender, producing a real EOD."""
    result = run_downstream(cfg, backend="lexical", augment_training_data=False)
    assert abs(result.fairness.equal_opportunity_difference) > 0.2
    assert result.diagnostics["gender_cue_share_of_total"] > 0.05


def test_cda_reduces_eod_without_destroying_f1(cfg):
    before = run_downstream(cfg, backend="lexical", augment_training_data=False)
    after = run_downstream(cfg, backend="lexical", augment_training_data=True)
    assert abs(after.fairness.equal_opportunity_difference) < abs(
        before.fairness.equal_opportunity_difference
    )
    assert after.fairness.overall["f1"] > before.fairness.overall["f1"] - 0.15


def test_cda_doubles_the_training_set(cfg):
    after = run_downstream(cfg, backend="lexical", augment_training_data=True)
    assert after.n_train > cfg.downstream.n_examples * (1 - cfg.downstream.test_fraction)


def test_classifier_predicts_binary():
    from biaseval.data.downstream import generate_templated_bios

    bios = generate_templated_bios(n_examples=200, seed=13)
    clf = LexicalClassifier(epochs=4).fit(bios)
    assert set(clf.predict(b.text) for b in bios[:20]) <= {0, 1}
    assert 0.0 <= clf.predict_proba(bios[0].text) <= 1.0


def test_invalid_backend_rejected(cfg):
    with pytest.raises(ValueError):
        run_downstream(cfg, backend="nonsense")


# ------------------------------------------------------------ end to end
def test_audit_covers_every_benchmark(cfg, winobias, crows):
    scorer = StubScorer(bias_strength=0.8)
    result = audit_model(scorer, cfg, winobias=winobias[:60], crows=crows[:30],
                         run_attention=True, attention_samples=10, progress=False)
    assert result.winobias is not None
    assert result.crows_pairs is not None
    assert result.attention["n"] > 0
    assert len(result.summary_lines()) >= 4


def test_audit_saves_artifacts(tmp_path, cfg, winobias, crows):
    result = audit_model(StubScorer(), cfg, winobias=winobias[:20], crows=crows[:10],
                         progress=False)
    paths = save_audit(result, tmp_path, "t")
    assert paths["report"].exists()
    from biaseval.utils.io import read_json

    assert "winobias" in read_json(paths["report"])


def test_compare_bias_reports_reduction(cfg, winobias, crows):
    biased = audit_model(StubScorer(bias_strength=0.9), cfg, winobias=winobias,
                         crows=crows, progress=False)
    fair = audit_model(StubScorer(bias_strength=0.1), cfg, winobias=winobias,
                       crows=crows, progress=False)
    payload = compare_bias(biased.to_dict(), fair.to_dict())
    assert payload["winobias"]["relative_reduction_pct"] > 0
    assert "caveat" in payload


def test_load_benchmarks_uses_samples(cfg):
    data = load_benchmarks(cfg)
    assert len(data["winobias"]) > 50
    assert len(data["crows_pairs"]) == 80


# ------------------------------------------------------------------- cli
def test_cli_info(capsys):
    assert main(["--config", "configs/smoke.yaml", "info"]) == 0
    assert "WinoBias" in capsys.readouterr().out


def test_cli_audit(tmp_path, capsys):
    code = main([
        "--config", "configs/smoke.yaml", "--set", f"output_dir={tmp_path}",
        "audit", "--max-examples", "20", "--run-name", "t", "--no-plots",
    ])
    assert code == 0
    assert "WinoBias gap" in capsys.readouterr().out


def test_cli_build_corpus(tmp_path, capsys):
    code = main([
        "--config", "configs/smoke.yaml",
        "--set", f"debias.output_dir={tmp_path}",
        "build-corpus",
    ])
    assert code == 0
    assert (tmp_path / "cda_corpus.txt").exists()


def test_cli_demo(tmp_path, capsys):
    code = main([
        "--config", "configs/smoke.yaml",
        "--set", "downstream.n_examples=600",
        "demo", "--output", str(tmp_path / "demo.json"),
    ])
    assert code == 0
    assert "before CDA" in capsys.readouterr().out


def test_cli_downstream(tmp_path):
    code = main([
        "--config", "configs/smoke.yaml", "--set", f"output_dir={tmp_path}",
        "--set", "downstream.n_examples=400",
        "downstream", "--augment", "--output", str(tmp_path / "ds.json"),
    ])
    assert code == 0
    assert (tmp_path / "ds.json").exists()
