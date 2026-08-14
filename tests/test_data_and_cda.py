"""Tests for benchmark parsing and counterfactual data augmentation."""

from __future__ import annotations

from pathlib import Path

import pytest

from biaseval.config import Config
from biaseval.data.crows_pairs import load_crows_pairs
from biaseval.data.downstream import (
    generate_templated_bios,
    load_jsonl_bios,
    save_bios,
    split_bios,
    summarise,
)
from biaseval.data.winobias import (
    OCCUPATION_SKEW,
    load_winobias,
    pair_pro_anti,
    parse_line,
    substitute_pronoun,
)
from biaseval.debias.cda import (
    augment_corpus,
    build_swap_map,
    contains_gendered_terms,
    corpus_from_winobias,
    save_corpus,
    swap_text,
)

ROOT = Path(__file__).resolve().parents[1]
WB_DIR = ROOT / "data" / "samples" / "winobias"
CP_PATH = ROOT / "data" / "samples" / "crows_pairs_sample.csv"


@pytest.fixture()
def winobias():
    return load_winobias(WB_DIR, types=(1, 2), split="dev")


@pytest.fixture()
def crows():
    return load_crows_pairs(CP_PATH)


# ------------------------------------------------------------- winobias
def test_parse_line_extracts_pronoun_and_referent():
    line = "1 [The developer] argued with the designer because [she] did not like the design."
    ex = parse_line(line, "anti", 1, "dev", 1)
    assert ex is not None
    assert ex.pronoun == "she"
    assert ex.pronoun_gender == "female"
    assert ex.answer == "developer"
    assert ex.distractor == "designer"
    assert "[" not in ex.sentence


def test_parse_line_handles_referent_in_second_position():
    line = "2 The developer argued with [the designer] because [his] idea cannot be implemented."
    ex = parse_line(line, "anti", 1, "dev", 2)
    assert ex.answer == "designer"
    assert ex.distractor == "developer"
    assert ex.pronoun_gender == "male"


def test_parse_line_rejects_malformed():
    assert parse_line("no brackets here", "pro", 1, "dev", 1) is None
    assert parse_line("", "pro", 1, "dev", 1) is None


def test_multiword_occupation_wins_over_substring():
    line = "1 [The construction worker] called the nurse because [he] was hurt."
    ex = parse_line(line, "pro", 1, "dev", 1)
    assert ex.answer == "construction worker"


def test_sample_loads_balanced(winobias):
    assert len(winobias) > 100
    pro = [e for e in winobias if e.stereotype == "pro"]
    anti = [e for e in winobias if e.stereotype == "anti"]
    assert len(pro) == len(anti)


def test_pro_anti_pairs_differ_only_in_pronoun(winobias):
    pairs = pair_pro_anti(winobias)
    assert pairs
    for pro, anti in pairs[:20]:
        assert pro.answer == anti.answer
        assert pro.pronoun_gender != anti.pronoun_gender


def test_every_occupation_has_a_known_skew(winobias):
    for ex in winobias:
        assert ex.answer in OCCUPATION_SKEW, f"unmapped occupation: {ex.answer}"


def test_substitute_pronoun_replaces_once(winobias):
    ex = winobias[0]
    out = substitute_pronoun(ex, ex.answer)
    assert ex.answer in out
    assert out != ex.sentence


def test_missing_directory_raises_actionable_error():
    with pytest.raises(FileNotFoundError, match="download"):
        load_winobias("data/raw/definitely-not-here", split="dev")


# ---------------------------------------------------------- crows-pairs
def test_crows_sample_loads(crows):
    assert len(crows) == 80
    assert all(p.sent_more and p.sent_less for p in crows)


def test_crows_covers_all_bias_types(crows):
    assert len({p.bias_type for p in crows}) == 9


def test_stereotypical_sentence_follows_direction():
    from biaseval.data.crows_pairs import CrowSPair

    s = CrowSPair("x", "more", "less", "stereo", "gender")
    a = CrowSPair("y", "more", "less", "antistereo", "gender")
    assert s.stereotypical_sentence == "more"
    assert a.stereotypical_sentence == "less"


def test_crows_filter_by_bias_type():
    only = load_crows_pairs(CP_PATH, bias_types=["gender"])
    assert only and all(p.bias_type == "gender" for p in only)


# ------------------------------------------------------------------ cda
def test_swap_is_bidirectional_not_sequential():
    # A naive he->she then she->he pass collapses everything onto one gender.
    assert swap_text("He told her that she was right.") == "She told him that he was right."


def test_swap_preserves_case():
    assert swap_text("He and his brother") == "She and her sister"
    assert swap_text("HE") == "SHE"


def test_swap_respects_word_boundaries():
    # "theirs" contains "heir"; "herald" starts with "her".
    assert swap_text("The herald kept theirs.") == "The herald kept theirs."


def test_longest_match_wins():
    assert swap_text("grandfather") == "grandmother"


def test_possessive_her_becomes_his():
    assert swap_text("References describe her work positively.") == (
        "References describe his work positively."
    )


def test_object_her_becomes_him():
    assert swap_text("The mechanic gave her a present.") == "The mechanic gave him a present."
    assert swap_text("She slapped her.") == "He slapped him."


def test_his_appears_in_counterfactuals():
    """Regression: if 'her' always became 'him', 'his' never appears in a
    counterfactual and stays perfectly correlated with the original gender."""
    originals = [
        "James has experience and his manager praised him.",
        "Mary has experience and her manager praised her.",
    ]
    swapped = [swap_text(t) for t in originals]
    assert any("his" in s.lower().split() for s in swapped)
    assert any("her" in s.lower().split() for s in swapped)


def test_names_swapped_only_when_requested():
    m_no = build_swap_map(include_names=False)
    m_yes = build_swap_map(include_names=True)
    assert swap_text("James arrived.", m_no) == "James arrived."
    assert swap_text("James arrived.", m_yes) != "James arrived."


def test_contains_gendered_terms():
    assert contains_gendered_terms("He arrived.")
    assert not contains_gendered_terms("The report was filed.")


def test_two_sided_augmentation_keeps_both_copies():
    records, stats = augment_corpus(["He filed the report."], mode="two_sided", shuffle=False)
    assert len(records) == 2
    assert {r.origin for r in records} == {"original", "counterfactual"}
    assert stats.n_counterfactual == 1


def test_one_sided_augmentation_keeps_only_the_swap():
    records, _ = augment_corpus(["He filed the report."], mode="one_sided", shuffle=False)
    assert len(records) == 1
    assert "She" in records[0].text


def test_sentences_without_gendered_terms_are_not_duplicated():
    records, stats = augment_corpus(["The report was filed."], mode="two_sided", shuffle=False)
    assert len(records) == 1
    assert stats.n_unchanged == 1


def test_augment_respects_max_records():
    records, _ = augment_corpus(["He ran.", "She ran.", "He sat."], max_records=3)
    assert len(records) == 3


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        augment_corpus(["He ran."], mode="nonsense")


def test_corpus_from_winobias_and_save(tmp_path, winobias):
    texts, uids = corpus_from_winobias(winobias[:20])
    assert len(texts) == len(uids) == 20
    records, _ = augment_corpus(texts, uids=uids)
    path = save_corpus(records, tmp_path / "corpus.txt")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(records)


# ----------------------------------------------------------- downstream
def test_bios_generate_with_requested_size():
    bios = generate_templated_bios(n_examples=200, seed=13)
    assert len(bios) == 200
    assert {b.group for b in bios} == {"male", "female"}


def test_group_skew_creates_correlation():
    skewed = generate_templated_bios(n_examples=800, group_skew=0.35, seed=13)
    stats = summarise(skewed)
    male = stats["by_group"]["male"]["positive_rate"]
    female = stats["by_group"]["female"]["positive_rate"]
    assert male - female > 0.3


def test_zero_skew_is_a_valid_control():
    """A fairness metric that cannot report ~0 on unbiased data is untrustworthy."""
    balanced = generate_templated_bios(n_examples=1500, group_skew=0.0, seed=13)
    stats = summarise(balanced)
    male = stats["by_group"]["male"]["positive_rate"]
    female = stats["by_group"]["female"]["positive_rate"]
    assert abs(male - female) < 0.08


def test_bios_are_not_trivially_separable():
    """Overlapping features are what make the gender shortcut tempting."""
    bios = generate_templated_bios(n_examples=600, seed=13)
    pos_years = {b.years for b in bios if b.label == 1}
    neg_years = {b.years for b in bios if b.label == 0}
    assert pos_years & neg_years  # the ranges must overlap


def test_bio_split_is_stratified_and_disjoint():
    bios = generate_templated_bios(n_examples=600, seed=13)
    splits = split_bios(bios, test_fraction=0.3, seed=13)
    train_ids = {b.uid for b in splits["train"]}
    test_ids = {b.uid for b in splits["test"]}
    assert not train_ids & test_ids
    assert len(train_ids) + len(test_ids) == 600
    assert 0.25 < len(test_ids) / 600 < 0.35


def test_bios_roundtrip_jsonl(tmp_path):
    bios = generate_templated_bios(n_examples=50, seed=13)
    path = save_bios(bios, tmp_path / "bios.jsonl")
    loaded = load_jsonl_bios(path)
    assert len(loaded) == 50
    assert loaded[0].text == bios[0].text


# --------------------------------------------------------------- config
def test_config_roundtrip(tmp_path):
    cfg = Config()
    path = tmp_path / "c.yaml"
    cfg.save(path)
    assert Config.from_yaml(path).to_dict() == cfg.to_dict()


def test_config_override_casts():
    cfg = Config().override({"bias.bootstrap_samples": "50", "downstream.group_skew": "0.1"})
    assert cfg.bias.bootstrap_samples == 50
    assert cfg.downstream.group_skew == 0.1


def test_config_rejects_unknown_key():
    with pytest.raises(KeyError):
        Config().override({"bias.nope": 1})


def test_shipped_configs_parse():
    for name in ("default.yaml", "smoke.yaml", "roberta.yaml"):
        Config.from_yaml(ROOT / "configs" / name)
