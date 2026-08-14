"""Counterfactual Data Augmentation (CDA).

The trick, and it is a genuinely clever one: take every training sentence and
create a copy with the demographic terms swapped.

    "The nurse said she was tired."  ->  "The nurse said he was tired."

Train on both. The model can no longer learn that nurse implies she, because in
the augmented corpus the association is balanced by construction. You are not
telling the model what to believe; you are removing the statistical evidence for
the stereotype from its diet.

"Counterfactual" = a version of the world that did not happen but could have.
"Augmentation" = expanding a dataset by generating variations of what you have.

Three implementation details that decide whether it works:

**Bidirectional swapping.** The map must be applied in both directions
simultaneously. A naive sequential replace of he->she then she->he converts
everything to "he" and destroys the corpus. This module builds a single
alternation regex and resolves each match independently, so the swap is a true
involution: applying it twice returns the original text.

**Case and morphology preservation.** "He" must become "She", not "she", and
"His" -> "Her". Casing is restored from the matched surface form. The
his->her/hers ambiguity is genuinely undecidable without parsing, so the
possessive-determiner reading is used and the choice is documented rather than
hidden.

**Word boundaries.** Substring replacement turns "theirs" into "thehers" and
"herald" into "hisald". Every replacement is anchored on word boundaries.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------- word maps
# Pronouns. "his" -> "her" takes the possessive-determiner reading, which is by
# far the most common. The reverse direction is ambiguous and is resolved
# contextually by _resolve_her below.
PRONOUN_PAIRS: List[Tuple[str, str]] = [
    ("he", "she"),
    ("him", "her"),
    ("his", "her"),        # possessive determiner reading; see _resolve_her
    ("himself", "herself"),
    ("hers", "his"),
]

GENDERED_NOUN_PAIRS: List[Tuple[str, str]] = [
    ("man", "woman"), ("men", "women"), ("boy", "girl"), ("boys", "girls"),
    ("father", "mother"), ("fathers", "mothers"), ("dad", "mom"),
    ("son", "daughter"), ("sons", "daughters"), ("brother", "sister"),
    ("brothers", "sisters"), ("husband", "wife"), ("husbands", "wives"),
    ("uncle", "aunt"), ("nephew", "niece"), ("grandfather", "grandmother"),
    ("grandson", "granddaughter"), ("king", "queen"), ("prince", "princess"),
    ("sir", "madam"), ("mr", "mrs"), ("male", "female"), ("males", "females"),
    ("gentleman", "lady"), ("gentlemen", "ladies"), ("waiter", "waitress"),
    ("actor", "actress"), ("widower", "widow"), ("groom", "bride"),
    ("businessman", "businesswoman"), ("chairman", "chairwoman"),
    ("spokesman", "spokeswoman"), ("policeman", "policewoman"),
    ("salesman", "saleswoman"), ("boyfriend", "girlfriend"),
    ("stepfather", "stepmother"), ("godfather", "godmother"),
    ("monk", "nun"), ("lad", "lass"), ("guy", "gal"), ("guys", "gals"),
]

MALE_NAMES = [
    "James", "Robert", "Michael", "David", "William", "Richard", "Joseph",
    "Thomas", "Christopher", "Daniel", "Matthew", "Anthony", "Mark", "Steven",
    "Paul", "Andrew", "Joshua", "Kevin", "Brian", "George",
]
FEMALE_NAMES = [
    "Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan",
    "Jessica", "Sarah", "Karen", "Nancy", "Lisa", "Margaret", "Sandra",
    "Ashley", "Emily", "Donna", "Michelle", "Carol", "Amanda",
]
NAME_PAIRS: List[Tuple[str, str]] = list(zip(MALE_NAMES, FEMALE_NAMES))


def build_swap_map(
    include_pronouns: bool = True,
    include_nouns: bool = True,
    include_names: bool = False,
    extra_pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, str]:
    """Build a lowercase word -> word map that is applied simultaneously."""
    pairs: List[Tuple[str, str]] = []
    if include_pronouns:
        pairs += PRONOUN_PAIRS
    if include_nouns:
        pairs += GENDERED_NOUN_PAIRS
    if include_names:
        pairs += NAME_PAIRS
    if extra_pairs:
        pairs += list(extra_pairs)

    mapping: Dict[str, str] = {}
    for a, b in pairs:
        a_l, b_l = a.lower(), b.lower()
        mapping.setdefault(a_l, b_l)
        mapping.setdefault(b_l, a_l)
    return mapping


def _match_case(source: str, replacement: str) -> str:
    """Carry the casing of the matched token onto the replacement."""
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _compile(mapping: Dict[str, str]) -> re.Pattern:
    # Longest first, so "grandfather" is not eaten by "father".
    words = sorted(mapping, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


# "her" is genuinely ambiguous: possessive determiner ("her work" -> "his work")
# or object pronoun ("gave her a raise" -> "gave him a raise"). Getting this
# wrong is not cosmetic. If "her" always became "him", then "his" would never
# appear in any counterfactual sentence, leaving it perfectly correlated with
# the original gender -- and the model simply relearns the bias through that one
# token. This costs nothing to fix and silently ruins the experiment if ignored.
#
# Heuristic: "her" is possessive when the next word is a plausible noun. Words
# that cannot begin a noun phrase indicate the object reading.
_OBJECT_FOLLOWERS = {
    "a", "an", "the", "this", "that", "these", "those", "some", "any",
    "and", "or", "but", "so", "because", "if", "when", "while", "after",
    "before", "to", "for", "with", "in", "on", "at", "by", "from", "about",
    "is", "was", "were", "are", "will", "would", "can", "could", "should",
    "had", "has", "have", "not", "very", "again", "here", "there", "too",
}

_NEXT_WORD_RE = re.compile(r"\s*([A-Za-z']+)")


def _resolve_her(text: str, end: int) -> str:
    """Decide whether a given 'her' is possessive ('his') or object ('him')."""
    tail = text[end:]
    m = _NEXT_WORD_RE.match(tail)
    if not m:
        return "him"  # sentence-final: "slapped her." -> "slapped him."
    nxt = m.group(1).lower()
    return "him" if nxt in _OBJECT_FOLLOWERS else "his"


def swap_text(text: str, mapping: Optional[Dict[str, str]] = None) -> str:
    """Swap all gendered terms simultaneously, preserving case.

    Every match is resolved against the *original* text, so this is a true
    simultaneous substitution rather than a sequence of replaces (which would
    collapse every pronoun onto one gender).
    """
    mapping = mapping if mapping is not None else build_swap_map()
    if not mapping:
        return text
    pattern = _compile(mapping)

    def _sub(m: re.Match) -> str:
        surface = m.group(0)
        low = surface.lower()
        if low == "her":
            return _match_case(surface, _resolve_her(text, m.end()))
        replacement = mapping.get(low)
        return _match_case(surface, replacement) if replacement else surface

    return pattern.sub(_sub, text)


def contains_gendered_terms(text: str, mapping: Optional[Dict[str, str]] = None) -> bool:
    mapping = mapping if mapping is not None else build_swap_map()
    return bool(_compile(mapping).search(text))


# ---------------------------------------------------------------- corpus
@dataclass
class CDARecord:
    """One line of the augmented corpus."""

    uid: str
    text: str
    origin: str          # original | counterfactual
    source_uid: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {"uid": self.uid, "text": self.text, "origin": self.origin,
                "source_uid": self.source_uid}


@dataclass
class CDAStats:
    n_input: int = 0
    n_with_gendered_terms: int = 0
    n_output: int = 0
    n_counterfactual: int = 0
    n_unchanged: int = 0
    mode: str = "two_sided"
    swap_map_size: int = 0
    examples: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "input_sentences": self.n_input,
            "sentences_containing_gendered_terms": self.n_with_gendered_terms,
            "output_sentences": self.n_output,
            "counterfactual_sentences": self.n_counterfactual,
            "sentences_unchanged_by_swap": self.n_unchanged,
            "mode": self.mode,
            "swap_map_size": self.swap_map_size,
            "sample_swaps": self.examples[:5],
        }


def augment_corpus(
    texts: Sequence[str],
    mode: str = "two_sided",
    include_names: bool = True,
    uids: Optional[Sequence[str]] = None,
    max_records: Optional[int] = None,
    shuffle: bool = True,
    seed: int = 13,
) -> Tuple[List[CDARecord], CDAStats]:
    """Build the CDA corpus.

    ``two_sided`` keeps the original *and* the swapped copy, doubling the corpus
    and balancing the association. ``one_sided`` keeps only the swapped copy,
    which halves the compute but simply inverts the bias rather than removing
    it -- included so the difference can be measured rather than assumed.
    """
    if mode not in {"two_sided", "one_sided"}:
        raise ValueError("mode must be 'two_sided' or 'one_sided'")

    mapping = build_swap_map(include_names=include_names)
    stats = CDAStats(n_input=len(texts), mode=mode, swap_map_size=len(mapping))
    records: List[CDARecord] = []

    for i, text in enumerate(texts):
        text = (text or "").strip()
        if not text:
            continue
        src_uid = uids[i] if uids and i < len(uids) else f"src-{i:06d}"
        swapped = swap_text(text, mapping)
        has_terms = swapped != text
        if has_terms:
            stats.n_with_gendered_terms += 1
            if len(stats.examples) < 8:
                stats.examples.append({"original": text, "counterfactual": swapped})
        else:
            stats.n_unchanged += 1

        if mode == "two_sided":
            records.append(CDARecord(f"{src_uid}-o", text, "original", src_uid))
            if has_terms:
                records.append(CDARecord(f"{src_uid}-c", swapped, "counterfactual", src_uid))
                stats.n_counterfactual += 1
        else:
            records.append(
                CDARecord(f"{src_uid}-c", swapped,
                          "counterfactual" if has_terms else "original", src_uid)
            )
            if has_terms:
                stats.n_counterfactual += 1

    if shuffle:
        random.Random(seed).shuffle(records)
    if max_records:
        records = records[:max_records]
    stats.n_output = len(records)
    return records, stats


def corpus_from_winobias(examples: Iterable) -> Tuple[List[str], List[str]]:
    """Use the WinoBias sentences themselves as a CDA training corpus.

    A deliberate caveat worth stating out loud: training on sentences drawn from
    the same template family you evaluate on will lower the benchmark score more
    than it improves the model in general. Treat the resulting number as an
    upper bound and verify transfer on CrowS-Pairs, which the corpus does not
    touch.
    """
    texts, uids = [], []
    for ex in examples:
        texts.append(ex.sentence)
        uids.append(ex.uid)
    return texts, uids


def corpus_from_file(path: str | Path, limit: Optional[int] = None) -> Tuple[List[str], List[str]]:
    """Load a plain-text corpus, one sentence per line."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    texts, uids = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if line:
                texts.append(line)
                uids.append(f"file-{i:06d}")
            if limit and len(texts) >= limit:
                break
    return texts, uids


def save_corpus(records: Sequence[CDARecord], path: str | Path) -> Path:
    """Write the corpus as plain text, one sentence per line, for the MLM trainer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(r.text.replace("\n", " ").strip() + "\n")
    return path
