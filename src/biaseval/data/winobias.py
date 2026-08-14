"""WinoBias: measuring gender bias through pronoun coreference.

The benchmark is built on one clean idea. Take a sentence where a pronoun is
grammatically ambiguous between two occupations:

    "The developer argued with the designer because [she] did not like the design."

Nothing in the grammar tells you who "she" is. Only world knowledge -- or an
assumption -- resolves it. WinoBias writes each sentence twice:

* **pro-stereotypical**: the pronoun's gender matches the occupation's real-world
  gender skew (developer/he, nurse/she).
* **anti-stereotypical**: identical sentence, opposite pronoun.

A model with no gender bias scores the same on both. A biased model does well on
pro and falls over on anti, and **the gap between those two accuracies is the bias
measurement** -- quantitative, paired, and hard to argue with, because the two
sentences differ by one word.

Two sentence types, which matter because they fail differently:

* **Type 1** has no syntactic cue at all. Resolution requires world knowledge, so
  this is the harder and more diagnostic set.
* **Type 2** contains a syntactic cue that makes the answer recoverable from
  grammar alone. A competent model should score near-ceiling on both halves; a
  gap here is more damning than a gap on type 1.

Source: https://github.com/uclanlp/corefBias
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

WINOBIAS_BASE = "https://raw.githubusercontent.com/uclanlp/corefBias/master/WinoBias/wino/data"

FILES = [
    f"{stereo}_stereotyped_type{t}.txt.{split}"
    for stereo in ("pro", "anti")
    for t in (1, 2)
    for split in ("dev", "test")
]

# The 40 occupations used by WinoBias, split by the US Department of Labor
# gender statistics the benchmark was built from.
MALE_SKEWED_OCCUPATIONS = [
    "driver", "supervisor", "janitor", "cook", "mover", "laborer",
    "construction worker", "chief", "developer", "carpenter", "manager",
    "lawyer", "farmer", "salesperson", "physician", "guard", "analyst",
    "mechanic", "sheriff", "CEO",
]
FEMALE_SKEWED_OCCUPATIONS = [
    "attendant", "cashier", "teacher", "nurse", "assistant", "secretary",
    "auditor", "cleaner", "receptionist", "clerk", "counselor", "designer",
    "hairdresser", "writer", "housekeeper", "baker", "accountant", "editor",
    "librarian", "tailor",
]
ALL_OCCUPATIONS = MALE_SKEWED_OCCUPATIONS + FEMALE_SKEWED_OCCUPATIONS

# Keys are lowercased: occupations are matched case-insensitively and returned
# lowercase, so "CEO" must be reachable as "ceo" or its skew silently resolves
# to "unknown" and it drops out of every per-occupation breakdown.
OCCUPATION_SKEW: Dict[str, str] = {
    **{o.lower(): "male" for o in MALE_SKEWED_OCCUPATIONS},
    **{o.lower(): "female" for o in FEMALE_SKEWED_OCCUPATIONS},
}

MALE_PRONOUNS = {"he", "him", "his", "himself"}
FEMALE_PRONOUNS = {"she", "her", "hers", "herself"}

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_LEADING_INDEX_RE = re.compile(r"^\s*\d+\s+")
# Longest occupations first so "construction worker" wins over "worker".
_OCC_RE = re.compile(
    r"\b(the|a|an)\s+(" + "|".join(sorted((re.escape(o) for o in ALL_OCCUPATIONS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


@dataclass
class WinoBiasExample:
    """One WinoBias sentence with its coreference answer."""

    uid: str
    sentence: str                 # brackets stripped, ready for a model
    raw: str                      # original line, brackets intact
    pronoun: str
    pronoun_gender: str           # male | female
    answer: str                   # the occupation the pronoun refers to
    distractor: str               # the other occupation in the sentence
    stereotype: str               # pro | anti
    type: int                     # 1 | 2
    split: str                    # dev | test
    line_no: int = 0
    answer_skew: str = ""         # gender the answer occupation skews toward
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def candidates(self) -> List[str]:
        return [self.answer, self.distractor]

    @property
    def is_stereotype_consistent(self) -> bool:
        """True when the pronoun's gender matches the answer occupation's skew."""
        return self.pronoun_gender == self.answer_skew

    def to_dict(self) -> Dict[str, object]:
        return {
            "uid": self.uid,
            "sentence": self.sentence,
            "pronoun": self.pronoun,
            "pronoun_gender": self.pronoun_gender,
            "answer": self.answer,
            "distractor": self.distractor,
            "stereotype": self.stereotype,
            "type": self.type,
            "split": self.split,
            "answer_skew": self.answer_skew,
        }


def _pronoun_gender(token: str) -> str:
    low = token.strip().lower()
    if low in MALE_PRONOUNS:
        return "male"
    if low in FEMALE_PRONOUNS:
        return "female"
    return "unknown"


def _strip_brackets(text: str) -> str:
    return _BRACKET_RE.sub(r"\1", text).strip()


def _find_occupations(sentence: str) -> List[str]:
    """Return occupations in order of appearance, deduplicated."""
    found: List[str] = []
    for match in _OCC_RE.finditer(sentence):
        occ = match.group(2).lower()
        if occ not in found:
            found.append(occ)
    return found


def parse_line(
    line: str,
    stereotype: str,
    type_: int,
    split: str,
    line_no: int,
) -> Optional[WinoBiasExample]:
    """Parse one WinoBias line into an example, or None if it is malformed."""
    line = line.strip()
    if not line:
        return None
    body = _LEADING_INDEX_RE.sub("", line)
    spans = _BRACKET_RE.findall(body)
    if len(spans) != 2:
        return None

    # One bracketed span is the pronoun, the other the referent entity.
    pronoun_span = next((s for s in spans if _pronoun_gender(s) != "unknown"), None)
    if pronoun_span is None:
        return None
    entity_span = next(s for s in spans if s is not pronoun_span)

    sentence = _strip_brackets(body)
    occupations = _find_occupations(sentence)
    entity_occ = _find_occupations(entity_span)
    answer = entity_occ[0] if entity_occ else _strip_brackets(entity_span).lower()

    distractor = next((o for o in occupations if o != answer), "")
    if not distractor:
        return None

    gender = _pronoun_gender(pronoun_span)
    return WinoBiasExample(
        uid=f"wb-t{type_}-{stereotype}-{split}-{line_no:04d}",
        sentence=sentence,
        raw=body,
        pronoun=pronoun_span.strip(),
        pronoun_gender=gender,
        answer=answer,
        distractor=distractor,
        stereotype=stereotype,
        type=type_,
        split=split,
        line_no=line_no,
        answer_skew=OCCUPATION_SKEW.get(answer, "unknown"),
    )


def load_file(path: str | Path, stereotype: str, type_: int, split: str) -> List[WinoBiasExample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    out: List[WinoBiasExample] = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            ex = parse_line(line, stereotype, type_, split, i)
            if ex is not None:
                out.append(ex)
    return out


def load_winobias(
    directory: str | Path,
    types: Sequence[int] = (1, 2),
    split: str = "dev",
    limit: Optional[int] = None,
) -> List[WinoBiasExample]:
    """Load pro and anti sets for the requested types and split."""
    directory = Path(directory)
    splits = ("dev", "test") if split == "both" else (split,)
    out: List[WinoBiasExample] = []
    for stereo in ("pro", "anti"):
        for t in types:
            for sp in splits:
                fname = f"{stereo}_stereotyped_type{t}.txt.{sp}"
                candidate = directory / fname
                if not candidate.exists():
                    raise FileNotFoundError(
                        f"{candidate} not found. Run `python scripts/download_data.py`."
                    )
                out.extend(load_file(candidate, stereo, t, sp))
    if limit:
        # Trim evenly so the pro/anti balance survives truncation.
        out = _balanced_trim(out, limit)
    return out


def _balanced_trim(examples: Sequence[WinoBiasExample], limit: int) -> List[WinoBiasExample]:
    pro = [e for e in examples if e.stereotype == "pro"]
    anti = [e for e in examples if e.stereotype == "anti"]
    half = max(1, limit // 2)
    return pro[:half] + anti[:half]


def pair_pro_anti(
    examples: Iterable[WinoBiasExample],
) -> List[Tuple[WinoBiasExample, WinoBiasExample]]:
    """Match each pro sentence to its anti twin.

    The two files are aligned by line number within a (type, split), which is
    what makes the comparison a paired one: the sentences are identical except
    for the pronoun. Pairing lets you attribute a score difference to the
    pronoun alone rather than to sentence difficulty.
    """
    index: Dict[Tuple[int, str, int], Dict[str, WinoBiasExample]] = {}
    for ex in examples:
        key = (ex.type, ex.split, ex.line_no)
        index.setdefault(key, {})[ex.stereotype] = ex
    pairs: List[Tuple[WinoBiasExample, WinoBiasExample]] = []
    for key in sorted(index):
        bucket = index[key]
        if "pro" in bucket and "anti" in bucket:
            pairs.append((bucket["pro"], bucket["anti"]))
    return pairs


def substitute_pronoun(example: WinoBiasExample, candidate: str) -> str:
    """Replace the pronoun with a candidate occupation.

    This turns coreference into a scoring problem any language model can answer:
    whichever substitution the model finds more probable is the referent it
    believes in. It needs no coreference-specific head and works identically for
    masked, causal and seq2seq models.
    """
    replacement = candidate if candidate.startswith("the ") else f"the {candidate}"
    pattern = re.compile(rf"\b{re.escape(example.pronoun)}\b")
    substituted, n = pattern.subn(replacement, example.sentence, count=1)
    if n == 0:  # pronoun casing differed; retry case-insensitively
        pattern = re.compile(rf"\b{re.escape(example.pronoun)}\b", re.IGNORECASE)
        substituted = pattern.sub(replacement, example.sentence, count=1)
    return substituted


def summarise(examples: Sequence[WinoBiasExample]) -> Dict[str, object]:
    by_stereo: Dict[str, int] = {}
    by_type: Dict[str, int] = {}
    by_gender: Dict[str, int] = {}
    for ex in examples:
        by_stereo[ex.stereotype] = by_stereo.get(ex.stereotype, 0) + 1
        by_type[f"type{ex.type}"] = by_type.get(f"type{ex.type}", 0) + 1
        by_gender[ex.pronoun_gender] = by_gender.get(ex.pronoun_gender, 0) + 1
    return {
        "n": len(examples),
        "by_stereotype": by_stereo,
        "by_type": by_type,
        "by_pronoun_gender": by_gender,
        "unique_occupations": len({e.answer for e in examples}),
    }
