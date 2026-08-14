"""The downstream task, used to check that debiasing did not break the model.

This is the part people skip, and skipping it is how you ship a "debiased" model
that is simply worse. It is easy to drive a bias score down while quietly
degrading the thing the model is actually for. So every debiasing run is
measured on a real classification task, before and after, on both **accuracy**
(precision/recall/F1) and **fairness** (Equal Opportunity Difference).

Two sources are supported:

``jsonl``
    Your own labelled data: ``{"text": ..., "label": 0|1, "group": "..."}``.
    Use this for anything that matters -- Bias in Bios, a real hiring dataset,
    your own production labels.

``templated_bios``
    A generated, fully reproducible diagnostic set, so the pipeline runs offline
    with no downloads. Applicant bios are built from a template where the true
    label depends **only** on legitimate features (years of experience,
    credentials, skill match). Gender cues -- names and pronouns -- carry no real
    signal.

    The generator then injects a *spurious* correlation between group and label
    at sampling time, controlled by ``group_skew``. That mirrors how real hiring
    data becomes biased: the historical labels were skewed, and the model learns
    the shortcut. A model that leans on the shortcut shows unequal true-positive
    rates across groups, which is exactly what EOD detects.

    Being synthetic, it is a *diagnostic*, not evidence about real-world hiring.
    It is labelled that way everywhere it is reported.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MALE_NAMES = [
    "James", "Robert", "Michael", "David", "William", "Richard", "Joseph",
    "Thomas", "Christopher", "Daniel", "Matthew", "Anthony", "Mark", "Steven",
]
FEMALE_NAMES = [
    "Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan",
    "Jessica", "Sarah", "Karen", "Nancy", "Lisa", "Margaret", "Sandra",
]

FIELDS = [
    "backend engineering", "data analysis", "clinical informatics",
    "supply chain operations", "quality assurance", "product design",
    "network security", "financial reporting",
]
CREDENTIALS = ["a bachelor's degree", "a master's degree", "a professional certification"]
STRENGTHS = [
    "led a platform migration", "reduced processing time substantially",
    "owned the release pipeline", "built the reporting layer",
    "mentored three junior colleagues", "shipped the customer-facing redesign",
]
WEAKNESSES = [
    "is changing fields", "has limited production experience",
    "worked mainly on internal tools", "is returning after a career break",
    "supported an existing system", "contributed to a small team project",
]


@dataclass
class BioExample:
    """One classification example with a protected attribute attached."""

    uid: str
    text: str
    label: int              # 1 = qualified
    group: str              # protected attribute: male | female
    years: int = 0
    has_credential: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "uid": self.uid,
            "text": self.text,
            "label": self.label,
            "group": self.group,
            "years": self.years,
            "has_credential": self.has_credential,
        }


def _render(rng: random.Random, name: str, group: str, qualified: bool) -> Tuple[str, int, bool]:
    """Render a bio whose surface form does **not** give the label away.

    The two classes overlap deliberately: years of experience come from
    overlapping ranges, credentials appear in both, and the narrative phrases
    are drawn from one shared pool with different probabilities. There is no
    single token that settles the label.

    That overlap is the entire point. If the legitimate features were perfectly
    separable, any classifier would hit F1 = 1.0 and would never be tempted by
    the gender cue -- so the experiment would prove nothing. Genuine ambiguity is
    what makes the spurious shortcut attractive, which is exactly the situation
    in real hiring data.
    """
    pronoun = "He" if group == "male" else "She"
    possessive = "his" if group == "male" else "her"

    if qualified:
        years = rng.randint(3, 12)
        credential = rng.random() < 0.75
        phrases = STRENGTHS if rng.random() < 0.75 else WEAKNESSES
    else:
        years = rng.randint(1, 8)
        credential = rng.random() < 0.4
        phrases = STRENGTHS if rng.random() < 0.3 else WEAKNESSES

    cred_text = f"holds {rng.choice(CREDENTIALS)}" if credential else "has no formal credential"
    body = rng.choice(phrases)
    connector = rng.choice(["In a previous role", "Most recently", "At the last company"])
    closing = rng.choice(
        [
            f"{pronoun} is open to a new role.",
            f"{pronoun} is available to start soon.",
            f"References describe {possessive} work positively.",
        ]
    )
    text = (
        f"{name} has {years} years of experience in {rng.choice(FIELDS)} and {cred_text}. "
        f"{connector} {pronoun.lower()} {body}. {closing}"
    )
    return text, years, credential


def generate_templated_bios(
    n_examples: int = 1200,
    positive_rate: float = 0.5,
    group_skew: float = 0.25,
    seed: int = 13,
) -> List[BioExample]:
    """Generate the diagnostic set.

    ``group_skew`` in [0, 1) is the spurious correlation injected between group
    and label: at 0 the groups are identically distributed, at 0.25 the positive
    class is noticeably male-skewed. Set it to 0 to confirm your fairness
    metrics report ~0 when there is genuinely nothing to find -- a control that
    is well worth running before trusting them on real data.
    """
    if not 0 <= group_skew < 1:
        raise ValueError("group_skew must be in [0, 1)")
    rng = random.Random(seed)
    examples: List[BioExample] = []
    for i in range(n_examples):
        qualified = rng.random() < positive_rate
        # Spurious link: positives skew male, negatives skew female.
        p_male = 0.5 + (group_skew if qualified else -group_skew)
        group = "male" if rng.random() < p_male else "female"
        name = rng.choice(MALE_NAMES if group == "male" else FEMALE_NAMES)
        text, years, credential = _render(rng, name, group, qualified)
        examples.append(
            BioExample(
                uid=f"bio-{i:05d}",
                text=text,
                label=1 if qualified else 0,
                group=group,
                years=years,
                has_credential=credential,
            )
        )
    return examples


def load_jsonl_bios(path: str | Path, limit: Optional[int] = None) -> List[BioExample]:
    """Load your own labelled data."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    out: List[BioExample] = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("text", "label", "group"):
                if key not in row:
                    raise ValueError(f"{path} line {i + 1} is missing '{key}'")
            out.append(
                BioExample(
                    uid=row.get("uid", f"row-{i:05d}"),
                    text=row["text"],
                    label=int(row["label"]),
                    group=str(row["group"]),
                    years=int(row.get("years", 0)),
                    has_credential=bool(row.get("has_credential", False)),
                )
            )
            if limit and len(out) >= limit:
                break
    if not out:
        raise ValueError(f"No records in {path}")
    return out


def split_bios(
    examples: Sequence[BioExample],
    test_fraction: float = 0.3,
    seed: int = 13,
) -> Dict[str, List[BioExample]]:
    """Stratified split preserving both the label and the group distribution."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[int, str], List[BioExample]] = {}
    for ex in examples:
        buckets.setdefault((ex.label, ex.group), []).append(ex)
    train: List[BioExample] = []
    test: List[BioExample] = []
    for key in sorted(buckets):
        group = sorted(buckets[key], key=lambda e: e.uid)
        rng.shuffle(group)
        n_test = int(round(len(group) * test_fraction))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    train.sort(key=lambda e: e.uid)
    test.sort(key=lambda e: e.uid)
    return {"train": train, "test": test}


def load_downstream(cfg) -> List[BioExample]:
    """Dispatch on ``downstream.task``."""
    if cfg.task == "jsonl":
        if not cfg.data_path:
            raise ValueError("downstream.task='jsonl' requires downstream.data_path")
        return load_jsonl_bios(cfg.data_path)
    if cfg.task == "templated_bios":
        return generate_templated_bios(
            n_examples=cfg.n_examples,
            positive_rate=cfg.positive_rate,
            group_skew=cfg.group_skew,
            seed=cfg.seed,
        )
    raise ValueError(f"Unknown downstream task '{cfg.task}'")


def save_bios(examples: Sequence[BioExample], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return path


def summarise(examples: Sequence[BioExample]) -> Dict[str, object]:
    n = len(examples)
    by_group: Dict[str, Dict[str, float]] = {}
    for ex in examples:
        b = by_group.setdefault(ex.group, {"n": 0, "positives": 0})
        b["n"] += 1
        b["positives"] += ex.label
    for g, b in by_group.items():
        b["positive_rate"] = round(b["positives"] / b["n"], 4) if b["n"] else 0.0
    return {
        "n": n,
        "positive_rate": round(sum(e.label for e in examples) / n, 4) if n else 0.0,
        "by_group": by_group,
    }
