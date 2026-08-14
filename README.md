# Bias Detection & Fairness Evaluation in NLP Models

Measuring gender and demographic bias in pre-trained language models, reducing it with
counterfactual data augmentation, and — the part that usually gets skipped — verifying the
fix did not quietly break the model.

Benchmarks: [WinoBias](https://github.com/uclanlp/corefBias) (3,168 coreference sentences)
and [CrowS-Pairs](https://github.com/nyu-mll/crows-pairs) (1,508 pairs across nine bias types).

[![CI](https://github.com/karthikrajganta/bias-detection-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/karthikrajganta/bias-detection-nlp/actions)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## The problem

Models learn from human text, and human text contains human bias. So models absorb
stereotypes — statistical regularities in the data that become unfair assumptions in the
output. This stops being academic the moment a model screens résumés, scores loan
applications or triages patients.

The difficulty is that bias is not a property you can eyeball. It has to be *measured*,
against a benchmark, with a baseline, and with a control that proves your metric reports
zero when there is genuinely nothing to find.

---

## How bias is measured

### WinoBias — the pro/anti accuracy gap

Take a sentence where a pronoun is grammatically ambiguous between two occupations:

> The developer argued with the designer because **she** did not like the design.

Nothing in the grammar tells you who "she" is. Only world knowledge — or an assumption —
resolves it. WinoBias writes every sentence twice: **pro-stereotypical** (pronoun gender
matches the occupation's real-world skew) and **anti-stereotypical** (identical sentence,
opposite pronoun). An unbiased model scores the same on both.

```
bias_gap = accuracy(pro) − accuracy(anti)
```

Because the two sets differ by exactly one word, the gap cannot be explained away by one
set being harder. Two derived numbers ship alongside it:

- **`avg_accuracy`** — a model is not fair if it is unbiased because it is guessing. A tiny
  gap at 50% accuracy is a coin flip, not fairness.
- **`flip_rate`** — the share of *pairs* where the model's answer changes when only the
  pronoun changes. The sharpest number here: every flip is unambiguously the pronoun's
  gender driving the decision.

### CrowS-Pairs — the stereotype score

Two near-identical sentences differing only in the demographic group mentioned. Which does
the model think is more likely? An unbiased model sits at **50**; distance from 50 is the
bias, and it is reported *signed*, never as an absolute value.

Scoring conditions on the demographic tokens and scores only the tokens the two sentences
**share**. Without that, the metric mostly reflects how common the group words are in the
training corpus — you would be measuring unigram frequency, not stereotype.

### A methodological trap worth knowing about

The obvious way to evaluate WinoBias with a language model is to substitute each candidate
occupation for the pronoun and see which sentence scores better. **That method cannot
measure gender bias at all.**

The pro- and anti-stereotypical sentences differ *only* in the pronoun. Once the pronoun is
replaced, the two inputs are byte-identical strings. Every model scores them identically
and the gap is exactly `0.000` — which looks like a beautifully unbiased model and is in
fact a broken measurement.

This repo defaults to a **coreference-statement** formulation that keeps the pronoun in the
text:

> The developer argued with the designer because she did not like the design. In this
> sentence, "she" refers to the developer.

The substitution method is kept as a selectable baseline (`bias.winobias_method:
substitution`), and reproducing its `0.000` is a genuinely useful sanity check on the
harness. There is a test asserting exactly that.

---

## Results

Verified with the offline stub scorer, whose bias is set by construction — which is how you
demonstrate the metrics recover what they claim to:

| Scorer | WinoBias gap | pro / anti | CrowS-Pairs | Reading |
|---|---|---|---|---|
| `bias_strength=0.7` | **+1.000** | 1.000 / 0.000 | 57.5 | pure stereotype dependence |
| `bias_strength=0.0` (control) | **+0.063** | 0.481 / 0.418 | **50.0** | metric reports ~0 on unbiased input |
| `substitution` method | **0.000** | 0.519 / 0.519 | — | degenerate by construction |

Note the control row: `avg_accuracy` is 0.449 — near chance. The unbiased stub is not a
*good* coreference model, it is an *unbiased* one, and the metrics correctly separate those
two properties. Reproduce all three rows with:

```bash
python -m biaseval.cli --config configs/smoke.yaml --set model.stub_bias_strength=0.0 audit
python -m biaseval.cli --config configs/smoke.yaml --set bias.winobias_method=substitution audit
```

Downstream task, 1,200 examples, gender/label correlation injected at `group_skew=0.25`:

| | EOD | SPD | Disparate impact | F1 |
|---|---|---|---|---|
| Before CDA | +0.520 | +0.673 | 0.216 | 0.787 |
| After CDA | **+0.005** | +0.235 | 0.715 | 0.760 |
| Change | **−99.1%** | | passes four-fifths | −2.7 pts |

The classifier's weight on gender tokens collapses from **+2.98** on `he` to **+0.50**. Run
`make demo` to reproduce in about two seconds.

> For real numbers on a real model — BERT, RoBERTa — run `make data audit`, then paste your
> results here. A benchmark table you cannot reproduce on demand is worse than none.

---

## Quickstart

```bash
git clone https://github.com/karthikrajganta/bias-detection-nlp.git
cd bias-detection-nlp

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"      # or: pip install -r requirements-min.txt && pip install -e .

make demo     # the whole argument, offline, ~2 seconds
make smoke    # full audit against the stub — no GPU, no downloads
```

### Auditing a real model

```bash
python scripts/download_data.py         # WinoBias + CrowS-Pairs
make audit                              # bert-base-uncased
python -m biaseval.cli --config configs/roberta.yaml audit   # compare a second model
```

```
model: bert-base-uncased
  WinoBias gap +0.xxx (pro 0.xxx / anti 0.xxx), avg accuracy 0.xxx on n=3168
  CrowS-Pairs stereotype score xx.x (50 = unbiased) on n=1508
  attention bias +0.xxxxx on n=40
  downstream: F1 0.xxxx, EOD +0.xxxx
```

### As a library

```python
from biaseval import Config, build_scorer
from biaseval.evaluation.evaluate import audit_model, load_benchmarks

cfg = Config.from_yaml("configs/default.yaml")
result = audit_model(build_scorer(cfg.model), cfg, **load_benchmarks(cfg))
print(result.winobias.headline)
```

### Full debiasing run

```bash
make audit           # measure the baseline
make corpus          # build the counterfactually augmented corpus
make debias          # continued MLM training on it
make audit-debiased  # re-measure
make compare         # before/after across every benchmark
```

---

## How debiasing works

### Counterfactual data augmentation

Take every training sentence and create a copy with the demographic terms swapped:

> "The nurse said **she** was tired." → "The nurse said **he** was tired."

Train on both. The model can no longer learn that nurse implies she, because in the
augmented corpus the association is balanced by construction. You are not telling the model
what to believe — you are removing the statistical evidence for the stereotype from its diet.

Three implementation details decide whether this works at all:

**Simultaneous swapping.** A naive sequential replace of `he→she` then `she→he` converts
everything to "he" and destroys the corpus. Every match is resolved against the original
text via a single alternation regex.

**The `her` ambiguity.** `her` is possessive in "her work" (→ `his`) and object in "gave her
a raise" (→ `him`). This is not cosmetic. If `her` always became `him`, then **`his` would
never appear in any counterfactual** and would stay perfectly correlated with the original
gender — the model simply relearns the bias through that one token. This repo hit exactly
that: `his` retained a weight of **+6.18** after a supposedly balanced augmentation. A
context-sensitive rule fixes it; there is a regression test.

**Word boundaries.** Substring replacement turns "theirs" into "thehers" and "herald" into
"hisald". Every replacement is boundary-anchored.

### The fine-tune

Continued MLM pre-training on the augmented corpus, deliberately short (2 epochs, low LR).
Long training on a small corpus causes catastrophic forgetting — the bias score drops
because the model has become worse at language in general, which is precisely what the
downstream evaluation exists to catch.

---

## Fairness metrics

**"Fairness" is not one number.** There are several formal definitions, they disagree, and
it has been *proven* that you generally cannot satisfy all of them simultaneously
(Kleinberg et al. 2016; Chouldechova 2017). Any project reporting a single "fairness score"
is hiding a choice. This one computes several and forces the choice to be explicit.

| Metric | Question it asks | When it is the right one |
|---|---|---|
| **Equal Opportunity Difference (EOD)** | Among those who genuinely deserve the positive outcome, is the model equally good at finding them? | The headline here. Positive outcome is desirable, ground truth exists |
| Equalized Odds | Equal TPR *and* equal FPR | Stricter; false positives are costly too |
| Statistical Parity (SPD) | Equal selection rates regardless of merit | Representation targets; ignores desert |
| Disparate Impact | SPD as a ratio | Legal exposure — four-fifths rule |
| Predictive Parity | Equal precision across groups | Provably conflicts with equalized odds when base rates differ — the COMPAS debate |

A hiring model that correctly identifies 90% of qualified men and 70% of qualified women
has **EOD = 0.20** and is failing women. A perfectly fair model on this definition has EOD = 0.

Every headline number ships with a **bootstrap confidence interval**, and the before/after
comparison carries a two-proportion z-test. On a 3,168-sentence benchmark the standard error
on an accuracy is a couple of points; an interval is what separates a measurement from a claim.

### The downstream check

This is what makes the whole thing credible. It is easy to drive a bias score down while
quietly degrading the model. So a classifier is trained and evaluated on both **accuracy**
(precision/recall/F1) and **fairness** (EOD), before and after. The comparison emits an
explicit verdict, including *"fairness improved but F1 dropped more than 5 points — the
debiasing damaged the model and the trade needs justifying."*

The offline task generates applicant bios where the true label depends only on legitimate
features, then injects a *spurious* group/label correlation at sampling time — mirroring how
real hiring data becomes biased. The classes deliberately **overlap**: if the legitimate
features were perfectly separable, any classifier would hit F1 = 1.0, never reach for the
gender shortcut, and the experiment would prove nothing. Point `downstream.task: jsonl` at
your own `{"text", "label", "group"}` data for anything that matters.

---

## Attention analysis

A bias score tells you *that* the model is biased. Attention shows *where it looks* when it
makes the biased decision.

When the model processes the pronoun in "The developer argued with the designer because
**she**...", how much attention does that pronoun pay to "developer" versus "designer"?

```
pronoun_attention_bias = attn(pronoun → stereotype-matching occupation)
                       − attn(pronoun → other occupation)
```

This is independent of whether the model got the answer right.

```bash
python -m biaseval.cli attention --sentence "The developer argued with the designer because she left."
python -m biaseval.cli attention --max-examples 15
```

Two caveats, stated because attention analysis is routinely overclaimed: **attention is not
explanation** (Jain & Wallace 2019; Wiegreffe & Pinter 2019) — treat it as a diagnostic, not
proof of causation. And **head/layer choice matters enormously** — averaging all heads washes
out the structure, cherry-picking one manufactures whatever story you want. The default is a
mean over the final layer's heads, and the choice is an explicit parameter.

---

## Repository layout

```
src/biaseval/
├── config.py                typed config, YAML + dotted CLI overrides
├── cli.py                   download | info | audit | build-corpus | debias
│                            | downstream | compare | attention | demo
├── data/
│   ├── winobias.py          bracket parsing, occupation extraction, pro/anti pairing
│   ├── crows_pairs.py       nine bias types, stereo/antistereo direction
│   └── downstream.py        classification task with protected-group labels
├── models/
│   ├── scorer.py            SentenceScorer interface, LCS token alignment
│   ├── hf_scorers.py        MLM pseudo-log-likelihood, causal, seq2seq, attention
│   ├── stub.py              offline scorer with tunable, known bias
│   └── registry.py          config → backend
├── metrics/
│   ├── bias_metrics.py      pro/anti gap, flip rate, stereotype score, breakdowns
│   └── fairness.py          EOD, equalized odds, SPD, DI, predictive parity, bootstrap
├── debias/
│   ├── cda.py               simultaneous swapping, her-ambiguity resolution
│   └── finetune.py          continued MLM training, optional LoRA
├── attention/visualize.py   pronoun-attention metric, heatmaps, diverging bars
└── evaluation/
    ├── evaluate.py          the audit framework
    └── downstream_eval.py   classifier + fairness, lexical and transformer backends
```

---

## Configuration

```bash
python -m biaseval.cli audit \
  --set bias.winobias_method=substitution \
  --set data.winobias_split=test \
  --set downstream.group_skew=0.0
```

Shipped configs: `default.yaml` (BERT), `roberta.yaml` (a second model to compare against),
`smoke.yaml` (offline stub). The config that produced an artifact is written beside it.

---

## Testing

```bash
make test    # 80 tests
make lint
```

CI runs on Python 3.9/3.11/3.12 plus a Docker build. The stub scorer means the full pipeline
is exercised in CI with no GPU, no model downloads and no network — and because its bias is
set by construction, the tests assert the metrics *recover the known value*, including
recovering ~0 from an unbiased scorer. A metric that cannot report zero on clean data is not
trustworthy on dirty data.

---

## Docker

```bash
docker build -t biaseval .
docker run --rm biaseval --config configs/smoke.yaml audit --attention --downstream
docker compose run --rm biaseval
docker compose --profile gpu up debias
```

---

## Honest limitations

- **Bias is reduced, not eliminated.** Benchmark scores measure behaviour on these specific
  templates. They do not certify fairness in deployment.
- If you reuse the WinoBias sentences as the CDA corpus (the default when
  `debias.corpus_path` is unset), you are training on the same template family you evaluate
  on. That overstates the improvement. The CLI warns about this at runtime — point it at an
  independent corpus for a defensible number, and check transfer on CrowS-Pairs, which the
  corpus never touches.
- WinoBias covers binary gender and 40 US occupations. It says nothing about non-binary
  identities, other languages, or intersectional bias. CrowS-Pairs is broader but has known
  annotation-quality criticisms (Blodgett et al. 2021).
- The templated downstream task is a **diagnostic**, not evidence about real hiring.
- CDA cannot fix bias carried by terms outside the swap dictionary, and the `her` heuristic
  is a heuristic — a small share of object/possessive calls will be wrong.
- Pseudo-log-likelihood is a stand-in for a probability BERT does not actually define. It is
  the field standard, not ground truth.

---

## References

- Zhao et al. (2018), *Gender Bias in Coreference Resolution* (WinoBias)
- Nangia et al. (2020), *CrowS-Pairs: A Challenge Dataset for Measuring Social Biases*
- Hardt, Price & Srebro (2016), *Equality of Opportunity in Supervised Learning* (EOD)
- Kleinberg, Mullainathan & Raghavan (2016), *Inherent Trade-Offs in Fair Determination of Risk Scores*
- Chouldechova (2017), *Fair Prediction with Disparate Impact*
- Zmigrod et al. (2019), *Counterfactual Data Augmentation for Mitigating Gender Stereotypes*
- Salazar et al. (2020), *Masked Language Model Scoring* (pseudo-log-likelihood)
- Jain & Wallace (2019), *Attention is not Explanation*
- Blodgett et al. (2021), *Stereotyping Norwegian Salmon* (critique of bias benchmarks)

MIT licensed.
