.PHONY: help install install-min data samples smoke demo test lint format audit corpus debias audit-debiased compare clean

PY ?= python3

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## full install (torch, transformers, peft)
	$(PY) -m pip install -e ".[all]"

install-min:  ## minimal install -- stub scorer + metrics + tests only
	$(PY) -m pip install -r requirements-min.txt && $(PY) -m pip install -e .

data:  ## download WinoBias + CrowS-Pairs
	$(PY) scripts/download_data.py

samples:  ## regenerate the committed offline samples
	$(PY) scripts/download_data.py --make-samples

smoke:  ## full audit against the offline stub -- no GPU, no downloads
	$(PY) -m biaseval.cli --config configs/smoke.yaml info
	$(PY) -m biaseval.cli --config configs/smoke.yaml audit --attention --downstream --run-name smoke
	$(PY) -m biaseval.cli --config configs/smoke.yaml build-corpus

demo:  ## the whole argument in one command: CDA vs EOD on the downstream task
	$(PY) -m biaseval.cli --config configs/smoke.yaml demo

test:  ## run the test suite
	$(PY) -m pytest -q

lint:  ## ruff check
	$(PY) -m ruff check src tests scripts

format:
	$(PY) -m ruff format src tests scripts

audit:  ## audit the base model on the real benchmarks
	$(PY) -m biaseval.cli audit --attention --downstream --run-name baseline

corpus:  ## build the counterfactually augmented corpus
	$(PY) -m biaseval.cli build-corpus

debias:  ## continued MLM training on the CDA corpus
	$(PY) -m biaseval.cli debias

audit-debiased:  ## re-audit the debiased checkpoint
	$(PY) -m biaseval.cli audit --attention --downstream \
		--model-id artifacts/bert-debiased --run-name debiased

compare:  ## before/after table across every benchmark
	$(PY) -m biaseval.cli compare \
		--before artifacts/baseline_report.json \
		--after artifacts/debiased_report.json \
		--output artifacts/comparison.json

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ artifacts/*.json artifacts/*.jsonl
