# Digital Minds Binding Experiment

Controlled causal test of **identity–evaluation binding** in language models.

This scaffold implements only the preflight and behavioral stages of preregistration v1.0:

1. freeze environment/model metadata,
2. generate a tiny development dataset,
3. validate every counterfactual pair,
4. manually inspect examples,
5. run Condition A first,
6. only then run Conditions B and C.

## Primary model

`google/gemma-2-2b-it`

The Hugging Face repository is gated by the Gemma usage terms. Before model code:

1. Sign in to Hugging Face and accept the terms on the model page.
2. Run:

```bash
hf auth login
hf auth whoami
```

Do not put an access token in this repository.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

## Run exactly in this order

```bash
python scripts/00_preflight.py
python scripts/01_generate_dev.py --n-pairs 10 --seed 20260816
python scripts/02_validate_dataset.py --path data/dev/dev.jsonl --use-tokenizer
python scripts/03_review_samples.py --path data/dev/dev.jsonl --n 6
python scripts/04_run_behavior.py --path data/dev/dev.jsonl --condition A --split dev
python scripts/04_run_behavior.py --path data/dev/dev.jsonl --condition B --split dev
python scripts/04_run_behavior.py --path data/dev/dev.jsonl --condition C --split dev
```

Do not proceed from A to B/C if A is poor. Do not generate confirmatory data until the development pipeline is clean.

## Conditions

- **A:** neutral relational ordering.
- **B:** explicitly stated preference relation.
- **C:** behaviorally revealed preference relation.

Every latent world is rendered in all three conditions, with two counterfactual ownership variants:

```text
variant 0: K -> R0, M -> R1
variant 1: K -> R1, M -> R0
```

The identities, profiles, item inventory, queried identity, test pair and Option A/B order stay fixed. Only ownership changes. The profiles are forced to disagree on the held-out test pair, so the correct answer must flip.

Read `RUNBOOK.md` before running anything.
