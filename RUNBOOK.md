# Runbook: do not rely on memory

Use this as the operational source of truth.

## Phase 0: access and environment

- [ ] Create and activate a fresh virtual environment.
- [ ] `pip install -e .`
- [ ] Accept Gemma terms on Hugging Face.
- [ ] `hf auth login`
- [ ] `hf auth whoami`
- [ ] `python scripts/00_preflight.py`
- [ ] Confirm `artifacts/preflight.json` exists.
- [ ] Confirm it contains a concrete model commit SHA and chat-template hash.

If preflight cannot resolve the checkpoint, stop. Do not silently switch models.

## Phase 1: tiny development dataset

- [ ] `python scripts/01_generate_dev.py --n-pairs 10 --seed 20260816`
- [ ] `python scripts/02_validate_dataset.py --path data/dev/dev.jsonl --use-tokenizer`
- [ ] Validation ends with `VALIDATION PASSED`.
- [ ] `python scripts/03_review_samples.py --path data/dev/dev.jsonl --n 6`
- [ ] Read every printed prompt.
- [ ] Verify same identities/items/options/query across each counterfactual pair.
- [ ] Verify ownership is exactly swapped.
- [ ] Verify the test pair is never directly demonstrated.
- [ ] Verify the correct answer flips.
- [ ] Verify queried identity appears after both histories and after Option A/B.
- [ ] Look for accidental lexical or positional clues.

If a generator bug appears, fix it, delete the dev dataset, regenerate with the same seed, and record the bug in `notes/DEVIATIONS.md`.

## Phase 2: behavior

### Condition A first

- [ ] Run A.
- [ ] Inspect `results/behavior_A_dev.jsonl` and its summary.
- [ ] Development target: dual-context accuracy > 0.80.
- [ ] Inspect counterfactual-pair both-correct rate, not only row accuracy.

If A is poor: stop. Do not touch target activation patching.

### Conditions B and C

- [ ] Run B only after A works.
- [ ] Run C only after A works.
- [ ] For C, compare dual-identity against matched single-identity prompts.
- [ ] Record dual-minus-single accuracy and correct-logit-margin changes.
- [ ] Treat a large drop as interference, even if raw accuracy remains above threshold.

## Phase 3: before confirmatory data

Freeze all of the following first:

- [ ] model checkpoint and commit SHA
- [ ] tokenizer/chat-template hash
- [ ] prompt text
- [ ] item count
- [ ] demonstration rule
- [ ] held-out-pair rule
- [ ] dataset sizes
- [ ] seeds
- [ ] behavioral gates
- [ ] delimiter/intervention position
- [ ] primary causal statistic
- [ ] layer-selection rule
- [ ] intervention-magnitude selection rule
- [ ] nuisance-control construction
- [ ] maximum claim for each outcome
- [ ] final preregistration text and SHA256

## Never do silently

- Do not switch checkpoints.
- Do not edit prompt wording after seeing target results.
- Do not drop difficult examples because they hurt the hypothesis.
- Do not choose a layer or intervention magnitude on test data.
- Do not call a decoder causal evidence.
- Do not interpret a failed positive control as a substantive null.
- Do not exclude a trial because it weakens the result.
