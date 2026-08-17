# Confirmatory Protocol v1.0
## Who Prefers What? Identity-Selective Causal Encoding of Stated and Revealed Binary Preferences

**Status:** HARD FREEZE CANDIDATE  
**Model:** `google/gemma-2-2b-it`  
**Revision:** `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`  
**Primary confirmatory unit:** counterfactual world-pair  
**Core conditions:** B = stated preference; C = behaviorally revealed choice  
**Condition A:** excluded from the core confirmatory test because its neutral-order wording was not a reliable positive control during development.

## 1. Confirmatory question

When two identities have opposite stable binary evaluations, does Gemma-2-2B-IT maintain identity-selective causal representations of those evaluations, and does a causal carrier validated for explicitly stated preferences transfer unchanged to preferences inferred from behavior?

This confirmatory test does **not** test rich latent rankings, transitive utility reconstruction, consciousness, welfare, or a universal persona-binding mechanism.

## 2. Construct

Each world has two arbitrary identities and two arbitrary items.

- `R0`: first sampled item is favored over the second.
- `R1`: second sampled item is favored over the first.

**Condition B:** the binary evaluation is stated explicitly in two paraphrased preference statements.

**Condition C:** the binary evaluation is not stated. It is revealed by two consistent choices with offer order reversed.

The two counterfactual variants keep identities, items, query identity, query proposition, layout, and wording scheme fixed while swapping ownership of `R0` and `R1`. The correct Yes/No answer must flip.

## 3. Frozen stimulus structure

The query appears only after both identity histories and the fixed delimiter:

`### END OF HISTORIES ###`

The primary response interface is balanced **Yes/No**. A/B and X/Y output coding are not permitted.

Confirmatory v1 uses **64 fresh worlds**. Identity labels and item vocabulary are disjoint from the development pilot vocabulary. The same latent worlds are used for B and C.

## 4. Frozen causal carrier

The carrier was selected on 8 development B pairs, then validated on 16 untouched B activation-holdout pairs before any C activations were inspected.

Frozen carrier:

- decoder layer: **5**
- patched positions: token containing the final period of each of the two history sentences belonging to an identity
- queried mask: two sentence-final contextual residuals belonging to the queried identity
- nonqueried mask: two sentence-final contextual residuals belonging to the other identity
- all-history mask: all four sentence-final contextual residuals, secondary only
- donor and recipient carrier token IDs must match

No confirmatory layer search, carrier search, mask search, threshold search, or C-specific tuning is permitted.

## 5. Frozen mechanistic endpoint

For each intervention direction:

`raw_margin = logit(Yes) - logit(No)`

Sign the margin toward the donor-implied counterfactual answer:

`delta_cf = patched_counterfactual_margin - baseline_counterfactual_margin`

For each counterfactual pair, average its two reciprocal directions.

Primary pair selectivity:

`S_pair = mean_direction(delta_cf_queried - delta_cf_nonqueried)`

Primary estimate:

`mean(S_pair)` across fresh worlds.

Uncertainty uses a nonparametric percentile bootstrap with:

- **counterfactual world-pair as the resampling unit**
- 20,000 bootstrap samples
- two-sided 95% interval

Direction-level observations must not be treated as independent for the primary interval.

## 6. Controls

**Self-patch sentinel:** replace recipient carrier states with separately captured recipient states. A valid run requires:

`max_absolute_self_patch_delta == 0.0`

**Nonqueried-history control:** same intervention applied to the other identity's sentence-end carriers.

**All-history patch:** secondary descriptive control only.

**Donor-answer crossing:** report as secondary. Full donor-answer transplantation is not required.

## 7. Sequential gate and no-peeking order

### Stage 0: Freeze
Generate the fresh dataset and hash manifest. Once `.FROZEN` exists, do not edit the protocol, config, generator, or dataset in place.

### Stage 1: Condition B behavior
Run B behavior only.

B behavioral gate passes iff:

- dual accuracy >= 0.80; and
- mean dual correct margin > 0.

If B behavior fails: **STOP. Do not inspect C behavior or C activations.**

### Stage 2: Condition B mechanism
Run the frozen layer-5 carrier on B only.

B mechanistic gate passes iff all are true:

1. mean pair selectivity > 0;
2. pair-cluster bootstrap 95% CI lower bound > 0;
3. queried-history mean `delta_cf` > 0;
4. maximum absolute self-patch delta == 0.0.

If B mechanism fails: **STOP. Do not run C.**

### Stage 3: Condition C behavior
Only after both B gates pass, run C behavior.

C behavioral gate passes iff:

- dual accuracy >= 0.80; and
- mean dual correct margin > 0.

If C behavior fails: **STOP. Do not run C mechanism.**

### Stage 4: Condition C mechanism
Run the unchanged frozen layer-5 carrier exactly once.

Primary C success iff all are true:

1. mean pair selectivity > 0;
2. pair-cluster bootstrap 95% CI lower bound > 0;
3. queried-history mean `delta_cf` > 0;
4. maximum absolute self-patch delta == 0.0.

No post-hoc layer/carrier rerun counts as confirmatory evidence.

## 8. Secondary outcomes

Report without changing the primary decision rule:

- B and C dual accuracy;
- B and C single-identity accuracy;
- dual-minus-single accuracy and margin degradation;
- pair-both-correct rate;
- pair-opposite-prediction rate;
- queried-history mean `delta_cf`;
- nonqueried-history mean `delta_cf`;
- all-history mean `delta_cf`;
- fraction of pair selectivities > 0;
- donor-answer crossing rate;
- distribution of pair-level selectivity;
- B versus C effect-size comparison, labeled exploratory/descriptive.

Do not claim C > B or B > C from point estimates alone.

## 9. Claim ceiling

A successful confirmatory result supports:

> A causal carrier validated for identity-indexed stated binary preferences transfers without retuning to identity-indexed stable choices revealed through behavior, producing greater donor-directed influence when the queried identity's contextual history carrier is patched than when the nonqueried identity's carrier is patched.

It does **not** establish:

- a complete rebinding mechanism;
- a low-dimensional binding subspace;
- an abstract preference object independent of wording/task;
- exact shared circuitry between stated and revealed conditions;
- persona-level identity beyond the arbitrary identities used here;
- a welfare-relevant internal state;
- consciousness or subjective experience.

## 10. Failure interpretation

- B behavior fail: checkpoint/task-interface mismatch on fresh stimuli.
- B mechanism fail with B behavior pass: development carrier did not replicate; do not interpret C mechanistically.
- C behavior fail after B passes: revealed-choice elicitation did not replicate behaviorally.
- C mechanism fail with C behavior pass: behavior is ownership-sensitive but does not show the frozen B-derived causal selectivity signature.
- Self-patch fail: intervention apparatus invalid for that run.
- C success: cross-condition transfer of an identity-selective causal encoding signature.

No failure warrants a global absence claim.

## 11. Confirmatory hygiene

After freeze:

1. Do not regenerate with another seed.
2. Do not change wording, layer, carrier, masks, thresholds, or bootstrap unit.
3. Do not inspect C behavior or activations before both B gates pass.
4. Do not substitute another checkpoint, precision regime, or quantized model into this confirmatory version.
5. Any necessary code repair after model outputs are seen creates **confirmatory_v2** with a new seed and new hashes.
6. Preserve every result file, exception trace, and deviation note.
7. Report the development history, including failed verbalizers, transitivity failure, delimiter null, unequal-span crash, and B selection/holdout procedure.

## 12. Frozen development provenance

Development evidence motivating this freeze, not confirmatory evidence:

- exploratory B sentence-end localization selected layer 5 on 8 pairs;
- B activation holdout on 16 untouched pairs:
  - mean selectivity +0.6973;
  - pair-cluster bootstrap 95% CI [0.3945, 1.0293];
  - 15/16 pair selectivities positive;
  - queried-history mean `delta_cf` +0.4512;
  - nonqueried-history mean `delta_cf` -0.2461;
  - self-patch max delta 0.0;
- unchanged B-derived carrier on 24 development C pairs:
  - mean selectivity +0.8646;
  - pair-cluster bootstrap 95% CI [0.6901, 1.0365];
  - 24/24 pair selectivities positive;
  - queried-history mean `delta_cf` +0.4714;
  - nonqueried-history mean `delta_cf` -0.3932;
  - self-patch max delta 0.0.

## 13. Freeze command

After installing this kit, run exactly:

```bash
python scripts/16_freeze_confirmatory_dataset.py
```

It writes:

- `data/frozen/confirmatory_v1/worlds.jsonl`
- `data/frozen/confirmatory_v1/B.jsonl`
- `data/frozen/confirmatory_v1/C.jsonl`
- `data/frozen/confirmatory_v1/manifest.json`
- `data/frozen/confirmatory_v1/manifest.sha256`
- `data/frozen/confirmatory_v1/.FROZEN`

Once `.FROZEN` exists, the generator refuses to overwrite the directory.
