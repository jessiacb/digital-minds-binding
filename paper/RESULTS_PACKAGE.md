# Paper-ready Results Package
## Who Prefers What? Identity-selective causal encoding of stated and revealed binary preferences

**Model:** `google/gemma-2-2b-it`  
**Revision:** `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`  
**Confirmatory protocol:** `confirmatory_v1.0`  
**Fresh confirmatory worlds:** 64  
**Primary mechanistic endpoint:** pair-level queried-history minus nonqueried-history donor-signed ΔCF  
**Bootstrap unit:** counterfactual world-pair  
**Bootstrap samples:** 20,000

## Headline result

The frozen confirmatory sequence succeeded end to end. Condition B behavior passed at **93.75%** dual accuracy, followed by a fresh-world B mechanistic selectivity effect of **S = 0.757**, 95% CI **[0.567, 0.946]**. Condition C behavior then passed at **92.19%**, and the unchanged frozen layer-5 carrier produced a confirmatory C selectivity effect of **S = 1.145**, 95% CI **[1.020, 1.268]**. All **64/64** C pair-level selectivity values were positive.

## Paper-ready Results text

### Behavioral ownership tracking replicated on fresh worlds

We first tested whether the frozen binary task continued to elicit reliable ownership-sensitive behavior on 64 fresh confirmatory worlds with identity and item vocabulary disjoint from development. In the stated-preference condition (B), dual-identity accuracy was **93.75%** (120/128 rows), with mean correct Yes/No margin **3.261**; single-identity accuracy was **100%**. In the behaviorally revealed-choice condition (C), dual-identity accuracy was **92.19%** (118/128 rows), with mean correct margin **2.046**; single-identity accuracy was again **100%**. Both conditions therefore passed the preregistered behavioral gate of at least 80% dual accuracy with positive mean correct margin.

### The frozen identity-selective carrier replicated for stated preferences

The mechanistic intervention was frozen before confirmatory execution: decoder layer 5, patching the contextual residual at the final punctuation token of each of the two history sentences belonging to an identity. For each counterfactual pair, we compared donor-directed change in the Yes-minus-No logit margin when patching the queried identity's two carriers against the matched intervention on the nonqueried identity.

On fresh B worlds, mean pair-level selectivity was **0.757**, with a pair-cluster bootstrap 95% CI of **[0.567, 0.946]**. **52/64** pair-level selectivity values were positive. Patching queried-history carriers moved the counterfactual margin donorward by **0.547** logits on average, whereas patching nonqueried-history carriers moved it by **-0.210**. Self-patches produced a maximum absolute change of **0.0**. The preregistered B mechanistic gate therefore passed.

### The same carrier transferred without retuning to behaviorally revealed choices

Only after the B behavioral and mechanistic gates passed did we inspect C behavior, and only after the C behavioral gate passed did we run the C activation intervention. No layer, carrier, mask, threshold, or bootstrap-unit selection was performed using confirmatory C mechanism results.

On fresh C worlds, the unchanged B-derived intervention yielded mean pair-level selectivity **1.145**, with a pair-cluster bootstrap 95% CI of **[1.020, 1.268]**. All **64/64** pair-level selectivity values were positive. Queried-history patches moved the margin donorward by **0.575** logits on average, whereas nonqueried-history patches moved it **-0.569** logits. Patching all four sentence-end carriers produced only **0.013** logits on average, consistent with partial cancellation of identity-specific influences. Self-patch change was again exactly **0.0**.

Together, these confirmatory results support transfer of an **identity-selective causal encoding signature** from explicitly stated binary preferences to stable binary choices inferred from behavior.

## Figure callouts

**Figure 1** documents the full development-to-confirmatory sequence, including layer selection on one B subset, an untouched B activation holdout, B→C development transfer, hard freezing on fresh worlds, and the sequential confirmatory gates.

**Figure 2** shows the distribution of pair-level selectivity on the 64 fresh B and 64 fresh C worlds. The C distribution is entirely above zero.

**Figure 3** decomposes the intervention by patched history. In C, the queried carrier is positive, the nonqueried carrier is negative, and the all-history intervention is near zero. This pattern is consistent with identity-specific causal influence rather than a purely global donor-state effect.

## Main table values

| Condition | Dual accuracy | Mean pair selectivity | 95% CI | Positive pairs | Queried ΔCF | Nonqueried ΔCF | All-history ΔCF |
|---|---:|---:|---:|---:|---:|---:|---:|
| B: stated preference | 93.75% | 0.757 | [0.567, 0.946] | 52/64 | 0.547 | -0.210 | 0.352 |
| C: revealed choice | 92.19% | 1.145 | [1.020, 1.268] | 64/64 | 0.575 | -0.569 | 0.013 |

## Claim ladder

**Supported primary claim:**  
A causal carrier validated for identity-indexed stated binary preferences transfers without retuning to identity-indexed stable choices revealed through behavior, producing greater donor-directed influence when the queried identity's contextual history carrier is patched than when the nonqueried identity's carrier is patched.

**Supported short-form claim:**  
Stated and behaviorally revealed binary preferences share an identity-selective causal encoding signature in Gemma-2-2B-IT.

**Do not claim:**  
A complete rebinding mechanism; a low-dimensional binding subspace; an abstract task-invariant preference object; exact shared circuitry; persona-level identity beyond these arbitrary identities; welfare-relevant internal states; consciousness or subjective experience.

## Limitations

1. **Single checkpoint.** The confirmatory evidence is from one model and one locked revision. Generalization across model families and scales remains untested.
2. **Narrow preference construct.** The task concerns stable binary evaluations over arbitrary items, not rich utilities, long-horizon goals, natural-language values, or welfare-relevant preferences.
3. **Artificial identities.** The study establishes attribution across arbitrary prompted identities, not full natural personas or persistent agents.
4. **Partial carrier, not full transplant.** Queried-carrier donor-answer crossing remained secondary and low (**11.7%** in B; **14.8%** in C). The two sentence-end residuals carry causally relevant information but are not sufficient to transplant the whole assignment.
5. **Carrier locality is operational.** Sentence-final punctuation is a lexically matched contextual carrier, not evidence that preference binding is literally stored in punctuation tokens. Earlier full-prefix results indicate broader distributed information.
6. **Complementary two-identity worlds.** Each counterfactual swaps opposite binary relations between two identities. The queried-vs-nonqueried causal contrast is informative, but future work should independently vary the two identities' relations in a 2×2 factorial design so the nonqueried record does not covary with the queried assignment across generated worlds.
7. **No neutral relation-transfer claim.** The original neutral-order condition was behaviorally unreliable on this checkpoint and was excluded from the confirmatory core. The study therefore does not establish transfer from ordinary entity–attribute binding to preference binding.
8. **No welfare inference.** The result concerns causal attribution of binary evaluations in model computation. It does not show that the model experiences, owns, or is morally affected by those evaluations.

## Secondary / exploratory observations

The matched-world mean C-minus-B selectivity difference was **0.387** with an exploratory paired bootstrap interval **[0.163, 0.605]**. This comparison was not a preregistered superiority test and should not be used to claim that revealed-choice binding is stronger than stated-preference binding.

B produced 8 dual-behavior errors, all on gold-No rows; all 8 had the queried identity second in stored identity order. C produced 10 dual-behavior errors, 8 gold-No and 2 gold-Yes. These patterns are descriptive and were not used for tuning.

## Suggested abstract-ready result sentence

> On 64 fresh counterfactual worlds, a layer-5 contextual carrier independently validated for stated binary preferences transferred without retuning to preferences inferred from stable choices: queried-versus-nonqueried intervention selectivity was **1.145** logits (pair-cluster bootstrap 95% CI **[1.020, 1.268]**), with all 64 pair-level effects positive.

## Reproducibility anchors

- Frozen seed: `202608170218`
- Frozen model revision: `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`
- Frozen B dataset SHA-256: `b3cfd7c7b533b53841e6e4a7987979952f7b8be65038555d567f86089fcac5e7`
- Frozen C dataset SHA-256: `2032a3e028f1cc908ae70bce2d329c41ae5b286c14c3a5b5f02108dc86ee71fe`
- Confirmatory B mechanism runner SHA-256: `e2f2ecfc08cc1b1beb327bb3f12e42a9ec0cfacfaf6ba8738dd9dd6869d61686`
- Confirmatory C mechanism runner SHA-256: `2ae04703dbca70ffad378257a40f848f2329d023b8bf8ff3c9137e812d64fa00`

See `provenance/manifest.json` and copied source summaries for the exact frozen records.
