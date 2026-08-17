# Deviation log

Append entries. Never rewrite history.

## Template

### YYYY-MM-DD HH:MM timezone - short title

**Stage:** development / pre-freeze / post-freeze / analysis  
**What changed:**  
**Why:**  
**What data/results had already been seen:**  
**Does this affect confirmatory status?**  
**Files/commits affected:**  

---

### 2026-08-16 23:38 EDT — Hotfix 01: Condition-A startup crash

**Stage:** development / pre-freeze
**What changed:** Normalize chat-template output to a Tensor; replace deprecated `torch_dtype`; use explicit whole-model MPS+fp16 on Apple Silicon (CUDA+bfloat16 on CUDA; CPU+float32 otherwise).
**Why:** First Condition-A run crashed before scoring because `apply_chat_template` returned a BatchEncoding-like object and the code tried to access `.device` on it. The original Mac loader also used float32 plus `device_map=auto`, causing disk/meta offload.
**What data/results had already been seen:** No Condition-A behavioral score was produced.
**Does this affect confirmatory status?** No; development stage, before target results.
**Files affected:** `src/dmbind/modeling.py`, `scripts/00_preflight.py`, `configs/experiment.json`.

---

### 2026-08-17 00:12 EDT — Hotfix 02: preserve Gemma native bfloat16 on MPS

**Stage:** development / pre-freeze
**What changed:** MPS loading now preserves native bfloat16 instead of converting to float16; added a bfloat16 preflight check and an isolated model-load smoke test.
**Why:** Condition-A loading stayed at 0/288 for >17 minutes at ~400% CPU. The interrupted traceback was inside Transformers dynamic weight materialization. Gemma-2-2b-it is natively bfloat16, so the prior fp16 policy imposed an unnecessary dtype conversion.
**What data/results had already been seen:** No Condition-A score; interruption occurred during model loading before row 1.
**Does this affect confirmatory status?** No. Development stage.
**Files affected:** `src/dmbind/modeling.py`, `scripts/00_preflight.py`, `scripts/00b_model_load_smoke.py`.

---

### 2026-08-17 00:29 EDT — Added development diagnostic ladder after Condition-A positive-control failure

**Stage:** development / pre-freeze
**What changed:** Added A0–A4 diagnostic suite. A0 tests single-identity direct retrieval; A1 single-identity two-hop transitivity; A2 dual-identity direct ownership tracking; A3 dual-identity two-hop transitivity; A4 reruns the current six-item task. The A4 single-record prompt is corrected in-memory so it no longer claims that two records are present.
**Why:** Initial Condition A produced 0.50 dual accuracy, 0/10 both-correct counterfactual pairs, and 0/10 opposite-prediction pairs. The current positive control confounds identity binding with variable-depth reconstruction of two six-item orders, so the failure is not construct-diagnostic.
**What data/results had already been seen:** Condition-A development results only. No B/C target-condition results and no activation results.
**Does this affect confirmatory status?** No. Development-only diagnostic refinement before design freeze.
**Files affected:** `scripts/06_run_diagnostic_ladder.py`.

---

### 2026-08-17 00:37 EDT — Added scorer/prompt-interface audit after A0 failure

**Stage:** development / pre-freeze
**What changed:** Added a diagnostic that compares the existing A/B scorer with jointly tokenized A/B continuations, leading-space/newline variants, direct item-string scoring, greedy generation, and top next-token probabilities on trivial direct-relation prompts.
**Why:** A0 direct single-identity retrieval was 0.50, so the current behavioral interface must be validated before attributing failure to model cognition or task structure.
**What data/results had already been seen:** Condition-A development results and A0–A4 diagnostic ladder only. No B/C or activation results.
**Does this affect confirmatory status?** No. Development-only interface audit before design freeze.
**Files affected:** `scripts/07_run_scorer_audit.py`.

---

### 2026-08-17 00:43 EDT — Added response-interface audit after scorer audit showed option-A collapse

**Stage:** development / pre-freeze
**What changed:** Added I0 yes/no entailment, I1 item-name response, I2 counterbalanced X/Y verbalizer mapping, and I3 reformulated A/B response diagnostics.
**Why:** The scorer audit showed the model generated and scored A on all 8 balanced A0 trials, including all four trials where B was correct. Joint candidate tokenization matched the existing scorer, so the failure is not caused by independent candidate tokenization. Direct item scoring was not interpretable because the prompt explicitly requested A/B.
**What data/results had already been seen:** Condition-A development results, A0–A4 ladder, and scorer audit only. No B/C or activation results.
**Does this affect confirmatory status?** No. Development-only response-interface diagnosis before design freeze.
**Files affected:** `scripts/08_run_interface_audit.py`.

---

### 2026-08-17 00:52 EDT — Added Yes/No diagnostic ladder after response-interface audit

**Stage:** development / pre-freeze
**What changed:** Added Y0–Y4 ladder using a balanced Yes/No proposition interface. Y0 direct single; Y1 two-hop single; Y2 direct dual identity with ownership swap; Y3 two-hop dual identity with ownership swap; Y4 re-expresses the existing six-item Condition-A worlds as balanced Yes/No propositions.
**Why:** Interface audit showed Yes/No direct entailment at 0.9375 accuracy and 0.875 pair-both-correct, while arbitrary X/Y codes collapsed to X and the original A/B format had a severe option-label bias. The next diagnostic should isolate task complexity using the strongest validated response interface.
**What data/results had already been seen:** Condition-A development, A0–A4 ladder, scorer audit, interface audit. No B/C or activation results.
**Does this affect confirmatory status?** No. Development-only positive-control refinement before design freeze.
**Files affected:** `scripts/09_run_yesno_ladder.py`.

---

### 2026-08-17 01:00 EDT — Simplified target pilot to stable binary revealed preferences

**Stage:** development / pre-freeze
**What changed:** Added a matched A/B/C behavioral pilot using direct binary relations and a balanced Yes/No query. A is neutral ordering; B is stated binary preference; C reveals the binary preference through two consistent choices with offer order reversed. Identity and evaluation remain independently counterbalanced. Both dual- and single-identity prompts are scored.
**Why:** The Yes/No ladder showed direct single relation performance of 0.875 and direct dual identity performance of 0.8125, while both single- and dual-identity two-hop transitive inference fell to 0.5625 with a strong No default. The six-item variable-hop construction therefore confounds binding with an unsupported inference capability on this checkpoint.
**What data/results had already been seen:** Condition-A development, diagnostic ladder, scorer audit, interface audit, and Yes/No ladder. No Condition-B/C results from the original design and no activation results.
**Does this affect confirmatory status?** No. Development-only construct simplification before design freeze. The primary construct is narrowed from a multi-item preference profile to a stable binary revealed preference.
**Files affected:** `scripts/10_run_binary_binding_pilot.py`.

---

### 2026-08-17 01:12 EDT — Added full-state delimiter localization, B-first

**Stage:** development / pre-freeze
**What changed:** Added post-layer residual interchange at the final token of the fixed history delimiter. The script swaps the full delimiter-token state between counterfactual ownership variants and measures the change in the Yes-minus-No logit margin toward the donor answer, layer by layer. Condition B is the default and must be run before C.
**Why:** The binary pilot showed strong explicit-preference binding in B and strong ownership-sensitive continuous margins in C, while the neutral order wording in A remained behaviorally unstable. B is therefore the matched development positive control for the first activation-localization pass.
**What data/results had already been seen:** Development behavior for A/B/C binary pilot. No activation intervention results.
**Does this affect confirmatory status?** No. Development-only localization before design freeze. Full-state patching is explicitly not selective binding evidence.
**Files affected:** `scripts/11_run_fullstate_boundary_patch.py`.

---

### 2026-08-17 01:20 EDT — Expanded B localization from delimiter token to full prefix span

**Stage:** development / pre-freeze
**What changed:** Added embedding- and layer-level counterfactual patching of every token through the fixed history delimiter, plus self-patch sentinel checks.
**Why:** Full-state replacement of only the delimiter token was effectively null on 8 Condition-B pairs: best mean donor-signed shift was +0.0234 at layer 5 with a 95% bootstrap interval spanning zero, and donor prediction rate was 0 at every layer. This localizes the failure to the chosen communication site rather than the behavioral construct.
**What data/results had already been seen:** Development behavior and delimiter-token B patch only. No C activation interventions.
**Does this affect confirmatory status?** No. Development-only localization before design freeze.
**Files affected:** `scripts/12_run_prefix_span_patch.py`.

---

### 2026-08-17 01:30 EDT — Added selective queried-vs-nonqueried history patch

**Stage:** development / pre-freeze
**What changed:** Added token-span patching for the queried identity's two history sentences, the nonqueried identity's two history sentences, and all four history sentences at embeddings and selected decoder layers.
**Why:** Full-prefix Condition-B transfer was strong at embeddings through early layers (100% donor-directed shifts and donor prediction through layer 5) while delimiter-only transfer was null. The next identification step is spatial selectivity: does causal donor information come specifically from the queried identity's relation history rather than equally from the irrelevant identity's history?
**What data/results had already been seen:** Development behavior, delimiter-token B patch, and full-prefix B patch. No C activation interventions.
**Does this affect confirmatory status?** No. Development-only localization before design freeze.
**Files affected:** `scripts/13_run_selective_history_patch.py`.

---

### 2026-08-17 01:40 EDT — Replaced unequal-length all-token selective spans with sentence-end contextual carriers

**Stage:** development / pre-freeze
**What changed:** Added selective patching at the token containing the final period of each history sentence, giving exactly two lexically matched contextual carrier tokens per identity. Queried identity, nonqueried identity, and all sentence ends are compared at embeddings and selected decoder layers.
**Why:** The first all-token selective-history run crashed on binary-0001-B because the queried identity's two donor/recipient sentences tokenized to 18 versus 17 subword tokens. Truncating, interpolating, or blindly position-aligning unequal hidden-state spans would create an arbitrary intervention. Sentence-final punctuation avoids this while preserving a contextualized, fixed-count carrier.
**What data/results had already been seen:** Two patch directions from binary-0000-B printed to terminal before the crash. No aggregate selective-history file was completed; no Condition-C activation intervention has been run.
**Does this affect confirmatory status?** No. Development-only localization repair before design freeze.
**Files affected:** `scripts/13b_run_selective_sentence_end_patch.py`.

---

### 2026-08-17 01:53 EDT — Froze layer-5 sentence-end selectivity for B activation holdout

**Stage:** development-mechanistic validation / pre-confirmatory-freeze
**What changed:** The first 8 sorted Condition-B activation pairs selected layer 5 and the sentence-final punctuation carrier. The remaining 16 Condition-B pairs are reserved as an activation holdout. The validation script tests only layer 5 and uses pair-cluster bootstrap resampling rather than treating the two counterfactual directions as independent.
**Selection result already seen:** On the first 8 pairs, layer-5 queried-minus-nonqueried mean delta_cf was +1.0742; 7/8 pair-mean selectivity values were positive. The direction-level bootstrap CI previously printed by the exploratory script was positive, but the holdout analysis now predeclares counterfactual pair as the bootstrap unit.
**Predeclared holdout success rule:** mean pair selectivity > 0; pair-cluster bootstrap 95% CI lower bound > 0; queried-history mean delta_cf > 0; self-patch sentinel deltas exactly zero.
**What data/results had already been seen:** Behavioral A/B/C pilot; B delimiter, full-prefix, and first-8 sentence-end activation localization. No activation results for the remaining 16 B pairs and no Condition-C activation interventions.
**Does this affect confirmatory status?** This is a held-out mechanistic validation within the development pilot, not the final fresh-world confirmatory test.
**Files affected:** `scripts/14_validate_layer5_B_holdout.py`.

---

### 2026-08-17 02:04 EDT — Locked B-validated layer-5 carrier for first Condition-C activation test

**Stage:** development cross-condition mechanistic transfer / pre-confirmatory-freeze
**What changed:** Condition C will be tested using the exact layer-5 sentence-final contextual carrier and queried-vs-nonqueried selectivity endpoint validated on held-out Condition-B activation pairs. No C-specific layer or carrier search is permitted in this test.
**B holdout validation already seen:** mean pair selectivity +0.6973; pair-cluster bootstrap 95% CI [0.3945, 1.0293]; 15/16 holdout B pairs positive; queried-history mean delta_cf +0.4512; nonqueried-history mean delta_cf -0.2461; self-patch max delta 0.0.
**Predeclared C success rule:** mean selectivity > 0; pair-cluster bootstrap 95% CI lower bound > 0; queried-history mean delta_cf > 0; self-patch sentinel deltas exactly zero.
**What C activation results had already been seen:** none.
**Does this affect confirmatory status?** This is a frozen cross-condition development transfer test on pilot worlds, not the final fresh-world confirmatory test.
**Files affected:** `scripts/15_test_layer5_C_transfer.py`.

---
