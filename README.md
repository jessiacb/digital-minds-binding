# Digital Minds Binding Experiment

Mechanistic study of **identity–evaluation binding** in a language model, developed during the August 2026 Digital Minds Research Sprint.

This repository asks a narrow causal question:

> When two identities have different evaluations, does a language model maintain internal representations that track **which evaluation belongs to which identity**?

The final study uses `google/gemma-2-2b-it` at locked revision:

```text
299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8
```

The core result is a successful frozen confirmatory test showing that a causal carrier validated for **explicitly stated binary preferences** transfers without retuning to **stable binary choices inferred from behavior**.

## Headline results

On 64 fresh confirmatory worlds:

| Condition | Dual accuracy | Mean pair selectivity | Pair-bootstrap 95% CI | Positive pairs |
|---|---:|---:|---:|---:|
| B: stated preference | 93.75% | +0.757 | [0.567, 0.946] | 52 / 64 |
| C: behaviorally revealed choice | 92.19% | +1.145 | [1.020, 1.268] | 64 / 64 |

For the final C mechanism test:

```text
queried-history mean ΔCF      +0.575
nonqueried-history mean ΔCF   -0.569
all-history mean ΔCF          +0.013
max self-patch delta           0.000
```

The preregistered confirmatory success rule passed.

### Claim ceiling

These results support an **identity-selective causal encoding signature** shared across stated and behaviorally revealed binary preferences in this model.

They do **not** establish:

- a complete neural binding mechanism,
- a low-dimensional binding subspace,
- a task-invariant abstract preference object,
- exact shared circuitry across conditions,
- natural persona identity,
- welfare-relevant internal states,
- consciousness or subjective experience.

## Repository map

```text
digital-minds-binding/
├── src/
│   └── dmbind/                  # model, generation, validation utilities
├── scripts/                     # development and confirmatory runners
├── configs/                     # frozen experiment configuration
├── data/
│   └── frozen/
│       └── confirmatory_v1/     # frozen fresh-world confirmatory dataset + manifest
├── results/
│   └── confirmatory_v1/         # behavioral and mechanistic confirmatory outputs
├── notes/                       # protocol, deviations, preregistration/provenance notes
├── paper/
│   ├── RESULTS_PACKAGE.md       # paper-ready Results text and interpretation
│   ├── paper_results.tex        # LaTeX Results section
│   ├── figures/                 # publication figures
│   ├── tables/                  # paper-ready CSV tables
│   ├── figure_data/             # source data for paper figures
│   └── provenance/              # copied summary files + manifest
└── README.md
```

## Reproducing the paper

### 1. Environment

The primary model is gated by the Gemma usage terms.

Before running model code:

```bash
hf auth login
hf auth whoami
```

Do not commit a Hugging Face access token to the repository.

Install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Frozen confirmatory dataset

The confirmatory dataset is already frozen under:

```text
data/frozen/confirmatory_v1/
```

The frozen manifest records:

```text
protocol version: confirmatory_v1.0
seed:             202608170218
worlds:           64
model:            google/gemma-2-2b-it
revision:         299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8
```

Important:

> **Do not regenerate or overwrite confirmatory v1.**

The original confirmatory execution was sequential and no-peeking:

```text
B behavior
→ B mechanism
→ C behavior
→ C mechanism
```

Each stage was allowed to run only after the prior frozen gate passed.

### 3. Confirmatory scripts

The archival confirmatory pipeline is:

```bash
python scripts/16_freeze_confirmatory_dataset.py
python scripts/17_run_confirmatory_B_behavior.py
python scripts/18_run_confirmatory_B_mechanism.py
python scripts/19_run_confirmatory_C_behavior.py
python scripts/20_run_confirmatory_C_mechanism.py
```

These commands document the original execution order.

Because confirmatory v1 has already been completed, the repository's existing frozen dataset and result files are the canonical record. Do not rerun or tune v1 to obtain a different result.

If a genuine implementation repair is ever required after inspecting confirmatory outputs, create a separately versioned experiment with a new seed rather than modifying v1 in place.

## Primary mechanistic endpoint

The final intervention is frozen at decoder **layer 5**.

For each identity, the carrier consists of the contextual residual at the final punctuation token of each of its two history sentences.

For every reciprocal donor/recipient direction:

```text
raw_margin = logit(Yes) - logit(No)
```

The margin is signed toward the donor-implied counterfactual answer:

```text
ΔCF = patched counterfactual margin - baseline counterfactual margin
```

Pair-level selectivity is:

```text
S_pair =
mean_direction(
    ΔCF_queried_history
    -
    ΔCF_nonqueried_history
)
```

The primary estimate is the mean `S_pair` across fresh worlds.

Uncertainty is estimated with a 20,000-sample nonparametric bootstrap using the **counterfactual world-pair** as the resampling unit.

## Experimental conditions

### B: stated preference

Each identity receives two explicit, paraphrased binary preference statements.

### C: behaviorally revealed choice

No preference statement is given. Each identity instead makes two consistent choices, with offer order reversed, from which its binary evaluation can be inferred.

Each latent world has two counterfactual ownership variants. Identity labels, items, layout, queried identity, and query proposition remain fixed while the evaluations assigned to the two identities are swapped.

## Development history

The final protocol emerged from several failed or rejected approaches. Those failures are part of the methodological record rather than hidden preprocessing.

Notable development findings include:

- arbitrary A/B and X/Y answer labels produced strong verbalizer bias,
- direct Yes/No scoring was substantially more reliable,
- transitive multi-item ranking inference failed on this checkpoint,
- a single delimiter-token intervention was null,
- whole-prefix patching verified that the causal apparatus worked,
- an all-token selective-history patch was rejected after unequal subword lengths made token-wise replacement ill-defined,
- sentence-final punctuation provided a lexically matched contextual carrier,
- layer 5 was selected on 8 development B pairs,
- the carrier replicated on 16 untouched B activation-holdout pairs,
- the frozen B-derived carrier transferred to 24 development C pairs before the hard confirmatory freeze.

See `notes/` and the development result directories for the complete provenance trail.

## Paper and artifacts

Paper-oriented materials live under:

```text
paper/
```

Start with:

```text
paper/RESULTS_PACKAGE.md
```

The folder also contains:

- publication figures,
- figure source data,
- paper-ready tables,
- a LaTeX Results section,
- copied provenance summaries and the frozen manifest.

The final sprint manuscript should be traceable back to these files and the canonical outputs under `results/`.

## Code and data citation

For the sprint report:

```text
Code repository:
https://github.com/jessiacb/digital-minds-binding

Data / experimental artifacts:
Included in this repository under data/, results/, and paper/.
```

## Ethical scope

This repository studies causal attribution of binary evaluations inside a language model.

It does not provide evidence that the model experiences those evaluations, has welfare interests, is conscious, or possesses morally relevant subjective preferences. The work is intended as an upstream methodological contribution to separating **who is represented as evaluating what** from broader questions about AI welfare or moral status.

## LLM assistance

LLMs were used during literature review, adversarial design critique, coding, debugging, analysis, and manuscript drafting.

Experimental claims in the final report were checked against frozen scripts, manifests, and result files. The confirmatory sequence was frozen before final execution, and no layer, carrier, mask, threshold, or bootstrap-unit tuning was performed using confirmatory C mechanism results.
