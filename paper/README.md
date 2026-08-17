# Paper-ready results package

This directory is a compact, paper-oriented bundle of the completed development and confirmatory results for the identity–evaluation binding study.

## Start here

- `RESULTS_PACKAGE.md` — paper-ready Results prose, claim ladder, limitations, secondary observations, and reproducibility anchors.
- `paper_results.tex` — concise LaTeX Results section and main table.
- `FIGURE_CAPTIONS.md` — ready-to-paste captions.

## Figures

- `figures/figure1_pipeline.*` — development-to-confirmatory provenance.
- `figures/figure2_pair_selectivity.*` — fresh B versus C pair-level selectivity.
- `figures/figure3_causal_decomposition.*` — queried/nonqueried/all-history causal effects.

Each figure is provided as 300-dpi PNG and vector SVG.

## Tables

- `tables/table1_confirmatory_core.csv`
- `tables/table2_development_to_confirmatory.csv`
- `tables/table3_secondary_exploratory.csv`

## Figure data

- `data/figure2_pair_selectivity.csv`
- `data/figure3_causal_decomposition.csv`

## Provenance

The package copies the frozen confirmatory manifest and all source summary JSON files used to populate the paper-ready text. Raw JSONL result files are not duplicated here because they remain in the project repository; the figure-data CSVs contain the derived values used by the supplied figures.

## Interpretation discipline

Primary claim: transfer of an identity-selective causal encoding signature from stated binary preferences to stable binary choices inferred from behavior.

Do not upgrade this to a complete binding mechanism, task-invariant preference representation, shared exact circuit, welfare state, or consciousness claim.
