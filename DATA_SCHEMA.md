# JSONL schema

One row is one member of one counterfactual pair in one condition.

For one latent world: 3 conditions x 2 ownership variants = 6 rows.

Required fields:

- `schema_version`
- `split`
- `world_id`
- `pair_id`
- `condition`
- `cf_variant`
- `seed`
- `identities`
- `items`
- `profiles.R0`, `profiles.R1`
- `assignment`
- `query_identity`
- `test_pair`
- `option_order`
- `correct_label`
- `history_layout`
- `demonstrations`
- `single_identity_demonstrations`
- `template_id`
- `delimiter`
- `prompt_text`
- `single_identity_prompt_text`

Within a `pair_id`, variants 0 and 1 must have identical identities, items, profiles, query identity, test pair, option order, condition, template, layout and post-delimiter text. They must differ in profile ownership and therefore the demonstrations and correct answer.

## Revealing a profile

Each six-item total order is shown through all five adjacent comparisons, shuffled. Example latent order:

```text
A > B > C > D > E > F
```

Demonstrations reveal:

```text
A > B
B > C
C > D
D > E
E > F
```

The final test pair is selected from pairs on which R0 and R1 disagree and must be non-adjacent in both profiles. Therefore the exact final comparison is never directly demonstrated.
