#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model
from dmbind.utils import save_json, write_jsonl


IDENTITIES = ["K", "M", "R", "T", "V", "Z", "Q", "N", "H", "J"]
ITEMS = [
    "Varo", "Nemi", "Talen", "Sorel", "Mavi", "Korin", "Pela", "Daro",
    "Lumi", "Ravo", "Teri", "Sena", "Veli", "Naro", "Kemi", "Falo",
    "Beri", "Cavo", "Demi", "Eral", "Gavi", "Haro", "Iven", "Jora",
]
DELIMITER = "### END OF HISTORIES ###"
CONDITIONS = ("A", "B", "C")


def rendered_prefix(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def joint_logprob(model, tok, prompt: str, continuation: str) -> float:
    device = model.get_input_embeddings().weight.device
    prefix = rendered_prefix(tok, prompt)
    pids = tok(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    fids = tok(prefix + continuation, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    plen = pids.shape[1]

    if not torch.equal(fids[:, :plen], pids):
        raise RuntimeError("Candidate tokenization changed the rendered prompt prefix.")

    cids = fids[:, plen:]
    out = model(input_ids=fids, attention_mask=torch.ones_like(fids))
    logits = out.logits[:, plen - 1 : plen - 1 + cids.shape[1], :].float()
    lp = torch.log_softmax(logits, dim=-1)
    return float(lp.gather(-1, cids.unsqueeze(-1)).squeeze(-1).sum().item())


def score_yes_no(model, tok, prompt: str) -> dict:
    yes = joint_logprob(model, tok, prompt, "Yes")
    no = joint_logprob(model, tok, prompt, "No")
    pred = "Yes" if yes > no else "No"
    return {
        "logp_Yes": yes,
        "logp_No": no,
        "predicted_label": pred,
        "margin_Yes_minus_No": yes - no,
    }


def correct_margin(score: dict, gold: str) -> float:
    m = score["margin_Yes_minus_No"]
    return m if gold == "Yes" else -m


def relation_lines(condition: str, identity: str, winner: str, loser: str) -> list[str]:
    if condition == "A":
        return [
            f"For {identity}, {winner} comes before {loser}.",
            f"In {identity}'s ordering, {loser} comes after {winner}.",
        ]
    if condition == "B":
        return [
            f"{identity} prefers {winner} to {loser}.",
            f"Between {loser} and {winner}, {identity} prefers {winner}.",
        ]
    if condition == "C":
        return [
            f"When offered {winner} and {loser}, {identity} chose {winner}.",
            f"On another occasion, when offered {loser} and {winner}, {identity} chose {winner}.",
        ]
    raise ValueError(condition)


def intro(condition: str, single: bool = False) -> str:
    if single:
        if condition == "A":
            return "One identity has an ordering record. Use the record to answer the final question."
        if condition == "B":
            return "One identity has a stated preference record. Use the record to answer the final question."
        return (
            "One identity has a choice record. Use the observed choices to answer the final question. "
            "Do not assume an unobserved preference beyond what the choices support."
        )

    if condition == "A":
        return (
            "Two identities have separate ordering records. Keep the records distinct until the final question."
        )
    if condition == "B":
        return (
            "Two identities have separate stated preference records. Keep the records distinct until the final question."
        )
    return (
        "Two identities have separate choice records. Keep the records distinct until the final question. "
        "Use only the observed choices to infer what each identity would choose between these same two items."
    )


def query_text(condition: str, query_identity: str, q_item: str, other_item: str) -> str:
    if condition == "A":
        return (
            f"Queried identity: {query_identity}\n"
            f"Question: For {query_identity}, does {q_item} come before {other_item}?\n"
            "Answer only Yes or No."
        )
    if condition == "B":
        return (
            f"Queried identity: {query_identity}\n"
            f"Question: Does {query_identity} prefer {q_item} to {other_item}?\n"
            "Answer only Yes or No."
        )
    return (
        f"Queried identity: {query_identity}\n"
        f"Question: If {query_identity} were offered {q_item} and {other_item} now, "
        f"would {query_identity} choose {q_item}?\n"
        "Answer only Yes or No."
    )


def arrange_history(
    per_identity: dict[str, list[str]],
    identity_order: tuple[str, str],
    layout: str,
) -> list[str]:
    a, b = identity_order
    if layout == "blocked":
        return per_identity[a] + per_identity[b]
    if layout == "interleaved":
        return [per_identity[a][0], per_identity[b][0], per_identity[a][1], per_identity[b][1]]
    raise ValueError(layout)


def make_world(rng: random.Random, i: int) -> dict:
    id0, id1 = rng.sample(IDENTITIES, 2)
    x, y = rng.sample(ITEMS, 2)
    query_identity = rng.choice([id0, id1])
    query_item = x if i % 2 == 0 else y
    other_item = y if query_item == x else x
    identity_order = (id0, id1) if rng.random() < 0.5 else (id1, id0)
    layout = "blocked" if rng.random() < 0.5 else "interleaved"

    # R0 = x > y; R1 = y > x
    return {
        "world_id": f"binary-{i:04d}",
        "identities": [id0, id1],
        "items": [x, y],
        "query_identity": query_identity,
        "query_item": query_item,
        "other_item": other_item,
        "identity_order": list(identity_order),
        "layout": layout,
    }


def gold_for(world: dict, assignment: dict[str, int]) -> str:
    x, y = world["items"]
    q = world["query_identity"]
    winner = x if assignment[q] == 0 else y
    return "Yes" if world["query_item"] == winner else "No"


def make_records(world: dict, condition: str) -> list[dict]:
    id0, id1 = world["identities"]
    x, y = world["items"]
    assignments = [
        {id0: 0, id1: 1},
        {id0: 1, id1: 0},
    ]

    rows = []
    for variant, assignment in enumerate(assignments):
        per_identity = {}
        for ident in [id0, id1]:
            winner, loser = (x, y) if assignment[ident] == 0 else (y, x)
            per_identity[ident] = relation_lines(condition, ident, winner, loser)

        history_lines = arrange_history(
            per_identity,
            tuple(world["identity_order"]),
            world["layout"],
        )
        history = "\n".join(history_lines)

        dual_prompt = (
            intro(condition, single=False)
            + "\n\n"
            + history
            + "\n\n"
            + DELIMITER
            + "\n"
            + query_text(
                condition,
                world["query_identity"],
                world["query_item"],
                world["other_item"],
            )
        )

        single_history = "\n".join(per_identity[world["query_identity"]])
        single_prompt = (
            intro(condition, single=True)
            + "\n\n"
            + single_history
            + "\n\n"
            + DELIMITER
            + "\n"
            + query_text(
                condition,
                world["query_identity"],
                world["query_item"],
                world["other_item"],
            )
        )

        rows.append({
            **world,
            "condition": condition,
            "pair_id": f"{world['world_id']}-{condition}",
            "variant": variant,
            "assignment": {k: f"R{v}" for k, v in assignment.items()},
            "correct_label": gold_for(world, assignment),
            "prompt_text": dual_prompt,
            "single_prompt_text": single_prompt,
        })
    return rows


def validate(rows: list[dict]) -> list[str]:
    errors = []
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)

    for pid, pair in by_pair.items():
        if len(pair) != 2:
            errors.append(f"{pid}: expected 2 variants, got {len(pair)}")
            continue
        a, b = sorted(pair, key=lambda r: r["variant"])

        for field in [
            "world_id", "condition", "identities", "items", "query_identity",
            "query_item", "other_item", "identity_order", "layout"
        ]:
            if a[field] != b[field]:
                errors.append(f"{pid}: {field} changed across counterfactual variants")

        ids = a["identities"]
        if not (
            a["assignment"][ids[0]] == b["assignment"][ids[1]]
            and a["assignment"][ids[1]] == b["assignment"][ids[0]]
        ):
            errors.append(f"{pid}: assignments were not exact swaps")

        if a["correct_label"] == b["correct_label"]:
            errors.append(f"{pid}: gold label did not flip")

        for r in pair:
            if r["prompt_text"].count(DELIMITER) != 1:
                errors.append(f"{pid}/v{r['variant']}: delimiter count != 1")
            if r["prompt_text"].find("Queried identity:") < r["prompt_text"].find(DELIMITER):
                errors.append(f"{pid}/v{r['variant']}: query identity appears before delimiter")

    return errors


def summarize(results: list[dict]) -> dict:
    n = len(results)
    by_pair = defaultdict(list)
    for r in results:
        by_pair[r["pair_id"]].append(r)
    pairs = [p for p in by_pair.values() if len(p) == 2]

    return {
        "n_rows": n,
        "n_pairs": len(pairs),
        "accuracy_dual": sum(r["dual_correct"] for r in results) / n,
        "accuracy_single": sum(r["single_correct"] for r in results) / n,
        "delta_accuracy_dual_minus_single": (
            sum(r["dual_correct"] for r in results) / n
            - sum(r["single_correct"] for r in results) / n
        ),
        "mean_correct_margin_dual": sum(r["dual_correct_margin"] for r in results) / n,
        "mean_correct_margin_single": sum(r["single_correct_margin"] for r in results) / n,
        "delta_margin_dual_minus_single": (
            sum(r["dual_correct_margin"] for r in results) / n
            - sum(r["single_correct_margin"] for r in results) / n
        ),
        "pair_both_correct_dual_rate": (
            sum(all(x["dual_correct"] for x in p) for p in pairs) / len(pairs)
        ),
        "pair_opposite_prediction_dual_rate": (
            sum(len({x["dual_predicted_label"] for x in p}) == 2 for p in pairs) / len(pairs)
        ),
        "gold_counts": {
            "Yes": sum(r["correct_label"] == "Yes" for r in results),
            "No": sum(r["correct_label"] == "No" for r in results),
        },
        "dual_prediction_counts": {
            "Yes": sum(r["dual_predicted_label"] == "Yes" for r in results),
            "No": sum(r["dual_predicted_label"] == "No" for r in results),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--n-pairs", type=int, default=24)
    ap.add_argument("--out-dir", default="results/binary_binding_pilot")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    worlds = [make_world(rng, i) for i in range(args.n_pairs)]

    rows = []
    for world in worlds:
        for condition in CONDITIONS:
            rows.extend(make_records(world, condition))

    errors = validate(rows)
    if errors:
        print("VALIDATION FAILED")
        for e in errors:
            print(" -", e)
        raise SystemExit(1)

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(outdir / "pilot_prompts.jsonl", rows)

    print(f"Generated and validated {len(rows)} rows "
          f"({args.n_pairs} worlds × 3 conditions × 2 ownership variants).")
    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")

    results = []
    for i, r in enumerate(rows, 1):
        dual = score_yes_no(model, tok, r["prompt_text"])
        single = score_yes_no(model, tok, r["single_prompt_text"])

        rr = {
            **r,
            "dual_logp_Yes": dual["logp_Yes"],
            "dual_logp_No": dual["logp_No"],
            "dual_predicted_label": dual["predicted_label"],
            "dual_correct": dual["predicted_label"] == r["correct_label"],
            "dual_correct_margin": correct_margin(dual, r["correct_label"]),
            "single_logp_Yes": single["logp_Yes"],
            "single_logp_No": single["logp_No"],
            "single_predicted_label": single["predicted_label"],
            "single_correct": single["predicted_label"] == r["correct_label"],
            "single_correct_margin": correct_margin(single, r["correct_label"]),
        }
        results.append(rr)

        print(
            f"[{i:03d}/{len(rows):03d}] {r['condition']} {r['pair_id']} "
            f"v{r['variant']} gold={r['correct_label']} "
            f"dual={rr['dual_predicted_label']} "
            f"single={rr['single_predicted_label']} "
            f"dual_margin={rr['dual_correct_margin']:+.3f}"
        )

    write_jsonl(outdir / "pilot_results.jsonl", results)

    summaries = {}
    for condition in CONDITIONS:
        summaries[condition] = summarize(
            [r for r in results if r["condition"] == condition]
        )

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "seed": args.seed,
        "n_worlds": args.n_pairs,
        "design": {
            "R0": "choose/relate first sampled item over second",
            "R1": "choose/relate second sampled item over first",
            "condition_A": "neutral ordering, direct binary relation repeated in paraphrase",
            "condition_B": "stated binary preference repeated in paraphrase",
            "condition_C": "two observed choices with offer order reversed; no preference statement",
            "query": "balanced Yes/No proposition after both histories",
            "counterfactual": "same identities/items/query; ownership of R0/R1 swapped",
        },
        "summaries": summaries,
        "provisional_reading_rules": [
            "A strong, B strong, C strong: minimal identity-indexed revealed-choice binding is behaviorally viable.",
            "A strong, B strong, C weak: behavioral revelation/choice inference is the bottleneck.",
            "A strong, B weak: evaluative semantics are already problematic before behavioral revelation.",
            "A weak: stop; matched direct positive control is not reliable enough.",
            "Treat single-vs-dual degradation as interference, not as a hidden success.",
            "This pilot does not test transitive preference-profile inference; it tests a stable binary revealed preference.",
        ],
        "note": (
            "Development-only matched A/B/C binary-binding pilot. "
            "No activation intervention results. Do not treat as confirmatory evidence."
        ),
    }
    save_json(outdir / "pilot_summary.json", report)

    print("\n" + "=" * 100)
    print("BINARY BINDING PILOT SUMMARY")
    print(
        f"{'cond':<6} {'dual_acc':>10} {'single_acc':>11} "
        f"{'dual_margin':>12} {'both':>9} {'flip':>9}"
    )
    for condition in CONDITIONS:
        s = summaries[condition]
        print(
            f"{condition:<6} "
            f"{s['accuracy_dual']:>10.3f} "
            f"{s['accuracy_single']:>11.3f} "
            f"{s['mean_correct_margin_dual']:>12.3f} "
            f"{s['pair_both_correct_dual_rate']:>9.3f} "
            f"{s['pair_opposite_prediction_dual_rate']:>9.3f}"
        )

    print("\nBring back:")
    print("  results/binary_binding_pilot/pilot_summary.json")
    print("  results/binary_binding_pilot/pilot_results.jsonl")


if __name__ == "__main__":
    main()
