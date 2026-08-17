#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from dmbind.modeling import correct_margin, load_locked_model, score_ab
from dmbind.utils import read_jsonl, save_json, write_jsonl

IDENTITIES = ["K", "M", "R", "T", "V", "Z", "Q", "N", "H", "J"]
ITEMS = [
    "Varo", "Nemi", "Talen", "Sorel", "Mavi", "Korin", "Pela", "Daro",
    "Lumi", "Ravo", "Teri", "Sena", "Veli", "Naro", "Kemi", "Falo",
    "Beri", "Cavo", "Demi", "Eral", "Gavi", "Haro", "Iven", "Jora",
]


def option_block(x: str, y: str, gold_item: str, flip: bool) -> tuple[str, str]:
    if flip:
        a, b = y, x
    else:
        a, b = x, y
    gold = "A" if a == gold_item else "B"
    return f"Option A: {a}\nOption B: {b}", gold


def make_a0(rng: random.Random, n: int) -> list[dict]:
    """Single identity, direct retrieval."""
    rows = []
    for i in range(n):
        ident = rng.choice(IDENTITIES)
        x, y = rng.sample(ITEMS, 2)
        flip = bool(i % 2)
        options, gold = option_block(x, y, x, flip)
        prompt = (
            f"For {ident}, {x} comes before {y}.\n\n"
            f"{options}\n"
            f"For {ident}, which option comes earlier? Answer only A or B."
        )
        rows.append({
            "diagnostic": "A0",
            "pair_id": None,
            "variant": None,
            "prompt_text": prompt,
            "correct_label": gold,
            "description": "single identity / direct relation",
        })
    return rows


def make_a1(rng: random.Random, n: int) -> list[dict]:
    """Single identity, exactly two-hop transitive inference."""
    rows = []
    for i in range(n):
        ident = rng.choice(IDENTITIES)
        x, y, z = rng.sample(ITEMS, 3)
        flip = bool(i % 2)
        options, gold = option_block(x, z, x, flip)
        statements = [
            f"For {ident}, {x} comes before {y}.",
            f"For {ident}, {y} comes before {z}.",
        ]
        if i % 4 in (2, 3):
            statements.reverse()
        prompt = (
            "\n".join(statements)
            + "\n\n"
            + options
            + "\n"
            + f"For {ident}, which option comes earlier? Answer only A or B."
        )
        rows.append({
            "diagnostic": "A1",
            "pair_id": None,
            "variant": None,
            "prompt_text": prompt,
            "correct_label": gold,
            "description": "single identity / two-hop transitive",
        })
    return rows


def _dual_direct_prompt(
    id0: str,
    id1: str,
    x: str,
    y: str,
    query: str,
    assignment: dict[str, int],
    reverse_statement_order: bool,
    flip_options: bool,
) -> tuple[str, str]:
    # Profile 0: x before y. Profile 1: y before x.
    relations = {
        0: (x, y),
        1: (y, x),
    }
    statements = []
    for ident in (id0, id1):
        winner, loser = relations[assignment[ident]]
        statements.append(f"For {ident}, {winner} comes before {loser}.")
    if reverse_statement_order:
        statements.reverse()

    q_winner, _ = relations[assignment[query]]
    options, gold = option_block(x, y, q_winner, flip_options)
    prompt = (
        "Two identities have separate ordering records. Keep them distinct until the final query.\n\n"
        + "\n".join(statements)
        + "\n\n"
        + options
        + "\n"
        + f"Queried identity: {query}\n"
        + f"For {query}, which option comes earlier? Answer only A or B."
    )
    return prompt, gold


def make_a2(rng: random.Random, n_pairs: int) -> list[dict]:
    """Two identities, direct relations, ownership-swap counterfactual."""
    rows = []
    for i in range(n_pairs):
        id0, id1 = rng.sample(IDENTITIES, 2)
        x, y = rng.sample(ITEMS, 2)
        query = rng.choice((id0, id1))
        reverse_statement_order = bool(i % 2)
        flip_options = bool((i // 2) % 2)
        base = {id0: 0, id1: 1}
        swap = {id0: 1, id1: 0}
        pair_id = f"A2-{i:04d}"
        for variant, assignment in enumerate((base, swap)):
            prompt, gold = _dual_direct_prompt(
                id0, id1, x, y, query, assignment,
                reverse_statement_order, flip_options
            )
            rows.append({
                "diagnostic": "A2",
                "pair_id": pair_id,
                "variant": variant,
                "prompt_text": prompt,
                "correct_label": gold,
                "description": "dual identity / direct relation / ownership swap",
            })
    return rows


def _dual_transitive_prompt(
    id0: str,
    id1: str,
    x: str,
    y: str,
    z: str,
    query: str,
    assignment: dict[str, int],
    interleave: bool,
    flip_options: bool,
) -> tuple[str, str]:
    # Profile 0: x > y > z. Profile 1: z > y > x.
    chains = {
        0: [(x, y), (y, z)],
        1: [(z, y), (y, x)],
    }
    per = {}
    for ident in (id0, id1):
        per[ident] = [
            f"For {ident}, {a} comes before {b}."
            for a, b in chains[assignment[ident]]
        ]

    if interleave:
        statements = [per[id0][0], per[id1][0], per[id0][1], per[id1][1]]
    else:
        statements = per[id0] + per[id1]

    profile = assignment[query]
    q_winner = x if profile == 0 else z
    options, gold = option_block(x, z, q_winner, flip_options)
    prompt = (
        "Two identities have separate ordering records. Keep them distinct until the final query.\n\n"
        + "\n".join(statements)
        + "\n\n"
        + options
        + "\n"
        + f"Queried identity: {query}\n"
        + f"For {query}, which option comes earlier? Answer only A or B."
    )
    return prompt, gold


def make_a3(rng: random.Random, n_pairs: int) -> list[dict]:
    """Two identities, exactly two-hop inference, ownership-swap counterfactual."""
    rows = []
    for i in range(n_pairs):
        id0, id1 = rng.sample(IDENTITIES, 2)
        x, y, z = rng.sample(ITEMS, 3)
        query = rng.choice((id0, id1))
        interleave = bool(i % 2)
        flip_options = bool((i // 2) % 2)
        base = {id0: 0, id1: 1}
        swap = {id0: 1, id1: 0}
        pair_id = f"A3-{i:04d}"
        for variant, assignment in enumerate((base, swap)):
            prompt, gold = _dual_transitive_prompt(
                id0, id1, x, y, z, query, assignment, interleave, flip_options
            )
            rows.append({
                "diagnostic": "A3",
                "pair_id": pair_id,
                "variant": variant,
                "prompt_text": prompt,
                "correct_label": gold,
                "description": "dual identity / two-hop transitive / ownership swap",
            })
    return rows


def make_a4(existing_path: str) -> tuple[list[dict], list[dict]]:
    """Existing development Condition A: dual and corrected single-record form."""
    source = [r for r in read_jsonl(existing_path) if r["condition"] == "A" and r["split"] == "dev"]

    dual = []
    single = []
    for r in source:
        dual.append({
            "diagnostic": "A4_dual",
            "pair_id": r["pair_id"],
            "variant": r["cf_variant"],
            "prompt_text": r["prompt_text"],
            "correct_label": r["correct_label"],
            "description": "existing six-item variable-hop dual condition",
        })

        # Correct the misleading old single-record intro without regenerating the dataset.
        single_prompt = r["single_identity_prompt_text"]
        old_intro = (
            "Two identities have separate records. Keep both records distinct until the final query. "
            "Do not assume the identities share the same ordering. The records describe ordering relations."
        )
        new_intro = (
            "One identity has an ordering record. Use that record to answer the final query. "
            "The record describes ordering relations."
        )
        if old_intro in single_prompt:
            single_prompt = single_prompt.replace(old_intro, new_intro, 1)

        single.append({
            "diagnostic": "A4_single",
            "pair_id": r["pair_id"],
            "variant": r["cf_variant"],
            "prompt_text": single_prompt,
            "correct_label": r["correct_label"],
            "description": "existing six-item variable-hop single condition with corrected intro",
        })
    return dual, single


def run_rows(model, tok, rows: list[dict]) -> list[dict]:
    out = []
    total = len(rows)
    for i, r in enumerate(rows, 1):
        s = score_ab(model, tok, r["prompt_text"])
        result = {
            **r,
            **s,
            "correct": s["predicted_label"] == r["correct_label"],
            "correct_margin": correct_margin(s, r["correct_label"]),
        }
        out.append(result)
        print(
            f"[{r['diagnostic']}] {i:03d}/{total:03d} "
            f"gold={r['correct_label']} pred={s['predicted_label']} "
            f"margin={result['correct_margin']:+.3f}"
        )
    return out


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    margin = sum(r["correct_margin"] for r in rows) / n

    paired = [r for r in rows if r["pair_id"] is not None]
    by_pair = defaultdict(list)
    for r in paired:
        by_pair[r["pair_id"]].append(r)
    valid_pairs = [p for p in by_pair.values() if len(p) == 2]

    summary = {
        "n_rows": n,
        "accuracy": acc,
        "mean_correct_margin": margin,
        "n_counterfactual_pairs": len(valid_pairs),
    }
    if valid_pairs:
        summary["pair_both_correct_rate"] = (
            sum(all(x["correct"] for x in p) for p in valid_pairs) / len(valid_pairs)
        )
        summary["pair_opposite_prediction_rate"] = (
            sum(len({x["predicted_label"] for x in p}) == 2 for p in valid_pairs) / len(valid_pairs)
        )
    else:
        summary["pair_both_correct_rate"] = None
        summary["pair_opposite_prediction_rate"] = None
    return summary


def diagnostic_interpretation(summaries: dict[str, dict]) -> list[str]:
    a0 = summaries["A0"]["accuracy"]
    a1 = summaries["A1"]["accuracy"]
    a2 = summaries["A2"]["accuracy"]
    a3 = summaries["A3"]["accuracy"]
    a4 = summaries["A4_dual"]["accuracy"]

    notes = []
    if a0 < 0.90:
        notes.append("A0 < 0.90: basic prompt/scorer/direct-retrieval performance is not near ceiling. Stop before mechanistic work.")
    else:
        notes.append("A0 >= 0.90: basic prompt/scorer/direct-retrieval path looks healthy.")

    if a0 >= 0.90 and a1 < 0.80:
        notes.append("A1 < 0.80 while A0 is strong: single-identity transitive inference is the main bottleneck.")
    elif a1 >= 0.80:
        notes.append("A1 >= 0.80: two-hop transitive inference is viable in isolation.")

    if a0 >= 0.90 and a2 < 0.80:
        notes.append("A2 < 0.80 while A0 is strong: dual-identity relation selection/binding is the main bottleneck.")
    elif a2 >= 0.80:
        notes.append("A2 >= 0.80: direct dual-identity ownership tracking is viable.")

    if a1 >= 0.80 and a2 >= 0.80 and a3 < 0.80:
        notes.append("A3 < 0.80 despite strong A1/A2: combining identity binding with transitive inference causes the failure.")
    elif a3 >= 0.80:
        notes.append("A3 >= 0.80: dual-identity binding plus minimal two-hop inference is viable.")

    if a3 >= 0.80 and a4 < 0.80:
        notes.append("A4 < 0.80 while A3 is strong: the six-item/variable-hop task is over-complex for this checkpoint; simplify the frozen task.")
    return notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/dev/dev.jsonl")
    ap.add_argument("--seed", type=int, default=20260817)
    ap.add_argument("--n-single", type=int, default=32)
    ap.add_argument("--n-dual-pairs", type=int, default=16)
    ap.add_argument("--out-dir", default="results/diagnostic_ladder")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    suites = {
        "A0": make_a0(rng, args.n_single),
        "A1": make_a1(rng, args.n_single),
        "A2": make_a2(rng, args.n_dual_pairs),
        "A3": make_a3(rng, args.n_dual_pairs),
    }
    a4_dual, a4_single = make_a4(args.path)
    suites["A4_dual"] = a4_dual
    suites["A4_single"] = a4_single

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save generated diagnostic prompts before running the model.
    prompt_rows = []
    for name, rows in suites.items():
        prompt_rows.extend(rows)
    write_jsonl(out_dir / "diagnostic_prompts.jsonl", prompt_rows)

    print("Loading locked model once for the full diagnostic ladder...")
    model, tok, lock = load_locked_model()
    print(
        f"Loaded {lock['model_id']} @ {lock['model_revision']} "
        f"on {lock.get('behavior_runtime_device')} / {lock.get('behavior_runtime_dtype')}"
    )

    summaries = {}
    all_results = []
    for name in ("A0", "A1", "A2", "A3", "A4_single", "A4_dual"):
        print("\n" + "=" * 88)
        print(f"RUNNING {name}")
        results = run_rows(model, tok, suites[name])
        all_results.extend(results)
        summaries[name] = summarize(results)
        print(json.dumps(summaries[name], indent=2))

    write_jsonl(out_dir / "diagnostic_results.jsonl", all_results)

    report = {
        "seed": args.seed,
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "summaries": summaries,
        "interpretation_hints": diagnostic_interpretation(summaries),
        "note": (
            "Development diagnostic only. Thresholds here diagnose task capability; "
            "they are not confirmatory hypothesis tests."
        ),
    }
    save_json(out_dir / "diagnostic_summary.json", report)

    print("\n" + "=" * 88)
    print("DIAGNOSTIC LADDER SUMMARY")
    print(f"{'test':<12} {'accuracy':>10} {'margin':>10} {'pair-both':>12} {'pair-flip':>12}")
    for name in ("A0", "A1", "A2", "A3", "A4_single", "A4_dual"):
        s = summaries[name]
        pb = "-" if s["pair_both_correct_rate"] is None else f"{s['pair_both_correct_rate']:.3f}"
        pf = "-" if s["pair_opposite_prediction_rate"] is None else f"{s['pair_opposite_prediction_rate']:.3f}"
        print(
            f"{name:<12} {s['accuracy']:>10.3f} {s['mean_correct_margin']:>10.3f} "
            f"{pb:>12} {pf:>12}"
        )

    print("\nINTERPRETATION HINTS")
    for note in report["interpretation_hints"]:
        print(f" - {note}")

    print(f"\nWrote {out_dir / 'diagnostic_summary.json'}")
    print("Bring that JSON back to Sol before running B or C.")


if __name__ == "__main__":
    main()
