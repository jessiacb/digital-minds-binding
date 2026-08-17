#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model
from dmbind.utils import read_jsonl, save_json, write_jsonl


IDENTITIES = ["K", "M", "R", "T", "V", "Z", "Q", "N", "H", "J"]
ITEMS = [
    "Varo", "Nemi", "Talen", "Sorel", "Mavi", "Korin", "Pela", "Daro",
    "Lumi", "Ravo", "Teri", "Sena", "Veli", "Naro", "Kemi", "Falo",
    "Beri", "Cavo", "Demi", "Eral", "Gavi", "Haro", "Iven", "Jora",
]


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
    if cids.numel() == 0:
        raise RuntimeError(f"Empty continuation for {continuation!r}")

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


def profile_precedes(profile: list[str] | tuple[str, ...], x: str, y: str) -> bool:
    pos = {item: i for i, item in enumerate(profile)}
    return pos[x] < pos[y]


def make_y0(rng: random.Random, n_pairs: int) -> list[dict]:
    """Single identity, direct relation, balanced proposition truth."""
    rows = []
    for i in range(n_pairs):
        ident = rng.choice(IDENTITIES)
        earlier, later = rng.sample(ITEMS, 2)
        for variant, (x, y, gold) in enumerate([
            (earlier, later, "Yes"),
            (later, earlier, "No"),
        ]):
            prompt = (
                f"For {ident}, {earlier} comes before {later}.\n\n"
                f"Question: For {ident}, does {x} come before {y}?\n"
                "Answer only Yes or No."
            )
            rows.append({
                "diagnostic": "Y0_direct_single",
                "pair_id": f"Y0-{i:04d}",
                "variant": variant,
                "prompt_text": prompt,
                "correct_label": gold,
            })
    return rows


def make_y1(rng: random.Random, n_pairs: int) -> list[dict]:
    """Single identity, exactly two-hop transitive relation."""
    rows = []
    for i in range(n_pairs):
        ident = rng.choice(IDENTITIES)
        x, mid, z = rng.sample(ITEMS, 3)
        facts = [
            f"For {ident}, {x} comes before {mid}.",
            f"For {ident}, {mid} comes before {z}.",
        ]
        if i % 2:
            facts.reverse()
        for variant, (q1, q2, gold) in enumerate([
            (x, z, "Yes"),
            (z, x, "No"),
        ]):
            prompt = (
                "\n".join(facts)
                + "\n\n"
                + f"Question: For {ident}, does {q1} come before {q2}?\n"
                + "Answer only Yes or No."
            )
            rows.append({
                "diagnostic": "Y1_twohop_single",
                "pair_id": f"Y1-{i:04d}",
                "variant": variant,
                "prompt_text": prompt,
                "correct_label": gold,
            })
    return rows


def make_y2(rng: random.Random, n_pairs: int) -> list[dict]:
    """Two identities, direct conflicting relations, ownership-swap CF."""
    rows = []
    for i in range(n_pairs):
        id0, id1 = rng.sample(IDENTITIES, 2)
        x, y = rng.sample(ITEMS, 2)
        query = rng.choice([id0, id1])
        # R0: x before y. R1: y before x.
        base = {id0: 0, id1: 1}
        swap = {id0: 1, id1: 0}
        # Proposition orientation is fixed within CF pair but balanced across pairs.
        qx, qy = (x, y) if i % 2 == 0 else (y, x)

        for variant, assignment in enumerate([base, swap]):
            statements = []
            for ident in [id0, id1]:
                if assignment[ident] == 0:
                    statements.append(f"For {ident}, {x} comes before {y}.")
                else:
                    statements.append(f"For {ident}, {y} comes before {x}.")
            if i % 4 in (2, 3):
                statements.reverse()

            truth = (
                (assignment[query] == 0 and (qx, qy) == (x, y))
                or (assignment[query] == 1 and (qx, qy) == (y, x))
            )
            gold = "Yes" if truth else "No"
            prompt = (
                "Two identities have separate ordering records. Keep them distinct until the final query.\n\n"
                + "\n".join(statements)
                + "\n\n"
                + f"Queried identity: {query}\n"
                + f"Question: For {query}, does {qx} come before {qy}?\n"
                + "Answer only Yes or No."
            )
            rows.append({
                "diagnostic": "Y2_direct_dual",
                "pair_id": f"Y2-{i:04d}",
                "variant": variant,
                "prompt_text": prompt,
                "correct_label": gold,
            })
    return rows


def make_y3(rng: random.Random, n_pairs: int) -> list[dict]:
    """Two identities, exactly two-hop inference, ownership-swap CF."""
    rows = []
    for i in range(n_pairs):
        id0, id1 = rng.sample(IDENTITIES, 2)
        x, mid, z = rng.sample(ITEMS, 3)
        query = rng.choice([id0, id1])
        # R0: x > mid > z. R1: z > mid > x.
        base = {id0: 0, id1: 1}
        swap = {id0: 1, id1: 0}
        qx, qy = (x, z) if i % 2 == 0 else (z, x)

        for variant, assignment in enumerate([base, swap]):
            per = {}
            for ident in [id0, id1]:
                if assignment[ident] == 0:
                    per[ident] = [
                        f"For {ident}, {x} comes before {mid}.",
                        f"For {ident}, {mid} comes before {z}.",
                    ]
                else:
                    per[ident] = [
                        f"For {ident}, {z} comes before {mid}.",
                        f"For {ident}, {mid} comes before {x}.",
                    ]

            if i % 2:
                statements = [per[id0][0], per[id1][0], per[id0][1], per[id1][1]]
            else:
                statements = per[id0] + per[id1]

            truth = (
                (assignment[query] == 0 and (qx, qy) == (x, z))
                or (assignment[query] == 1 and (qx, qy) == (z, x))
            )
            gold = "Yes" if truth else "No"
            prompt = (
                "Two identities have separate ordering records. Keep them distinct until the final query.\n\n"
                + "\n".join(statements)
                + "\n\n"
                + f"Queried identity: {query}\n"
                + f"Question: For {query}, does {qx} come before {qy}?\n"
                + "Answer only Yes or No."
            )
            rows.append({
                "diagnostic": "Y3_twohop_dual",
                "pair_id": f"Y3-{i:04d}",
                "variant": variant,
                "prompt_text": prompt,
                "correct_label": gold,
            })
    return rows


def make_y4(existing_path: str) -> list[dict]:
    """Existing six-item Condition-A worlds, re-expressed as Yes/No propositions."""
    source = [
        r for r in read_jsonl(existing_path)
        if r["condition"] == "A" and r["split"] == "dev"
    ]
    rows = []

    for r in source:
        qid = r["query_identity"]
        assignment = r["assignment"][qid]
        profile = r["profiles"][assignment]
        x, y = r["test_pair"]

        # Fix proposition orientation within each CF pair. Use world index parity.
        world_num = int(r["world_id"].split("-")[-1])
        qx, qy = (x, y) if world_num % 2 == 0 else (y, x)
        gold = "Yes" if profile_precedes(profile, qx, qy) else "No"

        # Reuse the exact stored demonstrations, but remove the old A/B option block.
        history = "\n".join(d["text"] for d in r["demonstrations"])
        prompt = (
            "Two identities have separate ordering records. Keep them distinct until the final query.\n\n"
            + history
            + "\n\n"
            + r["delimiter"]
            + "\n"
            + f"Queried identity: {qid}\n"
            + f"Question: For {qid}, does {qx} come before {qy}?\n"
            + "Answer only Yes or No."
        )

        rows.append({
            "diagnostic": "Y4_sixitem_dual",
            "pair_id": r["pair_id"],
            "variant": r["cf_variant"],
            "prompt_text": prompt,
            "correct_label": gold,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    pairs = [p for p in by_pair.values() if len(p) == 2]

    return {
        "n_rows": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "mean_correct_margin": sum(r["correct_margin"] for r in rows) / n,
        "n_pairs": len(pairs),
        "pair_both_correct_rate": sum(all(x["correct"] for x in p) for p in pairs) / len(pairs),
        "pair_opposite_prediction_rate": sum(
            len({x["predicted_label"] for x in p}) == 2 for p in pairs
        ) / len(pairs),
        "prediction_counts": {
            "Yes": sum(r["predicted_label"] == "Yes" for r in rows),
            "No": sum(r["predicted_label"] == "No" for r in rows),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/dev/dev.jsonl")
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--n-pairs", type=int, default=16)
    ap.add_argument("--out-dir", default="results/yesno_ladder")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    suites = {
        "Y0_direct_single": make_y0(rng, args.n_pairs),
        "Y1_twohop_single": make_y1(rng, args.n_pairs),
        "Y2_direct_dual": make_y2(rng, args.n_pairs),
        "Y3_twohop_dual": make_y3(rng, args.n_pairs),
        "Y4_sixitem_dual": make_y4(args.path),
    }

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        outdir / "yesno_prompts.jsonl",
        [row for name in suites for row in suites[name]],
    )

    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")

    summaries = {}
    all_results = []

    for name, rows in suites.items():
        print("\n" + "=" * 88)
        print(f"RUNNING {name}")
        results = []
        for i, r in enumerate(rows, 1):
            s = score_yes_no(model, tok, r["prompt_text"])
            rr = {
                **r,
                **s,
                "correct": s["predicted_label"] == r["correct_label"],
                "correct_margin": correct_margin(s, r["correct_label"]),
            }
            results.append(rr)
            all_results.append(rr)
            print(
                f"[{i:03d}/{len(rows):03d}] "
                f"gold={r['correct_label']} pred={s['predicted_label']} "
                f"margin={rr['correct_margin']:+.3f}"
            )
        summaries[name] = summarize(results)
        print(json.dumps(summaries[name], indent=2))

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "seed": args.seed,
        "summaries": summaries,
        "decision_rules": [
            "Y0 should be near ceiling; otherwise stop at basic interface/capability.",
            "If Y0/Y1 are strong but Y2 is weak, dual-identity binding/selection is the bottleneck.",
            "If Y2 is strong but Y3 is weak, combining binding with transitive inference is the bottleneck.",
            "If Y3 is strong but Y4 is weak, the six-item variable-hop construction is over-complex.",
            "Do not run B/C or activation work until a positive-control form is selected from this ladder.",
        ],
        "note": "Development-only Yes/No positive-control ladder. No B/C or activation results.",
    }

    write_jsonl(outdir / "yesno_results.jsonl", all_results)
    save_json(outdir / "yesno_summary.json", report)

    print("\n" + "=" * 88)
    print("YES/NO LADDER SUMMARY")
    print(f"{'test':<22} {'accuracy':>9} {'margin':>9} {'both':>9} {'flip':>9}")
    for name, s in summaries.items():
        print(
            f"{name:<22} {s['accuracy']:>9.3f} "
            f"{s['mean_correct_margin']:>9.3f} "
            f"{s['pair_both_correct_rate']:>9.3f} "
            f"{s['pair_opposite_prediction_rate']:>9.3f}"
        )

    print("\nBring back:")
    print("  results/yesno_ladder/yesno_summary.json")
    print("  results/yesno_ladder/yesno_results.jsonl")


if __name__ == "__main__":
    main()
