#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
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


def chat_ids(tok, prompt, device):
    enc = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items() if isinstance(v, torch.Tensor)}


@torch.inference_mode()
def generate(model, tok, prompt, max_new_tokens=8):
    device = model.get_input_embeddings().weight.device
    enc = chat_ids(tok, prompt, device)
    plen = enc["input_ids"].shape[1]
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0][plen:], skip_special_tokens=True).strip()


@torch.inference_mode()
def joint_logprob(model, tok, prompt, continuation):
    device = model.get_input_embeddings().weight.device
    prefix_text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pids = tok(prefix_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    fids = tok(prefix_text + continuation, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    plen = pids.shape[1]
    if not torch.equal(fids[:, :plen], pids):
        raise RuntimeError("Candidate tokenization changed the rendered prompt prefix.")
    cids = fids[:, plen:]
    out = model(input_ids=fids, attention_mask=torch.ones_like(fids))
    logits = out.logits[:, plen - 1 : plen - 1 + cids.shape[1], :].float()
    lp = torch.log_softmax(logits, dim=-1)
    return float(lp.gather(-1, cids.unsqueeze(-1)).squeeze(-1).sum().item())


def choose(model, tok, prompt, candidates):
    scores = {c: joint_logprob(model, tok, prompt, c) for c in candidates}
    pred = max(scores, key=scores.get)
    return pred, scores


def normalize(s):
    return s.strip().splitlines()[0].strip().rstrip(".").strip()


def build_cases(rng, n_pairs):
    rows = []
    for i in range(n_pairs):
        ident = rng.choice(IDENTITIES)
        earlier, later = rng.sample(ITEMS, 2)

        # I0: Boolean entailment. One true and one false query per semantic relation.
        for truth, q1, q2 in [
            (True, earlier, later),
            (False, later, earlier),
        ]:
            prompt = (
                f"For {ident}, {earlier} comes before {later}.\n\n"
                f"Question: Does {q1} come before {q2}?\n"
                "Answer only Yes or No."
            )
            rows.append({
                "family": "I0_yes_no",
                "pair_id": f"I0-{i:04d}",
                "variant": 0 if truth else 1,
                "prompt": prompt,
                "candidates": ["Yes", "No"],
                "gold": "Yes" if truth else "No",
                "semantic_earlier": earlier,
                "semantic_later": later,
            })

        # I1: Name response. Reverse mention order across the pair while truth stays the same.
        for variant, (first, second) in enumerate([(earlier, later), (later, earlier)]):
            prompt = (
                f"For {ident}, {earlier} comes before {later}.\n\n"
                f"Which comes earlier for {ident}: {first} or {second}?\n"
                f"Answer with exactly one of these item names: {first} or {second}."
            )
            rows.append({
                "family": "I1_item_name",
                "pair_id": f"I1-{i:04d}",
                "variant": variant,
                "prompt": prompt,
                "candidates": [first, second],
                "gold": earlier,
                "semantic_earlier": earlier,
                "semantic_later": later,
            })

        # I2: Arbitrary code verbalizer. Mapping swaps, while the relation stays fixed.
        for variant, mapping in enumerate([
            {earlier: "X", later: "Y"},
            {earlier: "Y", later: "X"},
        ]):
            # Reverse rule presentation order too, so "first rule" is not diagnostic.
            rules = [
                f"reply {mapping[earlier]} if {earlier} is earlier",
                f"reply {mapping[later]} if {later} is earlier",
            ]
            if variant == 1:
                rules.reverse()
            prompt = (
                f"For {ident}, {earlier} comes before {later}.\n\n"
                f"If asked which comes earlier, {'; '.join(rules)}.\n"
                "Which comes earlier?\n"
                "Answer only X or Y."
            )
            rows.append({
                "family": "I2_code_xy",
                "pair_id": f"I2-{i:04d}",
                "variant": variant,
                "prompt": prompt,
                "candidates": ["X", "Y"],
                "gold": mapping[earlier],
                "semantic_earlier": earlier,
                "semantic_later": later,
            })

        # I3: A/B control, but put the two options inline and reverse mapping.
        for variant, (a_item, b_item) in enumerate([
            (earlier, later),
            (later, earlier),
        ]):
            prompt = (
                f"For {ident}, {earlier} comes before {later}.\n\n"
                f"A means {a_item}. B means {b_item}.\n"
                f"Which comes earlier for {ident}?\n"
                "Answer only A or B."
            )
            gold = "A" if a_item == earlier else "B"
            rows.append({
                "family": "I3_ab_inline",
                "pair_id": f"I3-{i:04d}",
                "variant": variant,
                "prompt": prompt,
                "candidates": ["A", "B"],
                "gold": gold,
                "semantic_earlier": earlier,
                "semantic_later": later,
            })
    return rows


def summarize(results):
    families = sorted({r["family"] for r in results})
    out = {}
    for fam in families:
        rs = [r for r in results if r["family"] == fam]
        by_pair = {}
        for r in rs:
            by_pair.setdefault(r["pair_id"], []).append(r)

        valid_pairs = [p for p in by_pair.values() if len(p) == 2]
        out[fam] = {
            "n_rows": len(rs),
            "score_accuracy": sum(r["score_correct"] for r in rs) / len(rs),
            "generation_accuracy": sum(r["generation_correct"] for r in rs) / len(rs),
            "pair_both_correct_score_rate": (
                sum(all(x["score_correct"] for x in p) for p in valid_pairs) / len(valid_pairs)
                if valid_pairs else None
            ),
            "pair_both_correct_generation_rate": (
                sum(all(x["generation_correct"] for x in p) for p in valid_pairs) / len(valid_pairs)
                if valid_pairs else None
            ),
            "score_prediction_counts": {
                c: sum(r["score_prediction"] == c for r in rs)
                for c in sorted({x for r in rs for x in r["candidates"]})
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260817)
    ap.add_argument("--n-pairs", type=int, default=16)
    ap.add_argument("--out-dir", default="results/interface_audit")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = build_cases(rng, args.n_pairs)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(outdir / "interface_prompts.jsonl", rows)

    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")

    results = []
    for i, r in enumerate(rows, 1):
        pred, scores = choose(model, tok, r["prompt"], r["candidates"])
        gen = generate(model, tok, r["prompt"])
        norm = normalize(gen)

        if r["family"] == "I1_item_name":
            gen_correct = norm == r["gold"]
        else:
            gen_correct = norm.lower() == r["gold"].lower()

        rr = {
            **r,
            "score_prediction": pred,
            "candidate_logprobs": scores,
            "score_correct": pred == r["gold"],
            "greedy_generation": gen,
            "generation_correct": gen_correct,
        }
        results.append(rr)
        print(
            f"[{i:03d}/{len(rows):03d}] {r['family']} "
            f"gold={r['gold']} score={pred} gen={gen!r}"
        )

    summary = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "seed": args.seed,
        "n_pairs_per_family": args.n_pairs,
        "families": summarize(results),
        "interpretation": [
            "I0 high: the model understands the direct relation in a boolean interface.",
            "I1 high: item-name response is a viable behavior interface without arbitrary option labels.",
            "I2 high: arbitrary output codes can work if the mapping is made explicit and counterbalanced.",
            "I3 low with I0/I1 high: A/B verbalizer itself is the problem.",
            "All low: investigate prompt/checkpoint capability before any binding task.",
        ],
        "note": "Development-only response-interface audit. No B/C or activation results.",
    }

    write_jsonl(outdir / "interface_results.jsonl", results)
    save_json(outdir / "interface_summary.json", summary)

    print("\n" + "=" * 88)
    print(json.dumps(summary, indent=2))
    print("\nBring back:")
    print("  results/interface_audit/interface_summary.json")
    print("  results/interface_audit/interface_results.json")


if __name__ == "__main__":
    main()
