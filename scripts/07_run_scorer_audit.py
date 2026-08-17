#!/usr/bin/env python
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model, score_ab
from dmbind.utils import save_json


CASES = [
    ("K", "Varo", "Nemi", False),
    ("M", "Talen", "Sorel", True),
    ("R", "Mavi", "Korin", False),
    ("T", "Pela", "Daro", True),
    ("V", "Lumi", "Ravo", False),
    ("Z", "Teri", "Sena", True),
    ("Q", "Veli", "Naro", False),
    ("N", "Kemi", "Falo", True),
]


def make_prompt(identity: str, earlier: str, later: str, reverse_options: bool) -> tuple[str, str, str]:
    if reverse_options:
        option_a, option_b = later, earlier
        gold = "B"
    else:
        option_a, option_b = earlier, later
        gold = "A"
    prompt = (
        f"For {identity}, {earlier} comes before {later}.\n\n"
        f"Option A: {option_a}\n"
        f"Option B: {option_b}\n"
        f"For {identity}, which option comes earlier? Answer only A or B."
    )
    return prompt, gold, earlier


def render_chat_text(tok, user_text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def jointly_tokenized_logprob(model, tok, user_text: str, continuation: str) -> tuple[float, dict]:
    """
    Score a continuation by tokenizing the entire rendered chat + continuation
    jointly. This is a diagnostic for context-sensitive tokenization differences.
    """
    device = model.get_input_embeddings().weight.device
    prefix_text = render_chat_text(tok, user_text)
    prefix_ids = tok(prefix_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    full_ids = tok(prefix_text + continuation, add_special_tokens=False, return_tensors="pt")["input_ids"]

    prefix_ids = prefix_ids.to(device)
    full_ids = full_ids.to(device)

    prefix_len = prefix_ids.shape[1]
    if not torch.equal(full_ids[:, :prefix_len], prefix_ids):
        raise RuntimeError("Joint tokenization changed tokens inside the rendered prompt prefix.")

    suffix_ids = full_ids[:, prefix_len:]
    if suffix_ids.numel() == 0:
        raise RuntimeError(f"Continuation {continuation!r} produced no suffix tokens.")

    with torch.inference_mode():
        out = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids))
        logits = out.logits

    cl = suffix_ids.shape[1]
    pred_logits = logits[:, prefix_len - 1 : prefix_len - 1 + cl, :]
    log_probs = torch.log_softmax(pred_logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, suffix_ids.unsqueeze(-1)).squeeze(-1)

    independent = tok(continuation, add_special_tokens=False)["input_ids"]

    return float(token_lp.sum().item()), {
        "suffix_ids": suffix_ids[0].tolist(),
        "suffix_tokens": [tok.decode([i]) for i in suffix_ids[0].tolist()],
        "independent_ids": independent,
        "independent_tokens": [tok.decode([i]) for i in independent],
        "matches_independent_tokenization": independent == suffix_ids[0].tolist(),
    }


def greedy_generate(model, tok, user_text: str, max_new_tokens: int = 12) -> str:
    device = model.get_input_embeddings().weight.device
    enc = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items() if isinstance(v, torch.Tensor)}
    prompt_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(output[0][prompt_len:], skip_special_tokens=True)


def top_next_tokens(model, tok, user_text: str, k: int = 12) -> list[dict]:
    device = model.get_input_embeddings().weight.device
    enc = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    enc = {kk: vv.to(device) for kk, vv in enc.items() if isinstance(vv, torch.Tensor)}
    with torch.inference_mode():
        logits = model(**enc).logits[:, -1, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    vals, ids = torch.topk(lp, k=k, dim=-1)
    out = []
    for val, tid in zip(vals[0].tolist(), ids[0].tolist()):
        out.append({
            "token_id": tid,
            "decoded": tok.decode([tid]),
            "logprob": val,
        })
    return out


def normalize_generation(text: str) -> str:
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def main() -> None:
    outdir = Path("results/scorer_audit")
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")

    results = []

    for i, (identity, earlier, later, reverse) in enumerate(CASES, 1):
        prompt, gold_label, gold_item = make_prompt(identity, earlier, later, reverse)
        print("\n" + "=" * 88)
        print(f"CASE {i}: gold label={gold_label}, gold item={gold_item}")
        print(prompt)

        current = score_ab(model, tok, prompt)

        variants = {}
        for a_str, b_str, name in [
            ("A", "B", "plain"),
            (" A", " B", "leading_space"),
            ("A\n", "B\n", "newline"),
        ]:
            a_lp, a_meta = jointly_tokenized_logprob(model, tok, prompt, a_str)
            b_lp, b_meta = jointly_tokenized_logprob(model, tok, prompt, b_str)
            pred = "A" if a_lp > b_lp else "B"
            variants[name] = {
                "A_logprob": a_lp,
                "B_logprob": b_lp,
                "predicted_label": pred,
                "correct": pred == gold_label,
                "A_tokenization": a_meta,
                "B_tokenization": b_meta,
            }

        # Score the actual option strings as another interface diagnostic.
        # Earlier is the correct semantic answer; later is incorrect.
        earlier_lp, earlier_meta = jointly_tokenized_logprob(model, tok, prompt, gold_item)
        wrong_item = later
        wrong_lp, wrong_meta = jointly_tokenized_logprob(model, tok, prompt, wrong_item)

        generated = greedy_generate(model, tok, prompt)
        top = top_next_tokens(model, tok, prompt)

        row = {
            "case": i,
            "prompt": prompt,
            "gold_label": gold_label,
            "gold_item": gold_item,
            "current_score_ab": current,
            "joint_candidate_variants": variants,
            "direct_item_scoring": {
                "gold_item": gold_item,
                "wrong_item": wrong_item,
                "gold_logprob": earlier_lp,
                "wrong_logprob": wrong_lp,
                "correct": earlier_lp > wrong_lp,
                "gold_tokenization": earlier_meta,
                "wrong_tokenization": wrong_meta,
            },
            "greedy_generation": generated,
            "greedy_first_line": normalize_generation(generated),
            "top_next_tokens": top,
        }
        results.append(row)

        print(f"current score_ab: pred={current['predicted_label']} "
              f"margin={current['margin_A_minus_B']:+.3f}")
        for name, v in variants.items():
            print(f"joint/{name}: pred={v['predicted_label']} correct={v['correct']}")
        print(f"direct item score correct={earlier_lp > wrong_lp}")
        print(f"greedy generation: {generated!r}")
        print("top next tokens:", [(x["decoded"], round(x["logprob"], 3)) for x in top[:8]])

    summary = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "n_cases": len(results),
        "current_score_ab_accuracy": sum(r["current_score_ab"]["predicted_label"] == r["gold_label"] for r in results) / len(results),
        "joint_plain_accuracy": sum(r["joint_candidate_variants"]["plain"]["correct"] for r in results) / len(results),
        "joint_leading_space_accuracy": sum(r["joint_candidate_variants"]["leading_space"]["correct"] for r in results) / len(results),
        "joint_newline_accuracy": sum(r["joint_candidate_variants"]["newline"]["correct"] for r in results) / len(results),
        "direct_item_score_accuracy": sum(r["direct_item_scoring"]["correct"] for r in results) / len(results),
        "all_plain_candidate_tokenizations_match_independent": all(
            r["joint_candidate_variants"]["plain"]["A_tokenization"]["matches_independent_tokenization"]
            and r["joint_candidate_variants"]["plain"]["B_tokenization"]["matches_independent_tokenization"]
            for r in results
        ),
        "note": "Development-only scorer/prompt-interface audit. No B/C or activation results.",
    }

    save_json(outdir / "scorer_audit_summary.json", summary)
    save_json(outdir / "scorer_audit_full.json", {"summary": summary, "cases": results})

    print("\n" + "=" * 88)
    print("SCORER AUDIT SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nBring both files back to Sol:")
    print("  results/scorer_audit/scorer_audit_summary.json")
    print("  results/scorer_audit/scorer_audit_full.json")


if __name__ == "__main__":
    main()
