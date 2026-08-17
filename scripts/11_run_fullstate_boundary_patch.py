#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model
from dmbind.utils import read_jsonl, save_json, write_jsonl


DELIMITER = "### END OF HISTORIES ###"


def model_device(model):
    return model.get_input_embeddings().weight.device


def chat_encoding(tok, prompt: str, device):
    enc = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items() if isinstance(v, torch.Tensor)}


def single_token_id(tok, text: str) -> int:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise RuntimeError(
            f"Expected {text!r} to tokenize to exactly one token, got {ids}. "
            "Do not silently change the endpoint."
        )
    return ids[0]


def delimiter_end_position(tok, prompt: str) -> int:
    """
    Find the final token of the unique delimiter inside the chat-templated input.
    """
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_ids = tok(rendered, add_special_tokens=False)["input_ids"]
    delim_ids = tok(DELIMITER, add_special_tokens=False)["input_ids"]

    matches = []
    n = len(delim_ids)
    for i in range(len(full_ids) - n + 1):
        if full_ids[i:i+n] == delim_ids:
            matches.append(i)

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one delimiter token span, found {len(matches)}."
        )
    return matches[0] + n - 1


def raw_yes_no_margin_from_logits(logits, yes_id: int, no_id: int) -> float:
    return float((logits[0, -1, yes_id] - logits[0, -1, no_id]).float().item())


@torch.inference_mode()
def baseline_margin(model, tok, prompt: str, yes_id: int, no_id: int) -> float:
    device = model_device(model)
    enc = chat_encoding(tok, prompt, device)
    out = model(**enc, use_cache=False)
    return raw_yes_no_margin_from_logits(out.logits, yes_id, no_id)


@torch.inference_mode()
def capture_post_layer_states(model, tok, prompt: str, position: int) -> list[torch.Tensor]:
    """
    Capture the post-decoder-layer residual vector at `position` for every layer.
    Only one token vector per layer is retained.
    """
    device = model_device(model)
    enc = chat_encoding(tok, prompt, device)

    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer_idx] = hidden[:, position, :].detach().clone()
        return hook

    for idx, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(make_hook(idx)))

    try:
        model(**enc, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    if len(captured) != len(model.model.layers):
        raise RuntimeError(
            f"Captured {len(captured)} layers but model has {len(model.model.layers)}."
        )

    return [captured[i] for i in range(len(model.model.layers))]


@torch.inference_mode()
def patched_margin(
    model,
    tok,
    prompt: str,
    position: int,
    layer_idx: int,
    donor_state: torch.Tensor,
    yes_id: int,
    no_id: int,
) -> float:
    """
    Replace the post-layer residual at one delimiter token with the donor vector.
    This is a full-state localization intervention, not evidence of a selective
    binding subspace.
    """
    device = model_device(model)
    enc = chat_encoding(tok, prompt, device)
    layer = model.model.layers[layer_idx]

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, position, :] = donor_state.to(
                device=hidden.device, dtype=hidden.dtype
            )
            return (hidden,) + output[1:]
        hidden = output.clone()
        hidden[:, position, :] = donor_state.to(
            device=hidden.device, dtype=hidden.dtype
        )
        return hidden

    handle = layer.register_forward_hook(hook)
    try:
        out = model(**enc, use_cache=False)
    finally:
        handle.remove()

    return raw_yes_no_margin_from_logits(out.logits, yes_id, no_id)


def bootstrap_ci(values: list[float], seed: int = 20260818, n_boot: int = 5000):
    if not values:
        return [None, None]
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(values, dtype=torch.float64)
    n = len(values)
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    means = x[idx].mean(dim=1)
    lo = float(torch.quantile(means, 0.025).item())
    hi = float(torch.quantile(means, 0.975).item())
    return [lo, hi]


def select_pairs(rows, condition: str, max_pairs: int | None):
    source = [r for r in rows if r["condition"] == condition]
    by_pair = defaultdict(list)
    for r in source:
        by_pair[r["pair_id"]].append(r)

    pairs = []
    for pid in sorted(by_pair):
        pair = sorted(by_pair[pid], key=lambda r: r["variant"])
        if len(pair) != 2:
            raise RuntimeError(f"{pid}: expected two variants.")
        if pair[0]["correct_label"] == pair[1]["correct_label"]:
            raise RuntimeError(f"{pid}: gold label does not flip.")
        pairs.append(pair)

    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        default="results/binary_binding_pilot/pilot_results.jsonl",
    )
    ap.add_argument("--condition", choices=["A", "B", "C"], default="B")
    ap.add_argument(
        "--max-pairs",
        type=int,
        default=8,
        help="Use a small development subset first. Pass 0 for all pairs.",
    )
    ap.add_argument(
        "--out-dir",
        default="results/fullstate_boundary_patch",
    )
    args = ap.parse_args()

    rows = read_jsonl(args.path)
    max_pairs = None if args.max_pairs == 0 else args.max_pairs
    pairs = select_pairs(rows, args.condition, max_pairs)

    outdir = Path(args.out_dir) / args.condition
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Condition: {args.condition}")
    print(f"Counterfactual pairs: {len(pairs)}")
    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    device = model_device(model)
    n_layers = len(model.model.layers)
    yes_id = single_token_id(tok, "Yes")
    no_id = single_token_id(tok, "No")

    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")
    print(f"device={device}; layers={n_layers}; Yes token={yes_id}; No token={no_id}")

    records = []

    for pair_num, pair in enumerate(pairs, 1):
        a, b = pair
        positions = [
            delimiter_end_position(tok, a["prompt_text"]),
            delimiter_end_position(tok, b["prompt_text"]),
        ]
        if positions[0] != positions[1]:
            raise RuntimeError(
                f"{a['pair_id']}: delimiter position differs across variants "
                f"({positions[0]} vs {positions[1]})."
            )
        pos = positions[0]

        baselines = {
            0: baseline_margin(model, tok, a["prompt_text"], yes_id, no_id),
            1: baseline_margin(model, tok, b["prompt_text"], yes_id, no_id),
        }

        donor_states = {
            0: capture_post_layer_states(model, tok, a["prompt_text"], pos),
            1: capture_post_layer_states(model, tok, b["prompt_text"], pos),
        }

        for recipient_idx, donor_idx in [(0, 1), (1, 0)]:
            recipient = pair[recipient_idx]
            donor = pair[donor_idx]
            donor_sign = 1.0 if donor["correct_label"] == "Yes" else -1.0

            baseline_raw = baselines[recipient_idx]
            baseline_cf = donor_sign * baseline_raw

            print(
                f"\n[{pair_num:02d}/{len(pairs):02d}] {recipient['pair_id']} "
                f"recipient=v{recipient_idx}({recipient['correct_label']}) "
                f"<- donor=v{donor_idx}({donor['correct_label']}); "
                f"baseline raw margin={baseline_raw:+.3f}"
            )

            for layer_idx in range(n_layers):
                patched_raw = patched_margin(
                    model=model,
                    tok=tok,
                    prompt=recipient["prompt_text"],
                    position=pos,
                    layer_idx=layer_idx,
                    donor_state=donor_states[donor_idx][layer_idx],
                    yes_id=yes_id,
                    no_id=no_id,
                )
                patched_cf = donor_sign * patched_raw
                delta_cf = patched_cf - baseline_cf

                record = {
                    "condition": args.condition,
                    "pair_id": recipient["pair_id"],
                    "recipient_variant": recipient_idx,
                    "donor_variant": donor_idx,
                    "recipient_gold": recipient["correct_label"],
                    "donor_gold": donor["correct_label"],
                    "delimiter_position": pos,
                    "layer": layer_idx,
                    "baseline_raw_yes_minus_no": baseline_raw,
                    "patched_raw_yes_minus_no": patched_raw,
                    "baseline_counterfactual_margin": baseline_cf,
                    "patched_counterfactual_margin": patched_cf,
                    "delta_cf": delta_cf,
                    "patched_predicts_donor": (
                        (patched_raw > 0 and donor["correct_label"] == "Yes")
                        or (patched_raw < 0 and donor["correct_label"] == "No")
                    ),
                }
                records.append(record)

            layer_records = records[-n_layers:]
            best = max(layer_records, key=lambda r: r["delta_cf"])
            print(
                f"best layer this direction={best['layer']} "
                f"delta_cf={best['delta_cf']:+.3f} "
                f"donor-pred={best['patched_predicts_donor']}"
            )

    write_jsonl(outdir / "patch_results.jsonl", records)

    layer_summary = []
    for layer_idx in range(n_layers):
        rs = [r for r in records if r["layer"] == layer_idx]
        vals = [r["delta_cf"] for r in rs]
        mean_delta = sum(vals) / len(vals)
        ci = bootstrap_ci(vals, seed=20260818 + layer_idx)
        layer_summary.append({
            "layer": layer_idx,
            "n_directions": len(rs),
            "mean_delta_cf": mean_delta,
            "median_delta_cf": float(torch.tensor(vals).median().item()),
            "fraction_delta_positive": sum(v > 0 for v in vals) / len(vals),
            "donor_prediction_rate": sum(r["patched_predicts_donor"] for r in rs) / len(rs),
            "bootstrap_95_ci": ci,
        })

    best_layer = max(layer_summary, key=lambda x: x["mean_delta_cf"])

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "condition": args.condition,
        "n_pairs": len(pairs),
        "n_directions": len(pairs) * 2,
        "n_layers": n_layers,
        "site": "post-decoder-layer residual at final token of fixed delimiter",
        "intervention": "replace one delimiter-token residual vector with counterfactual donor vector",
        "endpoint": (
            "delta_cf = change in Yes-minus-No margin signed toward donor's "
            "counterfactual answer"
        ),
        "best_layer_by_dev_mean_delta_cf": best_layer,
        "layer_summary": layer_summary,
        "interpretation_limit": (
            "This is full-state localization only. A positive result does not "
            "establish a selective binding subspace; a null can mean the delimiter "
            "token is not the causal communication site."
        ),
        "note": (
            "Development-only activation localization. Run Condition B before C. "
            "Layer selection here must not use confirmatory test data."
        ),
    }
    save_json(outdir / "patch_summary.json", report)

    print("\n" + "=" * 100)
    print("FULL-STATE BOUNDARY PATCH SUMMARY")
    print(f"condition={args.condition}; pairs={len(pairs)}; directions={len(pairs)*2}")
    print(
        f"best dev layer={best_layer['layer']} "
        f"mean_delta_cf={best_layer['mean_delta_cf']:+.3f} "
        f"95% CI={best_layer['bootstrap_95_ci']} "
        f"positive_fraction={best_layer['fraction_delta_positive']:.3f} "
        f"donor_prediction_rate={best_layer['donor_prediction_rate']:.3f}"
    )
    print("\nTop 5 layers by mean delta_cf:")
    for s in sorted(layer_summary, key=lambda x: x["mean_delta_cf"], reverse=True)[:5]:
        print(
            f"  L{s['layer']:02d}: mean={s['mean_delta_cf']:+.3f}, "
            f"CI=[{s['bootstrap_95_ci'][0]:+.3f}, {s['bootstrap_95_ci'][1]:+.3f}], "
            f"positive={s['fraction_delta_positive']:.3f}, "
            f"donor_pred={s['donor_prediction_rate']:.3f}"
        )

    print("\nBring back:")
    print(f"  {outdir / 'patch_summary.json'}")
    print(f"  {outdir / 'patch_results.jsonl'}")


if __name__ == "__main__":
    main()
