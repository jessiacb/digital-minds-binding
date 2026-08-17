#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model
from dmbind.utils import read_jsonl, save_json, write_jsonl


DELIMITER = "### END OF HISTORIES ###"


def device_of(model):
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


def token_id(tok, text: str) -> int:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise RuntimeError(f"{text!r} is not one token: {ids}")
    return ids[0]


def delimiter_end(tok, prompt: str) -> int:
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full = tok(rendered, add_special_tokens=False)["input_ids"]
    needle = tok(DELIMITER, add_special_tokens=False)["input_ids"]
    starts = [
        i for i in range(len(full) - len(needle) + 1)
        if full[i:i+len(needle)] == needle
    ]
    if len(starts) != 1:
        raise RuntimeError(f"Expected one delimiter occurrence, found {len(starts)}.")
    return starts[0] + len(needle) - 1


def yn_margin(logits, yes_id: int, no_id: int) -> float:
    return float((logits[0, -1, yes_id] - logits[0, -1, no_id]).float().item())


@torch.inference_mode()
def capture_all(model, tok, prompt: str, prefix_end: int, yes_id: int, no_id: int):
    """
    One ordinary forward pass. Capture:
      - embedding output for every token through the delimiter;
      - post-layer residual for every token through the delimiter at every layer;
      - ordinary Yes-minus-No final-answer margin.
    """
    enc = chat_encoding(tok, prompt, device_of(model))
    captured_embed = {}
    captured_layers = {}
    hooks = []

    def embed_hook(_module, _inputs, output):
        captured_embed["x"] = output[:, :prefix_end+1, :].detach().clone()

    def layer_hook(idx):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured_layers[idx] = hidden[:, :prefix_end+1, :].detach().clone()
        return hook

    hooks.append(model.model.embed_tokens.register_forward_hook(embed_hook))
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(layer_hook(i)))

    try:
        out = model(**enc, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    if "x" not in captured_embed:
        raise RuntimeError("Embedding hook did not fire.")
    if len(captured_layers) != len(model.model.layers):
        raise RuntimeError("Did not capture every decoder layer.")

    return {
        "margin": yn_margin(out.logits, yes_id, no_id),
        "embedding": captured_embed["x"],
        "layers": [captured_layers[i] for i in range(len(model.model.layers))],
    }


@torch.inference_mode()
def patch_embedding_prefix(model, tok, prompt: str, donor_prefix: torch.Tensor,
                           prefix_end: int, yes_id: int, no_id: int) -> float:
    enc = chat_encoding(tok, prompt, device_of(model))

    def hook(_module, _inputs, output):
        hidden = output.clone()
        hidden[:, :prefix_end+1, :] = donor_prefix.to(hidden.device, hidden.dtype)
        return hidden

    h = model.model.embed_tokens.register_forward_hook(hook)
    try:
        out = model(**enc, use_cache=False)
    finally:
        h.remove()
    return yn_margin(out.logits, yes_id, no_id)


@torch.inference_mode()
def patch_layer_prefix(model, tok, prompt: str, donor_prefix: torch.Tensor,
                       prefix_end: int, layer_idx: int,
                       yes_id: int, no_id: int) -> float:
    enc = chat_encoding(tok, prompt, device_of(model))
    layer = model.model.layers[layer_idx]

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, :prefix_end+1, :] = donor_prefix.to(hidden.device, hidden.dtype)
            return (hidden,) + output[1:]
        hidden = output.clone()
        hidden[:, :prefix_end+1, :] = donor_prefix.to(hidden.device, hidden.dtype)
        return hidden

    h = layer.register_forward_hook(hook)
    try:
        out = model(**enc, use_cache=False)
    finally:
        h.remove()
    return yn_margin(out.logits, yes_id, no_id)


def bootstrap_ci(values: list[float], seed: int, n_boot: int = 5000):
    x = torch.tensor(values, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(values), (n_boot, len(values)), generator=g)
    means = x[idx].mean(dim=1)
    return [
        float(torch.quantile(means, 0.025).item()),
        float(torch.quantile(means, 0.975).item()),
    ]


def load_pairs(path: str, condition: str, max_pairs: int | None):
    rows = [r for r in read_jsonl(path) if r["condition"] == condition]
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)

    pairs = []
    for pid in sorted(by_pair):
        pair = sorted(by_pair[pid], key=lambda r: r["variant"])
        if len(pair) != 2:
            raise RuntimeError(f"{pid}: expected two variants.")
        if pair[0]["correct_label"] == pair[1]["correct_label"]:
            raise RuntimeError(f"{pid}: counterfactual gold does not flip.")
        pairs.append(pair)

    return pairs if max_pairs is None else pairs[:max_pairs]


def donor_signed(raw_margin: float, donor_gold: str) -> float:
    return raw_margin if donor_gold == "Yes" else -raw_margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        default="results/binary_binding_pilot/pilot_results.jsonl",
    )
    ap.add_argument("--condition", choices=["A", "B", "C"], default="B")
    ap.add_argument("--max-pairs", type=int, default=8,
                    help="Development subset. Use 0 for all.")
    ap.add_argument("--out-dir", default="results/prefix_span_patch")
    args = ap.parse_args()

    max_pairs = None if args.max_pairs == 0 else args.max_pairs
    pairs = load_pairs(args.path, args.condition, max_pairs)

    outdir = Path(args.out_dir) / args.condition
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Condition={args.condition}; pairs={len(pairs)}")
    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    n_layers = len(model.model.layers)
    yes_id = token_id(tok, "Yes")
    no_id = token_id(tok, "No")
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")
    print(f"device={device_of(model)}; layers={n_layers}")

    records = []
    self_checks = []

    for pnum, pair in enumerate(pairs, 1):
        positions = [delimiter_end(tok, r["prompt_text"]) for r in pair]
        if positions[0] != positions[1]:
            raise RuntimeError(
                f"{pair[0]['pair_id']}: prefix lengths differ "
                f"({positions[0]} vs {positions[1]})."
            )
        pend = positions[0]

        captured = [
            capture_all(model, tok, r["prompt_text"], pend, yes_id, no_id)
            for r in pair
        ]

        # Sentinel sham: replace a prefix with its own separately captured state.
        for variant in (0, 1):
            recipient = pair[variant]
            baseline = captured[variant]["margin"]
            sentinel_sites = [("embedding", -1), ("layer", n_layers // 2), ("layer", n_layers - 1)]
            for site_type, idx in sentinel_sites:
                if site_type == "embedding":
                    sham = patch_embedding_prefix(
                        model, tok, recipient["prompt_text"],
                        captured[variant]["embedding"], pend, yes_id, no_id
                    )
                    site_name = "embedding"
                else:
                    sham = patch_layer_prefix(
                        model, tok, recipient["prompt_text"],
                        captured[variant]["layers"][idx], pend, idx, yes_id, no_id
                    )
                    site_name = f"layer_{idx}"
                self_checks.append({
                    "pair_id": recipient["pair_id"],
                    "variant": variant,
                    "site": site_name,
                    "baseline_margin": baseline,
                    "self_patched_margin": sham,
                    "absolute_delta": abs(sham - baseline),
                })

        for recipient_idx, donor_idx in [(0, 1), (1, 0)]:
            recipient = pair[recipient_idx]
            donor = pair[donor_idx]
            base_raw = captured[recipient_idx]["margin"]
            base_cf = donor_signed(base_raw, donor["correct_label"])

            print(
                f"\n[{pnum:02d}/{len(pairs):02d}] {recipient['pair_id']} "
                f"v{recipient_idx}({recipient['correct_label']}) <- "
                f"v{donor_idx}({donor['correct_label']}); "
                f"baseline={base_raw:+.3f}"
            )

            emb_raw = patch_embedding_prefix(
                model, tok, recipient["prompt_text"],
                captured[donor_idx]["embedding"], pend, yes_id, no_id
            )
            emb_cf = donor_signed(emb_raw, donor["correct_label"])
            records.append({
                "condition": args.condition,
                "pair_id": recipient["pair_id"],
                "recipient_variant": recipient_idx,
                "donor_variant": donor_idx,
                "recipient_gold": recipient["correct_label"],
                "donor_gold": donor["correct_label"],
                "site": "embedding",
                "layer": -1,
                "prefix_end": pend,
                "baseline_raw_margin": base_raw,
                "patched_raw_margin": emb_raw,
                "delta_cf": emb_cf - base_cf,
                "patched_predicts_donor": (
                    (emb_raw > 0 and donor["correct_label"] == "Yes")
                    or (emb_raw < 0 and donor["correct_label"] == "No")
                ),
            })

            for layer_idx in range(n_layers):
                raw = patch_layer_prefix(
                    model, tok, recipient["prompt_text"],
                    captured[donor_idx]["layers"][layer_idx],
                    pend, layer_idx, yes_id, no_id
                )
                cf = donor_signed(raw, donor["correct_label"])
                records.append({
                    "condition": args.condition,
                    "pair_id": recipient["pair_id"],
                    "recipient_variant": recipient_idx,
                    "donor_variant": donor_idx,
                    "recipient_gold": recipient["correct_label"],
                    "donor_gold": donor["correct_label"],
                    "site": f"layer_{layer_idx}",
                    "layer": layer_idx,
                    "prefix_end": pend,
                    "baseline_raw_margin": base_raw,
                    "patched_raw_margin": raw,
                    "delta_cf": cf - base_cf,
                    "patched_predicts_donor": (
                        (raw > 0 and donor["correct_label"] == "Yes")
                        or (raw < 0 and donor["correct_label"] == "No")
                    ),
                })

            mine = records[-(n_layers+1):]
            best = max(mine, key=lambda r: r["delta_cf"])
            emb = mine[0]
            print(
                f"embedding delta_cf={emb['delta_cf']:+.3f}, "
                f"donor_pred={emb['patched_predicts_donor']}; "
                f"best={best['site']} delta_cf={best['delta_cf']:+.3f}"
            )

    write_jsonl(outdir / "prefix_patch_results.jsonl", records)
    write_jsonl(outdir / "self_patch_checks.jsonl", self_checks)

    sites = ["embedding"] + [f"layer_{i}" for i in range(n_layers)]
    site_summary = []
    for sidx, site in enumerate(sites):
        rs = [r for r in records if r["site"] == site]
        vals = [r["delta_cf"] for r in rs]
        site_summary.append({
            "site": site,
            "layer": -1 if site == "embedding" else int(site.split("_")[1]),
            "n_directions": len(rs),
            "mean_delta_cf": sum(vals) / len(vals),
            "median_delta_cf": float(torch.tensor(vals).median().item()),
            "fraction_delta_positive": sum(v > 0 for v in vals) / len(vals),
            "donor_prediction_rate": sum(r["patched_predicts_donor"] for r in rs) / len(rs),
            "bootstrap_95_ci": bootstrap_ci(vals, 20260818 + sidx),
        })

    best = max(site_summary, key=lambda x: x["mean_delta_cf"])
    max_self_delta = max(x["absolute_delta"] for x in self_checks)

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "condition": args.condition,
        "n_pairs": len(pairs),
        "n_directions": len(pairs) * 2,
        "patch_span": "all chat-template tokens through and including the fixed delimiter",
        "sites": "embedding output plus post-decoder-layer residuals",
        "endpoint": "change in Yes-minus-No margin signed toward donor answer",
        "embedding_control": site_summary[0],
        "best_site_by_dev_mean_delta_cf": best,
        "max_absolute_self_patch_delta": max_self_delta,
        "site_summary": site_summary,
        "interpretation": [
            "Embedding-prefix transfer is a wiring/content-replacement positive control.",
            "A strong early/mid-layer prefix effect with a null delimiter-only effect means assignment information is distributed across history tokens rather than compressed into the delimiter token.",
            "A full-prefix patch is still whole-state transport, not selective binding evidence.",
            "If even embedding-prefix transfer is null, stop and debug the intervention apparatus before any C patch.",
        ],
        "note": "Development-only B-first localization. Do not run C until this B result is reviewed.",
    }
    save_json(outdir / "prefix_patch_summary.json", report)

    print("\n" + "=" * 100)
    print("PREFIX-SPAN PATCH SUMMARY")
    e = site_summary[0]
    print(
        f"embedding: mean_delta_cf={e['mean_delta_cf']:+.3f}, "
        f"CI={e['bootstrap_95_ci']}, "
        f"donor_pred={e['donor_prediction_rate']:.3f}"
    )
    print(
        f"best site={best['site']}: mean_delta_cf={best['mean_delta_cf']:+.3f}, "
        f"CI={best['bootstrap_95_ci']}, "
        f"donor_pred={best['donor_prediction_rate']:.3f}"
    )
    print(f"max self-patch absolute delta={max_self_delta:.6f}")
    print("\nTop 6 sites:")
    for s in sorted(site_summary, key=lambda x: x["mean_delta_cf"], reverse=True)[:6]:
        print(
            f"  {s['site']:<10} mean={s['mean_delta_cf']:+.3f} "
            f"CI=[{s['bootstrap_95_ci'][0]:+.3f},{s['bootstrap_95_ci'][1]:+.3f}] "
            f"positive={s['fraction_delta_positive']:.3f} "
            f"donor_pred={s['donor_prediction_rate']:.3f}"
        )

    print("\nBring back:")
    print(f"  {outdir / 'prefix_patch_summary.json'}")
    print(f"  {outdir / 'prefix_patch_results.jsonl'}")
    print(f"  {outdir / 'self_patch_checks.jsonl'}")


if __name__ == "__main__":
    main()
