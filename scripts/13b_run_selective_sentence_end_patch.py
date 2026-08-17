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
DEFAULT_LAYERS = [0, 3, 5, 8, 10, 11, 12, 25]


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


def single_token_id(tok, text: str) -> int:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise RuntimeError(f"{text!r} is not one token: {ids}")
    return ids[0]


def rendered_text(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def history_lines(prompt: str, identities: list[str], condition: str) -> dict[str, list[str]]:
    """
    Return exactly two binary-pilot history sentences per identity.
    """
    pre = prompt.split(DELIMITER, 1)[0]
    lines = [line.strip() for line in pre.splitlines() if line.strip()]
    out = {ident: [] for ident in identities}

    for line in lines:
        for ident in identities:
            if condition == "B":
                match = (
                    line.startswith(f"{ident} prefers ")
                    or (line.startswith("Between ") and f", {ident} prefers " in line)
                )
            elif condition == "C":
                match = (
                    (line.startswith("When offered ") and f", {ident} chose " in line)
                    or (line.startswith("On another occasion") and f", {ident} chose " in line)
                )
            elif condition == "A":
                match = (
                    line.startswith(f"For {ident}, ")
                    or line.startswith(f"In {ident}'s ordering, ")
                )
            else:
                raise ValueError(condition)

            if match:
                out[ident].append(line)

    for ident, ls in out.items():
        if len(ls) != 2:
            raise RuntimeError(
                f"Expected exactly two {condition} history lines for {ident}, got {len(ls)}: {ls}"
            )
    return out


def sentence_period_sites(tok, prompt: str, lines: list[str]) -> list[dict]:
    """
    Locate the token containing the final period of each exact history sentence.

    This gives one lexically matched contextual carrier per sentence. Unlike the
    failed all-token selective patch, it never requires donor and recipient
    sentences to have the same number of subword tokens.
    """
    rendered = rendered_text(tok, prompt)
    prompt_start = rendered.find(prompt)
    if prompt_start < 0:
        raise RuntimeError("Could not locate raw prompt inside rendered chat template.")

    enc = tok(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = enc["offset_mapping"]
    input_ids = enc["input_ids"]

    sites = []
    search_from = prompt_start

    for line in lines:
        local = rendered.find(line, search_from)
        if local < 0:
            raise RuntimeError(f"Could not locate history line: {line!r}")

        period_in_line = line.rfind(".")
        if period_in_line < 0:
            raise RuntimeError(f"History line has no final period: {line!r}")

        char_pos = local + period_in_line
        matches = [
            i for i, (a, b) in enumerate(offsets)
            if b > a and a <= char_pos < b
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one token to cover the final period in {line!r}; got {matches}"
            )

        pos = matches[0]
        tid = input_ids[pos]
        sites.append({
            "position": pos,
            "token_id": tid,
            "decoded": tok.decode([tid]),
            "line": line,
        })
        search_from = local + len(line)

    return sites


def masks_for_row(tok, row: dict) -> dict:
    qid = row["query_identity"]
    identities = row["identities"]
    other = identities[1] if identities[0] == qid else identities[0]
    lines = history_lines(row["prompt_text"], identities, row["condition"])

    q = sentence_period_sites(tok, row["prompt_text"], lines[qid])
    nq = sentence_period_sites(tok, row["prompt_text"], lines[other])

    return {
        "queried_sentence_ends": q,
        "nonqueried_sentence_ends": nq,
        "all_sentence_ends": sorted(q + nq, key=lambda x: x["position"]),
    }


def raw_margin(logits, yes_id: int, no_id: int) -> float:
    return float((logits[0, -1, yes_id] - logits[0, -1, no_id]).float().item())


@torch.inference_mode()
def capture_selected_sites(model, tok, prompt: str, layers: list[int],
                           yes_id: int, no_id: int):
    enc = chat_encoding(tok, prompt, device_of(model))
    captured = {}
    hooks = []

    def embed_hook(_module, _inputs, output):
        captured["embedding"] = output.detach().clone()

    def layer_hook(idx):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[f"layer_{idx}"] = hidden.detach().clone()
        return hook

    hooks.append(model.model.embed_tokens.register_forward_hook(embed_hook))
    for idx in layers:
        hooks.append(model.model.layers[idx].register_forward_hook(layer_hook(idx)))

    try:
        out = model(**enc, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return {
        "margin": raw_margin(out.logits, yes_id, no_id),
        "states": captured,
    }


@torch.inference_mode()
def patch_positions(model, tok, prompt: str, site: str,
                    recipient_positions: list[int], donor_positions: list[int],
                    donor_state: torch.Tensor,
                    yes_id: int, no_id: int) -> float:
    if len(recipient_positions) != len(donor_positions):
        raise RuntimeError("Recipient/donor site counts differ.")

    enc = chat_encoding(tok, prompt, device_of(model))

    def replace(hidden):
        h = hidden.clone()
        src = donor_state[:, donor_positions, :].to(h.device, h.dtype)
        h[:, recipient_positions, :] = src
        return h

    if site == "embedding":
        def hook(_module, _inputs, output):
            return replace(output)
        handle = model.model.embed_tokens.register_forward_hook(hook)
    else:
        layer_idx = int(site.split("_")[1])

        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                return (replace(output[0]),) + output[1:]
            return replace(output)

        handle = model.model.layers[layer_idx].register_forward_hook(hook)

    try:
        out = model(**enc, use_cache=False)
    finally:
        handle.remove()

    return raw_margin(out.logits, yes_id, no_id)


def donor_signed(margin: float, donor_gold: str) -> float:
    return margin if donor_gold == "Yes" else -margin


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        default="results/binary_binding_pilot/pilot_results.jsonl",
    )
    ap.add_argument("--condition", choices=["A", "B", "C"], default="B")
    ap.add_argument("--max-pairs", type=int, default=8)
    ap.add_argument(
        "--layers",
        default=",".join(str(x) for x in DEFAULT_LAYERS),
    )
    ap.add_argument(
        "--out-dir",
        default="results/selective_sentence_end_patch",
    )
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    max_pairs = None if args.max_pairs == 0 else args.max_pairs
    pairs = load_pairs(args.path, args.condition, max_pairs)

    outdir = Path(args.out_dir) / args.condition
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Condition={args.condition}; pairs={len(pairs)}; layers={layers}")
    print("Loading locked model once...")
    model, tok, lock = load_locked_model()
    yes_id = single_token_id(tok, "Yes")
    no_id = single_token_id(tok, "No")
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")
    print(f"device={device_of(model)}")

    records = []
    site_audit = []
    self_checks = []

    for pnum, pair in enumerate(pairs, 1):
        masks = [masks_for_row(tok, r) for r in pair]
        captures = [
            capture_selected_sites(
                model, tok, r["prompt_text"], layers, yes_id, no_id
            )
            for r in pair
        ]

        # Lexical-match requirement: the contextual carriers must be the same
        # token IDs across counterfactual variants. Usually this is the period token.
        for mask_name in (
            "queried_sentence_ends",
            "nonqueried_sentence_ends",
            "all_sentence_ends",
        ):
            ids0 = [x["token_id"] for x in masks[0][mask_name]]
            ids1 = [x["token_id"] for x in masks[1][mask_name]]
            if ids0 != ids1:
                raise RuntimeError(
                    f"{pair[0]['pair_id']} {mask_name}: sentence-end token IDs differ "
                    f"across variants: {ids0} vs {ids1}."
                )

        for variant in (0, 1):
            site_audit.append({
                "pair_id": pair[variant]["pair_id"],
                "variant": variant,
                "query_identity": pair[variant]["query_identity"],
                "condition": args.condition,
                "queried_sentence_ends": masks[variant]["queried_sentence_ends"],
                "nonqueried_sentence_ends": masks[variant]["nonqueried_sentence_ends"],
            })

        # Self-patch sentinels at two informative layers.
        for variant in (0, 1):
            baseline = captures[variant]["margin"]
            for mask_name in ("queried_sentence_ends", "nonqueried_sentence_ends"):
                positions = [x["position"] for x in masks[variant][mask_name]]
                for layer_idx in (3, 8):
                    if layer_idx not in layers:
                        continue
                    site = f"layer_{layer_idx}"
                    sham = patch_positions(
                        model=model,
                        tok=tok,
                        prompt=pair[variant]["prompt_text"],
                        site=site,
                        recipient_positions=positions,
                        donor_positions=positions,
                        donor_state=captures[variant]["states"][site],
                        yes_id=yes_id,
                        no_id=no_id,
                    )
                    self_checks.append({
                        "pair_id": pair[variant]["pair_id"],
                        "variant": variant,
                        "mask": mask_name,
                        "site": site,
                        "baseline_margin": baseline,
                        "self_patched_margin": sham,
                        "absolute_delta": abs(sham - baseline),
                    })

        for recipient_idx, donor_idx in [(0, 1), (1, 0)]:
            recipient = pair[recipient_idx]
            donor = pair[donor_idx]
            baseline_raw = captures[recipient_idx]["margin"]
            baseline_cf = donor_signed(baseline_raw, donor["correct_label"])

            print(
                f"\n[{pnum:02d}/{len(pairs):02d}] {recipient['pair_id']} "
                f"v{recipient_idx}({recipient['correct_label']}) <- "
                f"v{donor_idx}({donor['correct_label']}); baseline={baseline_raw:+.3f}"
            )

            for mask_name in (
                "queried_sentence_ends",
                "nonqueried_sentence_ends",
                "all_sentence_ends",
            ):
                rpos = [x["position"] for x in masks[recipient_idx][mask_name]]
                dpos = [x["position"] for x in masks[donor_idx][mask_name]]

                for site in ["embedding"] + [f"layer_{i}" for i in layers]:
                    patched_raw = patch_positions(
                        model=model,
                        tok=tok,
                        prompt=recipient["prompt_text"],
                        site=site,
                        recipient_positions=rpos,
                        donor_positions=dpos,
                        donor_state=captures[donor_idx]["states"][site],
                        yes_id=yes_id,
                        no_id=no_id,
                    )
                    delta_cf = (
                        donor_signed(patched_raw, donor["correct_label"])
                        - baseline_cf
                    )

                    records.append({
                        "condition": args.condition,
                        "pair_id": recipient["pair_id"],
                        "recipient_variant": recipient_idx,
                        "donor_variant": donor_idx,
                        "recipient_gold": recipient["correct_label"],
                        "donor_gold": donor["correct_label"],
                        "mask": mask_name,
                        "site": site,
                        "baseline_raw_margin": baseline_raw,
                        "patched_raw_margin": patched_raw,
                        "delta_cf": delta_cf,
                        "patched_predicts_donor": (
                            (patched_raw > 0 and donor["correct_label"] == "Yes")
                            or (patched_raw < 0 and donor["correct_label"] == "No")
                        ),
                        "n_patched_tokens": len(rpos),
                    })

            mine = [
                r for r in records
                if r["pair_id"] == recipient["pair_id"]
                and r["recipient_variant"] == recipient_idx
            ]
            bq = max(
                (r for r in mine if r["mask"] == "queried_sentence_ends"),
                key=lambda r: r["delta_cf"],
            )
            bnq = max(
                (r for r in mine if r["mask"] == "nonqueried_sentence_ends"),
                key=lambda r: r["delta_cf"],
            )
            print(
                f"best queried-end={bq['site']} {bq['delta_cf']:+.3f}; "
                f"best nonqueried-end={bnq['site']} {bnq['delta_cf']:+.3f}"
            )

    write_jsonl(outdir / "sentence_end_patch_results.jsonl", records)
    write_jsonl(outdir / "sentence_end_site_audit.jsonl", site_audit)
    write_jsonl(outdir / "sentence_end_self_checks.jsonl", self_checks)

    combos = sorted({(r["mask"], r["site"]) for r in records})
    combo_summary = []

    for cidx, (mask, site) in enumerate(combos):
        rs = [r for r in records if r["mask"] == mask and r["site"] == site]
        vals = [r["delta_cf"] for r in rs]
        combo_summary.append({
            "mask": mask,
            "site": site,
            "n_directions": len(rs),
            "mean_delta_cf": sum(vals) / len(vals),
            "median_delta_cf": float(torch.tensor(vals).median().item()),
            "fraction_delta_positive": sum(v > 0 for v in vals) / len(vals),
            "donor_prediction_rate": (
                sum(r["patched_predicts_donor"] for r in rs) / len(rs)
            ),
            "bootstrap_95_ci": bootstrap_ci(vals, 20260818 + cidx),
        })

    sites = ["embedding"] + [f"layer_{i}" for i in layers]
    selectivity = []

    for sidx, site in enumerate(sites):
        q = sorted(
            [
                r for r in records
                if r["mask"] == "queried_sentence_ends" and r["site"] == site
            ],
            key=lambda r: (r["pair_id"], r["recipient_variant"]),
        )
        nq = sorted(
            [
                r for r in records
                if r["mask"] == "nonqueried_sentence_ends" and r["site"] == site
            ],
            key=lambda r: (r["pair_id"], r["recipient_variant"]),
        )
        diffs = [a["delta_cf"] - b["delta_cf"] for a, b in zip(q, nq)]
        selectivity.append({
            "site": site,
            "mean_queried_minus_nonqueried_delta_cf": sum(diffs) / len(diffs),
            "fraction_selective_positive": sum(d > 0 for d in diffs) / len(diffs),
            "bootstrap_95_ci": bootstrap_ci(diffs, 20261818 + sidx),
        })

    best_selective = max(
        selectivity,
        key=lambda x: x["mean_queried_minus_nonqueried_delta_cf"],
    )
    max_self_delta = max(x["absolute_delta"] for x in self_checks) if self_checks else 0.0

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "condition": args.condition,
        "n_pairs": len(pairs),
        "n_directions": len(pairs) * 2,
        "carrier": (
            "contextual residual at the token containing the final period of each "
            "history sentence; two tokens per identity"
        ),
        "why_this_carrier": (
            "The failed all-token selective patch required equal donor/recipient "
            "subword counts. Sentence-final punctuation provides a fixed-count, "
            "lexically matched contextual carrier without interpolating or truncating "
            "hidden-state sequences."
        ),
        "sites": sites,
        "primary_development_contrast": (
            "queried_sentence_ends delta_cf minus nonqueried_sentence_ends delta_cf"
        ),
        "best_selective_site": best_selective,
        "selectivity_by_site": selectivity,
        "combination_summary": combo_summary,
        "max_absolute_self_patch_delta": max_self_delta,
        "interpretation": [
            "Embedding sentence-end replacement should be near zero because donor and recipient carrier token IDs are required to match.",
            "A post-layer queried-sentence-end effect therefore comes from contextualized state, not lexical token substitution at the patched sites.",
            "Queried > nonqueried supports identity-specific causal selectivity.",
            "A null here does not erase the earlier full-prefix effect; it means these two contextual carrier tokens are insufficient.",
            "Run B only until reviewed.",
        ],
        "note": "Development-only B-first sentence-end selective localization.",
    }
    save_json(outdir / "sentence_end_patch_summary.json", report)

    print("\n" + "=" * 100)
    print("SENTENCE-END SELECTIVE PATCH SUMMARY")
    print(
        f"best selectivity={best_selective['site']}: "
        f"queried-minus-nonqueried="
        f"{best_selective['mean_queried_minus_nonqueried_delta_cf']:+.3f}, "
        f"CI={best_selective['bootstrap_95_ci']}, "
        f"positive_fraction={best_selective['fraction_selective_positive']:.3f}"
    )
    print(f"max self-patch absolute delta={max_self_delta:.6f}")

    print("\nPer-site queried / nonqueried / all-sentence-end effects:")
    for site in sites:
        q = next(
            x for x in combo_summary
            if x["mask"] == "queried_sentence_ends" and x["site"] == site
        )
        nq = next(
            x for x in combo_summary
            if x["mask"] == "nonqueried_sentence_ends" and x["site"] == site
        )
        allx = next(
            x for x in combo_summary
            if x["mask"] == "all_sentence_ends" and x["site"] == site
        )
        print(
            f"  {site:<10} queried={q['mean_delta_cf']:+.3f} "
            f"nonqueried={nq['mean_delta_cf']:+.3f} "
            f"all={allx['mean_delta_cf']:+.3f}"
        )

    print("\nBring back:")
    print(f"  {outdir / 'sentence_end_patch_summary.json'}")
    print(f"  {outdir / 'sentence_end_patch_results.jsonl'}")
    print(f"  {outdir / 'sentence_end_site_audit.jsonl'}")
    print(f"  {outdir / 'sentence_end_self_checks.jsonl'}")


if __name__ == "__main__":
    main()
