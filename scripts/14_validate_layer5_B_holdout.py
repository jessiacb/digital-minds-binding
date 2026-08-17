#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model
from dmbind.utils import read_jsonl, save_json, write_jsonl


SOURCE = Path("scripts/13b_run_selective_sentence_end_patch.py")
LAYER = 5
SITE = "layer_5"


def load_source_module():
    if not SOURCE.exists():
        raise SystemExit(
            f"Missing {SOURCE}. Run the sentence-end patch installer first."
        )
    spec = importlib.util.spec_from_file_location("sentence_end_patch", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_holdout_pairs(path: str, condition: str, start_pair: int):
    rows = [r for r in read_jsonl(path) if r["condition"] == condition]
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)

    pair_ids = sorted(by_pair)
    heldout_ids = pair_ids[start_pair:]

    pairs = []
    for pid in heldout_ids:
        pair = sorted(by_pair[pid], key=lambda r: r["variant"])
        if len(pair) != 2:
            raise RuntimeError(f"{pid}: expected two variants.")
        if pair[0]["correct_label"] == pair[1]["correct_label"]:
            raise RuntimeError(f"{pid}: gold label does not flip.")
        pairs.append(pair)
    return pairs, pair_ids[:start_pair], heldout_ids


def pair_cluster_bootstrap(pair_values: dict[str, float], seed: int = 20260818,
                           n_boot: int = 20000):
    """
    Resample counterfactual pairs, not individual directions.
    Each pair contributes one mean over its two intervention directions.
    """
    ids = sorted(pair_values)
    x = torch.tensor([pair_values[i] for i in ids], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (n_boot, len(x)), generator=g)
    means = x[idx].mean(dim=1)
    return [
        float(torch.quantile(means, 0.025).item()),
        float(torch.quantile(means, 0.975).item()),
    ]


def summarize_mask(records, mask):
    rs = [r for r in records if r["mask"] == mask]
    vals = [r["delta_cf"] for r in rs]
    return {
        "n_directions": len(rs),
        "mean_delta_cf": sum(vals) / len(vals),
        "fraction_delta_positive": sum(v > 0 for v in vals) / len(vals),
        "donor_prediction_rate": (
            sum(r["patched_predicts_donor"] for r in rs) / len(rs)
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        default="results/binary_binding_pilot/pilot_results.jsonl",
    )
    ap.add_argument("--condition", default="B", choices=["B"])
    ap.add_argument(
        "--development-pairs-used",
        type=int,
        default=8,
        help="First N sorted pairs were used to choose layer 5. They are excluded.",
    )
    ap.add_argument(
        "--out-dir",
        default="results/layer5_B_holdout",
    )
    args = ap.parse_args()

    mod = load_source_module()
    pairs, dev_ids, holdout_ids = load_holdout_pairs(
        args.path, args.condition, args.development_pairs_used
    )

    if len(pairs) == 0:
        raise SystemExit("No holdout pairs remain.")

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("FROZEN VALIDATION SETTINGS")
    print(f"condition: B")
    print(f"carrier: final-period token of each history sentence")
    print(f"layer: {LAYER}")
    print(f"development pairs excluded: {len(dev_ids)}")
    print(f"holdout activation pairs: {len(holdout_ids)}")
    print("primary contrast: queried-history delta_cf minus nonqueried-history delta_cf")
    print("bootstrap unit: counterfactual pair")
    print()
    print("Loading locked model once...")

    model, tok, lock = load_locked_model()
    yes_id = mod.single_token_id(tok, "Yes")
    no_id = mod.single_token_id(tok, "No")
    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")
    print(f"device={mod.device_of(model)}")

    records = []
    self_checks = []
    audit = []

    for pnum, pair in enumerate(pairs, 1):
        masks = [mod.masks_for_row(tok, r) for r in pair]
        captures = [
            mod.capture_selected_sites(
                model, tok, r["prompt_text"], [LAYER], yes_id, no_id
            )
            for r in pair
        ]

        for variant in (0, 1):
            audit.append({
                "pair_id": pair[variant]["pair_id"],
                "variant": variant,
                "query_identity": pair[variant]["query_identity"],
                "queried_sentence_ends": masks[variant]["queried_sentence_ends"],
                "nonqueried_sentence_ends": masks[variant]["nonqueried_sentence_ends"],
            })

            for mask_name in (
                "queried_sentence_ends",
                "nonqueried_sentence_ends",
            ):
                positions = [
                    x["position"] for x in masks[variant][mask_name]
                ]
                sham = mod.patch_positions(
                    model=model,
                    tok=tok,
                    prompt=pair[variant]["prompt_text"],
                    site=SITE,
                    recipient_positions=positions,
                    donor_positions=positions,
                    donor_state=captures[variant]["states"][SITE],
                    yes_id=yes_id,
                    no_id=no_id,
                )
                self_checks.append({
                    "pair_id": pair[variant]["pair_id"],
                    "variant": variant,
                    "mask": mask_name,
                    "baseline_margin": captures[variant]["margin"],
                    "self_patched_margin": sham,
                    "absolute_delta": abs(sham - captures[variant]["margin"]),
                })

        for recipient_idx, donor_idx in ((0, 1), (1, 0)):
            recipient = pair[recipient_idx]
            donor = pair[donor_idx]
            baseline_raw = captures[recipient_idx]["margin"]
            baseline_cf = mod.donor_signed(
                baseline_raw, donor["correct_label"]
            )

            print(
                f"[{pnum:02d}/{len(pairs):02d}] "
                f"{recipient['pair_id']} v{recipient_idx} "
                f"({recipient['correct_label']}) <- v{donor_idx} "
                f"({donor['correct_label']})"
            )

            for mask_name in (
                "queried_sentence_ends",
                "nonqueried_sentence_ends",
                "all_sentence_ends",
            ):
                rpos = [
                    x["position"] for x in masks[recipient_idx][mask_name]
                ]
                dpos = [
                    x["position"] for x in masks[donor_idx][mask_name]
                ]

                patched_raw = mod.patch_positions(
                    model=model,
                    tok=tok,
                    prompt=recipient["prompt_text"],
                    site=SITE,
                    recipient_positions=rpos,
                    donor_positions=dpos,
                    donor_state=captures[donor_idx]["states"][SITE],
                    yes_id=yes_id,
                    no_id=no_id,
                )
                delta_cf = (
                    mod.donor_signed(patched_raw, donor["correct_label"])
                    - baseline_cf
                )

                records.append({
                    "pair_id": recipient["pair_id"],
                    "recipient_variant": recipient_idx,
                    "donor_variant": donor_idx,
                    "recipient_gold": recipient["correct_label"],
                    "donor_gold": donor["correct_label"],
                    "mask": mask_name,
                    "site": SITE,
                    "baseline_raw_margin": baseline_raw,
                    "patched_raw_margin": patched_raw,
                    "delta_cf": delta_cf,
                    "patched_predicts_donor": (
                        (patched_raw > 0 and donor["correct_label"] == "Yes")
                        or (patched_raw < 0 and donor["correct_label"] == "No")
                    ),
                })

    write_jsonl(outdir / "holdout_results.jsonl", records)
    write_jsonl(outdir / "holdout_self_checks.jsonl", self_checks)
    write_jsonl(outdir / "holdout_site_audit.jsonl", audit)

    q = {
        (r["pair_id"], r["recipient_variant"]): r
        for r in records if r["mask"] == "queried_sentence_ends"
    }
    nq = {
        (r["pair_id"], r["recipient_variant"]): r
        for r in records if r["mask"] == "nonqueried_sentence_ends"
    }

    by_pair = defaultdict(list)
    for key in sorted(q):
        by_pair[key[0]].append(
            q[key]["delta_cf"] - nq[key]["delta_cf"]
        )

    pair_selectivity = {
        pid: sum(vals) / len(vals)
        for pid, vals in by_pair.items()
    }
    pair_ci = pair_cluster_bootstrap(pair_selectivity)

    q_summary = summarize_mask(records, "queried_sentence_ends")
    nq_summary = summarize_mask(records, "nonqueried_sentence_ends")
    all_summary = summarize_mask(records, "all_sentence_ends")

    mean_selectivity = (
        sum(pair_selectivity.values()) / len(pair_selectivity)
    )
    fraction_pair_positive = (
        sum(v > 0 for v in pair_selectivity.values())
        / len(pair_selectivity)
    )
    max_self_delta = max(x["absolute_delta"] for x in self_checks)

    validation_success = (
        mean_selectivity > 0
        and pair_ci[0] > 0
        and q_summary["mean_delta_cf"] > 0
        and max_self_delta == 0.0
    )

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "condition": "B",
        "status": "activation holdout validation",
        "development_pair_ids_excluded": dev_ids,
        "holdout_pair_ids": holdout_ids,
        "n_holdout_pairs": len(holdout_ids),
        "frozen_site": SITE,
        "frozen_carrier": (
            "two final-period contextual residuals belonging to each identity"
        ),
        "primary_endpoint": (
            "pair-level mean of queried_sentence_ends delta_cf minus "
            "nonqueried_sentence_ends delta_cf"
        ),
        "bootstrap_unit": "counterfactual pair",
        "primary_result": {
            "mean_selectivity": mean_selectivity,
            "pair_cluster_bootstrap_95_ci": pair_ci,
            "fraction_holdout_pairs_selectivity_positive": fraction_pair_positive,
            "pair_selectivity_values": pair_selectivity,
        },
        "queried_history": q_summary,
        "nonqueried_history": nq_summary,
        "all_history": all_summary,
        "max_absolute_self_patch_delta": max_self_delta,
        "predeclared_validation_rule": (
            "SUCCESS iff mean selectivity > 0, pair-cluster bootstrap 95% CI "
            "lower bound > 0, queried-history mean delta_cf > 0, and all "
            "self-patch sentinel deltas are exactly zero."
        ),
        "validation_success": validation_success,
        "next_step_rule": (
            "If SUCCESS, the layer-5 sentence-end carrier is locked for the "
            "first Condition-C development activation test. If FAIL, do not "
            "run C; revisit localization."
        ),
        "note": (
            "No layer or carrier selection is performed on these holdout "
            "activation pairs."
        ),
    }

    save_json(outdir / "holdout_summary.json", report)

    print("\n" + "=" * 92)
    print("LAYER-5 B HOLDOUT VALIDATION")
    print(f"mean selectivity: {mean_selectivity:+.3f}")
    print(
        "pair-cluster bootstrap 95% CI: "
        f"[{pair_ci[0]:+.3f}, {pair_ci[1]:+.3f}]"
    )
    print(
        f"positive holdout pairs: "
        f"{fraction_pair_positive:.3f}"
    )
    print(
        f"queried mean delta_cf: "
        f"{q_summary['mean_delta_cf']:+.3f}"
    )
    print(
        f"nonqueried mean delta_cf: "
        f"{nq_summary['mean_delta_cf']:+.3f}"
    )
    print(f"max self-patch delta: {max_self_delta:.6f}")
    print(f"VALIDATION SUCCESS: {validation_success}")

    print("\nBring back:")
    print(f"  {outdir / 'holdout_summary.json'}")
    print(f"  {outdir / 'holdout_results.jsonl'}")


if __name__ == "__main__":
    main()
