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
B_HOLDOUT_SUMMARY = Path("results/layer5_B_holdout/holdout_summary.json")
LAYER = 5
SITE = "layer_5"


def load_source_module():
    if not SOURCE.exists():
        raise SystemExit(
            f"Missing {SOURCE}. Install the sentence-end selective patch step first."
        )
    spec = importlib.util.spec_from_file_location("sentence_end_patch", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def require_successful_B_validation():
    if not B_HOLDOUT_SUMMARY.exists():
        raise SystemExit(
            f"Missing {B_HOLDOUT_SUMMARY}. Do not run C before B holdout validation."
        )
    data = json.loads(B_HOLDOUT_SUMMARY.read_text(encoding="utf-8"))
    if data.get("validation_success") is not True:
        raise SystemExit(
            "B holdout validation was not successful. Do not run C."
        )
    if data.get("frozen_site") != SITE:
        raise SystemExit(
            f"B holdout froze {data.get('frozen_site')!r}, expected {SITE!r}."
        )
    return data


def load_condition_pairs(path: str, condition: str):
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
            raise RuntimeError(f"{pid}: gold label does not flip.")
        pairs.append(pair)
    return pairs


def pair_cluster_bootstrap(pair_values: dict[str, float], seed: int = 20260818,
                           n_boot: int = 20000):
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
    ap.add_argument(
        "--out-dir",
        default="results/layer5_C_transfer",
    )
    args = ap.parse_args()

    b_validation = require_successful_B_validation()
    mod = load_source_module()
    pairs = load_condition_pairs(args.path, "C")

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("FROZEN CROSS-CONDITION TRANSFER TEST")
    print("source condition used for site selection/validation: B")
    print("target condition: C")
    print(f"frozen carrier: sentence-final period contextual residuals")
    print(f"frozen layer: {LAYER}")
    print(f"C pairs: {len(pairs)}")
    print("primary contrast: queried-history delta_cf minus nonqueried-history delta_cf")
    print("bootstrap unit: counterfactual pair")
    print("NO layer search and NO carrier search on C")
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
                positions = [x["position"] for x in masks[variant][mask_name]]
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
                rpos = [x["position"] for x in masks[recipient_idx][mask_name]]
                dpos = [x["position"] for x in masks[donor_idx][mask_name]]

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
                    "condition": "C",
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

    write_jsonl(outdir / "C_transfer_results.jsonl", records)
    write_jsonl(outdir / "C_transfer_self_checks.jsonl", self_checks)
    write_jsonl(outdir / "C_transfer_site_audit.jsonl", audit)

    queried = {
        (r["pair_id"], r["recipient_variant"]): r
        for r in records if r["mask"] == "queried_sentence_ends"
    }
    nonqueried = {
        (r["pair_id"], r["recipient_variant"]): r
        for r in records if r["mask"] == "nonqueried_sentence_ends"
    }

    by_pair = defaultdict(list)
    for key in sorted(queried):
        by_pair[key[0]].append(
            queried[key]["delta_cf"] - nonqueried[key]["delta_cf"]
        )

    pair_selectivity = {
        pid: sum(vals) / len(vals)
        for pid, vals in by_pair.items()
    }
    pair_ci = pair_cluster_bootstrap(pair_selectivity)

    q_summary = summarize_mask(records, "queried_sentence_ends")
    nq_summary = summarize_mask(records, "nonqueried_sentence_ends")
    all_summary = summarize_mask(records, "all_sentence_ends")

    mean_selectivity = sum(pair_selectivity.values()) / len(pair_selectivity)
    positive_pair_fraction = (
        sum(v > 0 for v in pair_selectivity.values())
        / len(pair_selectivity)
    )
    max_self_delta = max(x["absolute_delta"] for x in self_checks)

    # This rule was frozen before C activations were observed.
    transfer_success = (
        mean_selectivity > 0
        and pair_ci[0] > 0
        and q_summary["mean_delta_cf"] > 0
        and max_self_delta == 0.0
    )

    report = {
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "status": "B-to-C frozen cross-condition activation transfer test",
        "source_condition": "B",
        "target_condition": "C",
        "B_validation_reference": {
            "frozen_site": b_validation["frozen_site"],
            "frozen_carrier": b_validation["frozen_carrier"],
            "B_holdout_mean_selectivity": (
                b_validation["primary_result"]["mean_selectivity"]
            ),
            "B_holdout_95_ci": (
                b_validation["primary_result"]["pair_cluster_bootstrap_95_ci"]
            ),
        },
        "n_C_pairs": len(pairs),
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
            "fraction_C_pairs_selectivity_positive": positive_pair_fraction,
            "pair_selectivity_values": pair_selectivity,
        },
        "queried_history": q_summary,
        "nonqueried_history": nq_summary,
        "all_history": all_summary,
        "max_absolute_self_patch_delta": max_self_delta,
        "predeclared_transfer_success_rule": (
            "SUCCESS iff mean selectivity > 0, pair-cluster bootstrap 95% CI "
            "lower bound > 0, queried-history mean delta_cf > 0, and all "
            "self-patch sentinel deltas are exactly zero."
        ),
        "transfer_success": transfer_success,
        "claim_ceiling": (
            "A success supports transfer of an identity-selective causal carrier "
            "from explicitly stated binary preference to behaviorally revealed "
            "binary choice. It does not establish a complete rebinding mechanism, "
            "a low-dimensional binding subspace, or shared exact circuitry."
        ),
        "note": (
            "No layer, carrier, mask, or threshold was selected using C activation results."
        ),
    }

    save_json(outdir / "C_transfer_summary.json", report)

    print("\n" + "=" * 96)
    print("LAYER-5 B→C CROSS-CONDITION TRANSFER")
    print(f"mean selectivity: {mean_selectivity:+.3f}")
    print(
        "pair-cluster bootstrap 95% CI: "
        f"[{pair_ci[0]:+.3f}, {pair_ci[1]:+.3f}]"
    )
    print(
        f"positive C pairs: {positive_pair_fraction:.3f}"
    )
    print(
        f"queried mean delta_cf: {q_summary['mean_delta_cf']:+.3f}"
    )
    print(
        f"nonqueried mean delta_cf: {nq_summary['mean_delta_cf']:+.3f}"
    )
    print(f"max self-patch delta: {max_self_delta:.6f}")
    print(f"TRANSFER SUCCESS: {transfer_success}")

    print("\nBring back:")
    print(f"  {outdir / 'C_transfer_summary.json'}")
    print(f"  {outdir / 'C_transfer_results.jsonl'}")


if __name__ == "__main__":
    main()
