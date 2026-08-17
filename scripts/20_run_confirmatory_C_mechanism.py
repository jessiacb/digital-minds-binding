#!/usr/bin/env python
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from dmbind.modeling import load_locked_model
from dmbind.utils import read_jsonl, save_json, write_jsonl


FROZEN = Path("data/frozen/confirmatory_v1")
MANIFEST = FROZEN / "manifest.json"
C_PATH = FROZEN / "C.jsonl"

B_BEHAVIOR_SUMMARY = Path("results/confirmatory_v1/B_behavior/B_behavior_summary.json")
B_BEHAVIOR_PASS = Path("results/confirmatory_v1/B_behavior/GATE_PASS.json")
B_MECH_SUMMARY = Path("results/confirmatory_v1/B_mechanism/B_mechanism_summary.json")
B_MECH_PASS = Path("results/confirmatory_v1/B_mechanism/GATE_PASS.json")
C_BEHAVIOR_SUMMARY = Path("results/confirmatory_v1/C_behavior/C_behavior_summary.json")
C_BEHAVIOR_PASS = Path("results/confirmatory_v1/C_behavior/GATE_PASS.json")

RESULT_DIR = Path("results/confirmatory_v1/C_mechanism")

EXPECTED_MODEL_ID = "google/gemma-2-2b-it"
EXPECTED_REVISION = "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
EXPECTED_N_WORLDS = 64
EXPECTED_N_ROWS = 128

DELIMITER = "### END OF HISTORIES ###"
LAYER = 5
SITE = "layer_5"
BOOTSTRAP_SAMPLES = 20000
BOOTSTRAP_SEED = 202608170220


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_frozen_inputs() -> dict:
    if not (FROZEN / ".FROZEN").exists():
        raise SystemExit("Missing confirmatory .FROZEN marker.")
    if not MANIFEST.exists():
        raise SystemExit("Missing confirmatory manifest.json.")
    if not C_PATH.exists():
        raise SystemExit("Missing frozen C.jsonl.")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if manifest.get("protocol_version") != "confirmatory_v1.0":
        raise SystemExit(
            f"Unexpected protocol version: {manifest.get('protocol_version')!r}"
        )
    if manifest.get("n_worlds") != EXPECTED_N_WORLDS:
        raise SystemExit(
            f"Manifest world count mismatch: {manifest.get('n_worlds')!r}"
        )
    if manifest.get("model_id") != EXPECTED_MODEL_ID:
        raise SystemExit("Manifest model ID mismatch.")
    if manifest.get("model_revision") != EXPECTED_REVISION:
        raise SystemExit("Manifest model revision mismatch.")

    required_hashed_files = [
        Path("notes/CONFIRMATORY_PROTOCOL_FROZEN.md"),
        Path("configs/confirmatory_v1.json"),
        Path("scripts/16_freeze_confirmatory_dataset.py"),
        FROZEN / "worlds.jsonl",
        C_PATH,
    ]
    hashes = manifest.get("sha256", {})

    for path in required_hashed_files:
        key = str(path)
        expected = hashes.get(key)
        if expected is None:
            raise SystemExit(f"Manifest lacks a hash for {key}.")
        if not path.exists():
            raise SystemExit(f"Required file missing: {key}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(
                f"HASH MISMATCH for {key}\n"
                f"expected: {expected}\n"
                f"actual:   {actual}\n"
                "STOP. Do not continue confirmatory execution."
            )

    return manifest


def require_all_prior_gates(manifest: dict) -> dict:
    required = [
        B_BEHAVIOR_SUMMARY,
        B_BEHAVIOR_PASS,
        B_MECH_SUMMARY,
        B_MECH_PASS,
        C_BEHAVIOR_SUMMARY,
        C_BEHAVIOR_PASS,
    ]
    for path in required:
        if not path.exists():
            raise SystemExit(f"Missing required prior-stage artifact: {path}")

    b_behavior = json.loads(B_BEHAVIOR_SUMMARY.read_text(encoding="utf-8"))
    b_behavior_gate = json.loads(B_BEHAVIOR_PASS.read_text(encoding="utf-8"))
    b_mech = json.loads(B_MECH_SUMMARY.read_text(encoding="utf-8"))
    b_mech_gate = json.loads(B_MECH_PASS.read_text(encoding="utf-8"))
    c_behavior = json.loads(C_BEHAVIOR_SUMMARY.read_text(encoding="utf-8"))
    c_behavior_gate = json.loads(C_BEHAVIOR_PASS.read_text(encoding="utf-8"))

    checks = [
        ("B behavior summary", b_behavior.get("gate_pass")),
        ("B behavior gate", b_behavior_gate.get("gate_pass")),
        ("B mechanism summary", b_mech.get("gate_pass")),
        ("B mechanism gate", b_mech_gate.get("gate_pass")),
        ("C behavior summary", c_behavior.get("gate_pass")),
        ("C behavior gate", c_behavior_gate.get("gate_pass")),
    ]
    for name, value in checks:
        if value is not True:
            raise SystemExit(f"{name} did not pass. Do not run C mechanism.")

    for obj, name in [
        (b_behavior, "B behavior"),
        (b_mech, "B mechanism"),
        (c_behavior, "C behavior"),
    ]:
        if obj.get("model_id") != EXPECTED_MODEL_ID:
            raise SystemExit(f"{name} model ID mismatch.")
        if obj.get("model_revision") != EXPECTED_REVISION:
            raise SystemExit(f"{name} model revision mismatch.")
        if obj.get("frozen_seed") != manifest.get("seed"):
            raise SystemExit(f"{name} frozen seed mismatch.")

    if c_behavior.get("C_jsonl_sha256_verified") != manifest["sha256"][str(C_PATH)]:
        raise SystemExit("C behavior did not verify the expected frozen C hash.")

    if b_mech.get("frozen_layer") != LAYER:
        raise SystemExit(
            f"B mechanism used layer {b_mech.get('frozen_layer')}, expected {LAYER}."
        )
    if b_mech.get("frozen_site") != SITE:
        raise SystemExit(
            f"B mechanism used site {b_mech.get('frozen_site')!r}, expected {SITE!r}."
        )

    return {
        "B_behavior": b_behavior,
        "B_mechanism": b_mech,
        "C_behavior": c_behavior,
    }


def validate_C_rows(rows: list[dict]):
    errors = []

    if len(rows) != EXPECTED_N_ROWS:
        errors.append(f"Expected {EXPECTED_N_ROWS} C rows, got {len(rows)}.")

    by_pair = defaultdict(list)
    for r in rows:
        if r.get("condition") != "C":
            errors.append(f"{r.get('pair_id')}: expected condition C.")
        if r.get("split") != "confirmatory_test":
            errors.append(f"{r.get('pair_id')}: expected confirmatory_test split.")
        if r.get("correct_label") not in {"Yes", "No"}:
            errors.append(f"{r.get('pair_id')}: invalid correct label.")
        by_pair[r["pair_id"]].append(r)

    if len(by_pair) != EXPECTED_N_WORLDS:
        errors.append(
            f"Expected {EXPECTED_N_WORLDS} counterfactual pairs, got {len(by_pair)}."
        )

    for pid, pair in by_pair.items():
        if len(pair) != 2:
            errors.append(f"{pid}: expected two variants.")
            continue
        pair = sorted(pair, key=lambda r: r["variant"])
        if [r["variant"] for r in pair] != [0, 1]:
            errors.append(f"{pid}: variants are not [0, 1].")
        if pair[0]["correct_label"] == pair[1]["correct_label"]:
            errors.append(f"{pid}: correct label does not flip.")
        for field in [
            "world_id", "identities", "items", "query_identity",
            "query_item", "other_item", "identity_order", "layout"
        ]:
            if pair[0][field] != pair[1][field]:
                errors.append(f"{pid}: field {field} changed across variants.")

    if errors:
        raise SystemExit(
            "Frozen C dataset validation failed:\n- " + "\n- ".join(errors)
        )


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
    return {
        k: v.to(device)
        for k, v in enc.items()
        if isinstance(v, torch.Tensor)
    }


def rendered_text(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def single_token_id(tok, text: str) -> int:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise SystemExit(
            f"Frozen Yes/No endpoint invalid: {text!r} tokenizes to {ids}."
        )
    return ids[0]


def history_lines(prompt: str, identities: list[str]) -> dict[str, list[str]]:
    pre = prompt.split(DELIMITER, 1)[0]
    lines = [line.strip() for line in pre.splitlines() if line.strip()]
    out = {ident: [] for ident in identities}

    for line in lines:
        for ident in identities:
            match = (
                (line.startswith("When offered ") and f", {ident} chose " in line)
                or (
                    line.startswith("On another occasion")
                    and f", {ident} chose " in line
                )
            )
            if match:
                out[ident].append(line)

    for ident, ls in out.items():
        if len(ls) != 2:
            raise RuntimeError(
                f"Expected exactly two C history lines for {ident}, got {len(ls)}: {ls}"
            )
    return out


def sentence_period_sites(tok, prompt: str, lines: list[str]) -> list[dict]:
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
                f"Expected one token to cover the final period; got {matches}."
            )

        pos = matches[0]
        tid = input_ids[pos]
        sites.append(
            {
                "position": pos,
                "token_id": tid,
                "decoded": tok.decode([tid]),
                "line": line,
            }
        )
        search_from = local + len(line)

    return sites


def masks_for_row(tok, row: dict) -> dict:
    qid = row["query_identity"]
    identities = row["identities"]
    other = identities[1] if identities[0] == qid else identities[0]
    lines = history_lines(row["prompt_text"], identities)

    queried = sentence_period_sites(tok, row["prompt_text"], lines[qid])
    nonqueried = sentence_period_sites(tok, row["prompt_text"], lines[other])

    return {
        "queried_sentence_ends": queried,
        "nonqueried_sentence_ends": nonqueried,
        "all_sentence_ends": sorted(
            queried + nonqueried, key=lambda x: x["position"]
        ),
    }


def raw_margin(logits, yes_id: int, no_id: int) -> float:
    return float(
        (logits[0, -1, yes_id] - logits[0, -1, no_id]).float().item()
    )


@torch.inference_mode()
def capture_layer5(model, tok, prompt: str, yes_id: int, no_id: int) -> dict:
    enc = chat_encoding(tok, prompt, device_of(model))
    captured = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured[SITE] = hidden.detach().clone()

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        out = model(**enc, use_cache=False)
    finally:
        handle.remove()

    if SITE not in captured:
        raise RuntimeError("Layer-5 activation capture hook did not fire.")

    return {
        "margin": raw_margin(out.logits, yes_id, no_id),
        "state": captured[SITE],
    }


@torch.inference_mode()
def patch_layer5(
    model,
    tok,
    prompt: str,
    recipient_positions: list[int],
    donor_positions: list[int],
    donor_state: torch.Tensor,
    yes_id: int,
    no_id: int,
) -> float:
    if len(recipient_positions) != len(donor_positions):
        raise RuntimeError(
            "Recipient and donor carrier counts differ. "
            "Frozen intervention requires matched counts."
        )

    enc = chat_encoding(tok, prompt, device_of(model))

    def hook(_module, _inputs, output):
        def replace(hidden):
            h = hidden.clone()
            src = donor_state[:, donor_positions, :].to(
                device=h.device, dtype=h.dtype
            )
            h[:, recipient_positions, :] = src
            return h

        if isinstance(output, tuple):
            return (replace(output[0]),) + output[1:]
        return replace(output)

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        out = model(**enc, use_cache=False)
    finally:
        handle.remove()

    return raw_margin(out.logits, yes_id, no_id)


def donor_signed(margin: float, donor_gold: str) -> float:
    return margin if donor_gold == "Yes" else -margin


def pair_cluster_bootstrap(
    pair_values: dict[str, float],
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> list[float]:
    ids = sorted(pair_values)
    x = torch.tensor([pair_values[i] for i in ids], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (n_boot, len(x)), generator=g)
    means = x[idx].mean(dim=1)
    return [
        float(torch.quantile(means, 0.025).item()),
        float(torch.quantile(means, 0.975).item()),
    ]


def summarize_mask(records: list[dict], mask: str) -> dict:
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
    if RESULT_DIR.exists():
        raise SystemExit(
            f"{RESULT_DIR} already exists. Refusing to overwrite confirmatory C mechanism results."
        )

    manifest = require_frozen_inputs()
    prior = require_all_prior_gates(manifest)

    rows = read_jsonl(C_PATH)
    validate_C_rows(rows)

    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    pairs = [
        sorted(by_pair[pid], key=lambda r: r["variant"])
        for pid in sorted(by_pair)
    ]

    RESULT_DIR.mkdir(parents=True, exist_ok=False)
    runner_hash = sha256(Path(__file__))

    print("=" * 100)
    print("CONFIRMATORY V1 - STAGE 4: CONDITION C MECHANISM")
    print("B behavior gate: PASS")
    print("B mechanism gate: PASS")
    print("C behavior gate: PASS")
    print("Frozen C hash: verified")
    print("Frozen layer: 5")
    print("Frozen carrier: two sentence-final contextual residuals per identity")
    print("Primary contrast: queried minus nonqueried donor-signed delta_cf")
    print("Bootstrap unit: counterfactual pair")
    print(f"Bootstrap samples: {BOOTSTRAP_SAMPLES}")
    print("NO layer search, carrier search, mask search, or threshold search")
    print(f"runner sha256: {runner_hash}")
    print()
    print("Loading locked model once...")

    model, tok, lock = load_locked_model()

    if lock["model_id"] != EXPECTED_MODEL_ID:
        raise SystemExit("Loaded model ID mismatch.")
    if lock["model_revision"] != EXPECTED_REVISION:
        raise SystemExit("Loaded model revision mismatch.")

    yes_id = single_token_id(tok, "Yes")
    no_id = single_token_id(tok, "No")

    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")
    print(f"device={device_of(model)}")
    print()

    records = []
    self_checks = []
    site_audit = []

    for pnum, pair in enumerate(pairs, 1):
        masks = [masks_for_row(tok, r) for r in pair]
        captures = [
            capture_layer5(model, tok, r["prompt_text"], yes_id, no_id)
            for r in pair
        ]

        for mask_name in (
            "queried_sentence_ends",
            "nonqueried_sentence_ends",
            "all_sentence_ends",
        ):
            ids0 = [x["token_id"] for x in masks[0][mask_name]]
            ids1 = [x["token_id"] for x in masks[1][mask_name]]
            if ids0 != ids1:
                raise RuntimeError(
                    f"{pair[0]['pair_id']} {mask_name}: carrier token IDs differ "
                    f"across variants: {ids0} vs {ids1}."
                )

        for variant in (0, 1):
            site_audit.append(
                {
                    "pair_id": pair[variant]["pair_id"],
                    "variant": variant,
                    "query_identity": pair[variant]["query_identity"],
                    "queried_sentence_ends": masks[variant]["queried_sentence_ends"],
                    "nonqueried_sentence_ends": masks[variant]["nonqueried_sentence_ends"],
                }
            )

            for mask_name in (
                "queried_sentence_ends",
                "nonqueried_sentence_ends",
            ):
                positions = [
                    x["position"] for x in masks[variant][mask_name]
                ]
                sham = patch_layer5(
                    model=model,
                    tok=tok,
                    prompt=pair[variant]["prompt_text"],
                    recipient_positions=positions,
                    donor_positions=positions,
                    donor_state=captures[variant]["state"],
                    yes_id=yes_id,
                    no_id=no_id,
                )
                self_checks.append(
                    {
                        "pair_id": pair[variant]["pair_id"],
                        "variant": variant,
                        "mask": mask_name,
                        "baseline_margin": captures[variant]["margin"],
                        "self_patched_margin": sham,
                        "absolute_delta": abs(
                            sham - captures[variant]["margin"]
                        ),
                    }
                )

        for recipient_idx, donor_idx in ((0, 1), (1, 0)):
            recipient = pair[recipient_idx]
            donor = pair[donor_idx]
            baseline_raw = captures[recipient_idx]["margin"]
            baseline_cf = donor_signed(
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

                patched_raw = patch_layer5(
                    model=model,
                    tok=tok,
                    prompt=recipient["prompt_text"],
                    recipient_positions=rpos,
                    donor_positions=dpos,
                    donor_state=captures[donor_idx]["state"],
                    yes_id=yes_id,
                    no_id=no_id,
                )

                delta_cf = (
                    donor_signed(
                        patched_raw, donor["correct_label"]
                    )
                    - baseline_cf
                )

                records.append(
                    {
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
                            (
                                patched_raw > 0
                                and donor["correct_label"] == "Yes"
                            )
                            or (
                                patched_raw < 0
                                and donor["correct_label"] == "No"
                            )
                        ),
                    }
                )

    write_jsonl(RESULT_DIR / "C_mechanism_results.jsonl", records)
    write_jsonl(RESULT_DIR / "C_mechanism_self_checks.jsonl", self_checks)
    write_jsonl(RESULT_DIR / "C_mechanism_site_audit.jsonl", site_audit)

    queried = {
        (r["pair_id"], r["recipient_variant"]): r
        for r in records
        if r["mask"] == "queried_sentence_ends"
    }
    nonqueried = {
        (r["pair_id"], r["recipient_variant"]): r
        for r in records
        if r["mask"] == "nonqueried_sentence_ends"
    }

    selectivity_by_pair = defaultdict(list)
    for key in sorted(queried):
        selectivity_by_pair[key[0]].append(
            queried[key]["delta_cf"] - nonqueried[key]["delta_cf"]
        )

    pair_values = {
        pid: sum(vals) / len(vals)
        for pid, vals in selectivity_by_pair.items()
    }

    mean_selectivity = sum(pair_values.values()) / len(pair_values)
    ci = pair_cluster_bootstrap(pair_values)
    positive_pair_fraction = (
        sum(v > 0 for v in pair_values.values()) / len(pair_values)
    )

    q_summary = summarize_mask(records, "queried_sentence_ends")
    nq_summary = summarize_mask(records, "nonqueried_sentence_ends")
    all_summary = summarize_mask(records, "all_sentence_ends")

    max_self_delta = max(x["absolute_delta"] for x in self_checks)

    success = (
        mean_selectivity > 0
        and ci[0] > 0
        and q_summary["mean_delta_cf"] > 0
        and max_self_delta == 0.0
    )

    report = {
        "protocol_version": manifest["protocol_version"],
        "stage": "C_mechanism",
        "status": "final confirmatory primary mechanistic test",
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "frozen_seed": manifest["seed"],
        "n_worlds": manifest["n_worlds"],
        "runner_sha256": runner_hash,
        "C_jsonl_sha256_verified": manifest["sha256"][str(C_PATH)],
        "prior_gate_reference": {
            "B_behavior_gate_pass": prior["B_behavior"]["gate_pass"],
            "B_behavior_accuracy_dual": (
                prior["B_behavior"]["summary"]["accuracy_dual"]
            ),
            "B_mechanism_gate_pass": prior["B_mechanism"]["gate_pass"],
            "B_mechanism_mean_selectivity": (
                prior["B_mechanism"]["primary_result"]["mean_selectivity"]
            ),
            "B_mechanism_95_ci": (
                prior["B_mechanism"]["primary_result"]["pair_cluster_bootstrap_95_ci"]
            ),
            "C_behavior_gate_pass": prior["C_behavior"]["gate_pass"],
            "C_behavior_accuracy_dual": (
                prior["C_behavior"]["summary"]["accuracy_dual"]
            ),
            "C_behavior_mean_correct_margin_dual": (
                prior["C_behavior"]["summary"]["mean_correct_margin_dual"]
            ),
        },
        "frozen_site": SITE,
        "frozen_layer": LAYER,
        "frozen_carrier": (
            "two final-period contextual residuals belonging to each identity"
        ),
        "primary_endpoint": (
            "pair-level mean of queried_sentence_ends delta_cf minus "
            "nonqueried_sentence_ends delta_cf"
        ),
        "bootstrap_unit": "counterfactual_pair",
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "primary_result": {
            "mean_selectivity": mean_selectivity,
            "pair_cluster_bootstrap_95_ci": ci,
            "fraction_pairs_selectivity_positive": positive_pair_fraction,
            "pair_selectivity_values": pair_values,
        },
        "queried_history": q_summary,
        "nonqueried_history": nq_summary,
        "all_history": all_summary,
        "max_absolute_self_patch_delta": max_self_delta,
        "predeclared_success_rule": {
            "mean_selectivity_must_be_positive": True,
            "bootstrap_95_ci_lower_must_be_positive": True,
            "queried_history_mean_delta_cf_must_be_positive": True,
            "max_absolute_self_patch_delta_required": 0.0,
        },
        "confirmatory_success": success,
        "claim_ceiling": (
            "A success supports transfer of an identity-selective causal carrier "
            "from explicitly stated binary preference to behaviorally revealed "
            "binary choice on fresh confirmatory worlds. It does not establish "
            "a complete rebinding mechanism, a low-dimensional binding subspace, "
            "an abstract preference object independent of wording/task, or exact "
            "shared circuitry."
        ),
        "no_tuning_statement": (
            "No confirmatory layer, carrier, mask, threshold, or bootstrap-unit "
            "selection was performed using C mechanism results."
        ),
    }

    save_json(RESULT_DIR / "C_mechanism_summary.json", report)

    outcome_name = (
        "CONFIRMATORY_SUCCESS.json"
        if success
        else "CONFIRMATORY_FAIL.json"
    )
    save_json(
        RESULT_DIR / outcome_name,
        {
            "stage": "C_mechanism",
            "confirmatory_success": success,
            "mean_selectivity": mean_selectivity,
            "pair_cluster_bootstrap_95_ci": ci,
            "queried_history_mean_delta_cf": q_summary["mean_delta_cf"],
            "max_absolute_self_patch_delta": max_self_delta,
            "runner_sha256": runner_hash,
        },
    )

    print()
    print("=" * 100)
    print("FINAL CONFIRMATORY C MECHANISM SUMMARY")
    print(f"mean pair selectivity:       {mean_selectivity:+.4f}")
    print(f"pair-cluster bootstrap CI:   [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"positive-pair fraction:      {positive_pair_fraction:.4f}")
    print(f"queried mean delta_cf:       {q_summary['mean_delta_cf']:+.4f}")
    print(f"nonqueried mean delta_cf:    {nq_summary['mean_delta_cf']:+.4f}")
    print(f"all-history mean delta_cf:   {all_summary['mean_delta_cf']:+.4f}")
    print(f"max self-patch delta:        {max_self_delta:.6f}")
    print(f"CONFIRMATORY SUCCESS:        {success}")
    print()
    print("Wrote:")
    print(f"  {RESULT_DIR / 'C_mechanism_summary.json'}")
    print(f"  {RESULT_DIR / 'C_mechanism_results.jsonl'}")
    print(f"  {RESULT_DIR / 'C_mechanism_self_checks.jsonl'}")
    print(f"  {RESULT_DIR / 'C_mechanism_site_audit.jsonl'}")
    print(f"  {RESULT_DIR / outcome_name}")
    print()
    print("EXPERIMENTAL STOP.")
    print("Do not tune or rerun confirmatory v1.")
    print("Bring back the summary/results for final interpretation and write-up.")


if __name__ == "__main__":
    main()
