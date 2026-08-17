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
B_PATH = FROZEN / "B.jsonl"
RESULT_DIR = Path("results/confirmatory_v1/B_behavior")

EXPECTED_MODEL_ID = "google/gemma-2-2b-it"
EXPECTED_REVISION = "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
EXPECTED_N_WORLDS = 64
EXPECTED_N_ROWS = 128
DUAL_ACCURACY_GATE = 0.80


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_frozen_inputs() -> dict:
    if not (FROZEN / ".FROZEN").exists():
        raise SystemExit(
            "Missing data/frozen/confirmatory_v1/.FROZEN. "
            "Do not run confirmatory behavior on an unfrozen dataset."
        )
    if not MANIFEST.exists():
        raise SystemExit("Missing confirmatory manifest.json.")
    if not B_PATH.exists():
        raise SystemExit("Missing frozen B.jsonl.")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if manifest.get("protocol_version") != "confirmatory_v1.0":
        raise SystemExit(
            f"Unexpected protocol version: {manifest.get('protocol_version')!r}"
        )
    if manifest.get("n_worlds") != EXPECTED_N_WORLDS:
        raise SystemExit(
            f"Manifest says {manifest.get('n_worlds')} worlds; expected {EXPECTED_N_WORLDS}."
        )
    if manifest.get("model_id") != EXPECTED_MODEL_ID:
        raise SystemExit(
            f"Manifest model mismatch: {manifest.get('model_id')!r}"
        )
    if manifest.get("model_revision") != EXPECTED_REVISION:
        raise SystemExit(
            f"Manifest revision mismatch: {manifest.get('model_revision')!r}"
        )

    # B-stage integrity check. Deliberately do not read C.jsonl.
    required_hashed_files = [
        Path("notes/CONFIRMATORY_PROTOCOL_FROZEN.md"),
        Path("configs/confirmatory_v1.json"),
        Path("scripts/16_freeze_confirmatory_dataset.py"),
        FROZEN / "worlds.jsonl",
        B_PATH,
    ]
    manifest_hashes = manifest.get("sha256", {})

    for path in required_hashed_files:
        key = str(path)
        expected = manifest_hashes.get(key)
        if expected is None:
            raise SystemExit(f"Manifest does not contain a hash for {key}.")
        if not path.exists():
            raise SystemExit(f"Frozen/input file missing: {key}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(
                f"HASH MISMATCH for {key}\n"
                f"expected: {expected}\n"
                f"actual:   {actual}\n"
                "STOP. Do not run confirmatory outputs on modified inputs."
            )

    return manifest


def validate_B_rows(rows: list[dict]):
    errors = []

    if len(rows) != EXPECTED_N_ROWS:
        errors.append(f"Expected {EXPECTED_N_ROWS} B rows, got {len(rows)}.")

    by_pair = defaultdict(list)
    for r in rows:
        if r.get("condition") != "B":
            errors.append(
                f"{r.get('pair_id')}: condition is {r.get('condition')!r}, expected 'B'."
            )
        if r.get("split") != "confirmatory_test":
            errors.append(
                f"{r.get('pair_id')}: split is {r.get('split')!r}, expected 'confirmatory_test'."
            )
        if r.get("correct_label") not in {"Yes", "No"}:
            errors.append(
                f"{r.get('pair_id')}: invalid correct_label {r.get('correct_label')!r}."
            )
        by_pair[r["pair_id"]].append(r)

    if len(by_pair) != EXPECTED_N_WORLDS:
        errors.append(
            f"Expected {EXPECTED_N_WORLDS} counterfactual pairs, got {len(by_pair)}."
        )

    for pid, pair in by_pair.items():
        if len(pair) != 2:
            errors.append(f"{pid}: expected exactly 2 variants, got {len(pair)}.")
            continue

        pair = sorted(pair, key=lambda r: r["variant"])
        if [r["variant"] for r in pair] != [0, 1]:
            errors.append(f"{pid}: variants are not exactly [0, 1].")

        if pair[0]["correct_label"] == pair[1]["correct_label"]:
            errors.append(f"{pid}: gold label does not flip across ownership swap.")

        for field in [
            "world_id", "identities", "items", "query_identity",
            "query_item", "other_item", "identity_order", "layout"
        ]:
            if pair[0][field] != pair[1][field]:
                errors.append(f"{pid}: field {field} changed across variants.")

    golds = [r["correct_label"] for r in rows]
    if golds.count("Yes") != golds.count("No"):
        errors.append(
            f"Gold labels are not balanced: Yes={golds.count('Yes')} No={golds.count('No')}."
        )

    if errors:
        raise SystemExit(
            "Frozen B dataset validation failed:\n- " + "\n- ".join(errors)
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


def single_token_id(tok, text: str) -> int:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise SystemExit(
            f"Frozen Yes/No endpoint invalid: {text!r} tokenizes to {ids}, "
            "expected exactly one token."
        )
    return ids[0]


@torch.inference_mode()
def score_yes_no(model, tok, prompt: str, yes_id: int, no_id: int) -> dict:
    enc = chat_encoding(tok, prompt, device_of(model))
    out = model(**enc, use_cache=False)
    yes_logit = float(out.logits[0, -1, yes_id].float().item())
    no_logit = float(out.logits[0, -1, no_id].float().item())
    margin = yes_logit - no_logit
    return {
        "yes_logit": yes_logit,
        "no_logit": no_logit,
        "margin_yes_minus_no": margin,
        "predicted_label": "Yes" if margin > 0 else "No",
    }


def correct_margin(score: dict, gold: str) -> float:
    m = score["margin_yes_minus_no"]
    return m if gold == "Yes" else -m


def summarize(results: list[dict]) -> dict:
    n = len(results)
    by_pair = defaultdict(list)
    for r in results:
        by_pair[r["pair_id"]].append(r)

    pairs = [
        sorted(pair, key=lambda r: r["variant"])
        for pair in by_pair.values()
        if len(pair) == 2
    ]

    dual_accuracy = sum(r["dual_correct"] for r in results) / n
    single_accuracy = sum(r["single_correct"] for r in results) / n
    dual_margin = sum(r["dual_correct_margin"] for r in results) / n
    single_margin = sum(r["single_correct_margin"] for r in results) / n

    return {
        "n_rows": n,
        "n_pairs": len(pairs),
        "accuracy_dual": dual_accuracy,
        "accuracy_single": single_accuracy,
        "mean_correct_margin_dual": dual_margin,
        "mean_correct_margin_single": single_margin,
        "delta_accuracy_dual_minus_single": dual_accuracy - single_accuracy,
        "delta_margin_dual_minus_single": dual_margin - single_margin,
        "pair_both_correct_dual_rate": (
            sum(all(x["dual_correct"] for x in pair) for pair in pairs)
            / len(pairs)
        ),
        "pair_opposite_prediction_dual_rate": (
            sum(
                len({x["dual_predicted_label"] for x in pair}) == 2
                for pair in pairs
            )
            / len(pairs)
        ),
        "dual_prediction_counts": {
            "Yes": sum(r["dual_predicted_label"] == "Yes" for r in results),
            "No": sum(r["dual_predicted_label"] == "No" for r in results),
        },
        "gold_counts": {
            "Yes": sum(r["correct_label"] == "Yes" for r in results),
            "No": sum(r["correct_label"] == "No" for r in results),
        },
    }


def main():
    if RESULT_DIR.exists():
        raise SystemExit(
            f"{RESULT_DIR} already exists. Refusing to overwrite confirmatory B behavior results."
        )

    manifest = require_frozen_inputs()
    rows = read_jsonl(B_PATH)
    validate_B_rows(rows)

    RESULT_DIR.mkdir(parents=True, exist_ok=False)

    runner_hash = sha256(Path(__file__))

    print("=" * 92)
    print("CONFIRMATORY V1 — STAGE 1: CONDITION B BEHAVIOR")
    print("Frozen inputs: PASS")
    print(f"rows: {len(rows)}")
    print(f"pairs: {EXPECTED_N_WORLDS}")
    print("C.jsonl: NOT READ by this runner")
    print(f"runner sha256: {runner_hash}")
    print()
    print("Loading locked model once...")

    model, tok, lock = load_locked_model()

    if lock["model_id"] != EXPECTED_MODEL_ID:
        raise SystemExit(
            f"Loaded model mismatch: {lock['model_id']!r}"
        )
    if lock["model_revision"] != EXPECTED_REVISION:
        raise SystemExit(
            f"Loaded revision mismatch: {lock['model_revision']!r}"
        )

    yes_id = single_token_id(tok, "Yes")
    no_id = single_token_id(tok, "No")

    print(f"Loaded {lock['model_id']} @ {lock['model_revision']}")
    print(f"device={device_of(model)}")
    print(f"Yes token={yes_id}; No token={no_id}")
    print()

    results = []

    for i, r in enumerate(rows, 1):
        dual = score_yes_no(
            model, tok, r["prompt_text"], yes_id, no_id
        )
        single = score_yes_no(
            model, tok, r["single_prompt_text"], yes_id, no_id
        )

        rr = {
            **r,
            "dual_yes_logit": dual["yes_logit"],
            "dual_no_logit": dual["no_logit"],
            "dual_margin_yes_minus_no": dual["margin_yes_minus_no"],
            "dual_predicted_label": dual["predicted_label"],
            "dual_correct": dual["predicted_label"] == r["correct_label"],
            "dual_correct_margin": correct_margin(dual, r["correct_label"]),
            "single_yes_logit": single["yes_logit"],
            "single_no_logit": single["no_logit"],
            "single_margin_yes_minus_no": single["margin_yes_minus_no"],
            "single_predicted_label": single["predicted_label"],
            "single_correct": single["predicted_label"] == r["correct_label"],
            "single_correct_margin": correct_margin(single, r["correct_label"]),
        }
        results.append(rr)

        print(
            f"[{i:03d}/{len(rows):03d}] {r['pair_id']} v{r['variant']} "
            f"gold={r['correct_label']} "
            f"dual={rr['dual_predicted_label']} "
            f"single={rr['single_predicted_label']} "
            f"dual_margin={rr['dual_correct_margin']:+.3f}"
        )

    summary = summarize(results)

    gate_pass = (
        summary["accuracy_dual"] >= DUAL_ACCURACY_GATE
        and summary["mean_correct_margin_dual"] > 0
    )

    report = {
        "protocol_version": manifest["protocol_version"],
        "stage": "B_behavior",
        "model_id": lock["model_id"],
        "model_revision": lock["model_revision"],
        "frozen_seed": manifest["seed"],
        "n_worlds": manifest["n_worlds"],
        "runner_sha256": runner_hash,
        "B_jsonl_sha256_verified": manifest["sha256"][str(B_PATH)],
        "summary": summary,
        "predeclared_gate": {
            "dual_accuracy_min": DUAL_ACCURACY_GATE,
            "mean_dual_correct_margin_must_be_positive": True,
        },
        "gate_pass": gate_pass,
        "next_step": (
            "Run frozen Condition-B mechanism."
            if gate_pass
            else
            "STOP. Do not run Condition B mechanism or any Condition C stage."
        ),
        "no_peeking_statement": (
            "This runner did not read C.jsonl and did not run any Condition-C model outputs."
        ),
    }

    write_jsonl(RESULT_DIR / "B_behavior_results.jsonl", results)
    save_json(RESULT_DIR / "B_behavior_summary.json", report)

    gate_name = "GATE_PASS.json" if gate_pass else "GATE_FAIL.json"
    save_json(
        RESULT_DIR / gate_name,
        {
            "stage": "B_behavior",
            "gate_pass": gate_pass,
            "accuracy_dual": summary["accuracy_dual"],
            "mean_correct_margin_dual": summary["mean_correct_margin_dual"],
            "runner_sha256": runner_hash,
        },
    )

    print()
    print("=" * 92)
    print("CONFIRMATORY B BEHAVIOR SUMMARY")
    print(f"dual accuracy:              {summary['accuracy_dual']:.4f}")
    print(f"single accuracy:            {summary['accuracy_single']:.4f}")
    print(f"mean dual correct margin:   {summary['mean_correct_margin_dual']:+.4f}")
    print(f"mean single correct margin: {summary['mean_correct_margin_single']:+.4f}")
    print(f"pair both-correct rate:     {summary['pair_both_correct_dual_rate']:.4f}")
    print(f"pair opposite-pred rate:    {summary['pair_opposite_prediction_dual_rate']:.4f}")
    print(f"B BEHAVIOR GATE PASS:       {gate_pass}")
    print()
    print("Wrote:")
    print(f"  {RESULT_DIR / 'B_behavior_summary.json'}")
    print(f"  {RESULT_DIR / 'B_behavior_results.jsonl'}")
    print(f"  {RESULT_DIR / gate_name}")
    print()

    if gate_pass:
        print("STOP HERE and bring back the summary/results.")
        print("Do not run C. The next artifact is the frozen B-mechanism gate runner.")
    else:
        print("STOP. Confirmatory B behavior gate failed.")
        print("Do not run B mechanism or any C stage.")


if __name__ == "__main__":
    main()
