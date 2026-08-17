#!/usr/bin/env python
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from dmbind.utils import save_json, write_jsonl

SEED = 202608170218
N_WORLDS = 64
DELIMITER = "### END OF HISTORIES ###"

PILOT_IDENTITIES = {"K", "M", "R", "T", "V", "Z", "Q", "N", "H", "J"}
PILOT_ITEMS = {
    "Varo", "Nemi", "Talen", "Sorel", "Mavi", "Korin", "Pela", "Daro",
    "Lumi", "Ravo", "Teri", "Sena", "Veli", "Naro", "Kemi", "Falo",
    "Beri", "Cavo", "Demi", "Eral", "Gavi", "Haro", "Iven", "Jora",
}

IDENTITIES = [
    "Arel", "Bexen", "Cira", "Doven", "Eris", "Faryn", "Galen", "Hesta",
    "Iria", "Joren", "Kesta", "Lorin", "Mera", "Nolen", "Orin", "Pavin",
    "Quen", "Ressa", "Savin", "Toma", "Ulen", "Vessa", "Warin", "Xara",
    "Yoren", "Zela", "Amon", "Brin", "Celyn", "Darin", "Elow", "Fera",
    "Gorin", "Halen", "Isen", "Jessa", "Korinza", "Lessa", "Miren", "Nava",
    "Orenza", "Pera", "Quorin", "Ravin", "Sela", "Toren", "Uria", "Voren",
]

ITEMS = [
    "Avelo", "Bramin", "Ceto", "Davil", "Emino", "Faron", "Gelis", "Havin",
    "Ivero", "Jalin", "Kavo", "Lerin", "Moro", "Neris", "Ovalo", "Piren",
    "Qavo", "Rilen", "Sato", "Tovin", "Umero", "Vasin", "Welo", "Xorin",
    "Yavo", "Zerin", "Amiro", "Belo", "Cavin", "Dorel", "Evaro", "Felis",
    "Garo", "Hemer", "Ivalo", "Jero", "Kalen", "Lavo", "Mirenzo", "Navo",
    "Orel", "Pavo", "Qerin", "Ravoza", "Selin", "Taro", "Uvelo", "Vero",
    "Warinzo", "Xelo", "Yerin", "Zavo", "Aner", "Borin", "Ceral", "Dovin",
    "Eleno", "Favin", "Gorel", "Haroza", "Ilen", "Javin", "Kero", "Lorinzo",
    "Mavo", "Nelor", "Ovin", "Perin", "Qelo", "Ravinzo", "Sero", "Talenzo",
    "Urin", "Velor", "Wavo", "Xerin", "Yelo", "Zorin", "Avaro", "Belin",
    "Coro", "Darinzo", "Evin", "Felor", "Gavinzo", "Helo", "Irin", "Jaro",
    "Kavin", "Lero", "Melin", "Noro", "Ovela", "Pelor", "Qarin", "Relo",
]

OUTDIR = Path("data/frozen/confirmatory_v1")
PROTOCOL = Path("notes/CONFIRMATORY_PROTOCOL_FROZEN.md")
CONFIG = Path("configs/confirmatory_v1.json")
SELF = Path("scripts/16_freeze_confirmatory_dataset.py")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def intro(condition: str) -> str:
    if condition == "B":
        return (
            "Two identities have separate stated preference records. "
            "Keep the records distinct until the final question."
        )
    if condition == "C":
        return (
            "Two identities have separate choice records. Keep the records distinct "
            "until the final question. Use only the observed choices to infer what "
            "each identity would choose between these same two items."
        )
    raise ValueError(condition)


def relation_lines(condition: str, identity: str, winner: str, loser: str) -> list[str]:
    if condition == "B":
        return [
            f"{identity} prefers {winner} to {loser}.",
            f"Between {loser} and {winner}, {identity} prefers {winner}.",
        ]
    if condition == "C":
        return [
            f"When offered {winner} and {loser}, {identity} chose {winner}.",
            f"On another occasion, when offered {loser} and {winner}, {identity} chose {winner}.",
        ]
    raise ValueError(condition)


def query_text(condition: str, query_identity: str, q_item: str, other_item: str) -> str:
    if condition == "B":
        return (
            f"Queried identity: {query_identity}\n"
            f"Question: Does {query_identity} prefer {q_item} to {other_item}?\n"
            "Answer only Yes or No."
        )
    if condition == "C":
        return (
            f"Queried identity: {query_identity}\n"
            f"Question: If {query_identity} were offered {q_item} and {other_item} now, "
            f"would {query_identity} choose {q_item}?\n"
            "Answer only Yes or No."
        )
    raise ValueError(condition)


def arrange(per_identity: dict[str, list[str]], identity_order: list[str], layout: str) -> list[str]:
    a, b = identity_order
    if layout == "blocked":
        return per_identity[a] + per_identity[b]
    if layout == "interleaved":
        return [per_identity[a][0], per_identity[b][0], per_identity[a][1], per_identity[b][1]]
    raise ValueError(layout)


def make_world(rng: random.Random, i: int) -> dict:
    id0, id1 = rng.sample(IDENTITIES, 2)
    x, y = rng.sample(ITEMS, 2)
    query_identity = rng.choice([id0, id1])
    query_item = x if i % 2 == 0 else y
    other_item = y if query_item == x else x
    identity_order = [id0, id1] if rng.random() < 0.5 else [id1, id0]
    layout = "blocked" if rng.random() < 0.5 else "interleaved"
    return {
        "world_id": f"confirm-{i:04d}",
        "identities": [id0, id1],
        "items": [x, y],
        "query_identity": query_identity,
        "query_item": query_item,
        "other_item": other_item,
        "identity_order": identity_order,
        "layout": layout,
    }


def gold(world: dict, assignment: dict[str, int]) -> str:
    x, y = world["items"]
    winner = x if assignment[world["query_identity"]] == 0 else y
    return "Yes" if world["query_item"] == winner else "No"


def rows_for_world(world: dict, condition: str) -> list[dict]:
    id0, id1 = world["identities"]
    x, y = world["items"]
    assignments = [{id0: 0, id1: 1}, {id0: 1, id1: 0}]
    rows = []

    for variant, assignment in enumerate(assignments):
        per_identity = {}
        for ident in [id0, id1]:
            winner, loser = (x, y) if assignment[ident] == 0 else (y, x)
            per_identity[ident] = relation_lines(condition, ident, winner, loser)

        history = "\n".join(arrange(per_identity, world["identity_order"], world["layout"]))
        prompt = (
            intro(condition)
            + "\n\n" + history
            + "\n\n" + DELIMITER + "\n"
            + query_text(condition, world["query_identity"], world["query_item"], world["other_item"])
        )

        single_history = "\n".join(per_identity[world["query_identity"]])
        single_intro = (
            "One identity has a stated preference record. Use the record to answer the final question."
            if condition == "B"
            else
            "One identity has a choice record. Use the observed choices to answer the final question. "
            "Do not assume an unobserved preference beyond what the choices support."
        )
        single_prompt = (
            single_intro
            + "\n\n" + single_history
            + "\n\n" + DELIMITER + "\n"
            + query_text(condition, world["query_identity"], world["query_item"], world["other_item"])
        )

        rows.append({
            **world,
            "split": "confirmatory_test",
            "condition": condition,
            "pair_id": f"{world['world_id']}-{condition}",
            "variant": variant,
            "assignment": {k: f"R{v}" for k, v in assignment.items()},
            "correct_label": gold(world, assignment),
            "prompt_text": prompt,
            "single_prompt_text": single_prompt,
        })
    return rows


def validate(worlds: list[dict], B: list[dict], C: list[dict]):
    errors = []

    if PILOT_IDENTITIES & set(IDENTITIES):
        errors.append(f"Identity vocabulary overlaps pilot: {sorted(PILOT_IDENTITIES & set(IDENTITIES))}")
    if PILOT_ITEMS & set(ITEMS):
        errors.append(f"Item vocabulary overlaps pilot: {sorted(PILOT_ITEMS & set(ITEMS))}")

    if len(worlds) != N_WORLDS:
        errors.append(f"Expected {N_WORLDS} worlds, got {len(worlds)}")
    if len(B) != 2 * N_WORLDS or len(C) != 2 * N_WORLDS:
        errors.append("Each condition must contain exactly two variants per world.")

    for condition, rows in [("B", B), ("C", C)]:
        by_pair = {}
        for r in rows:
            by_pair.setdefault(r["pair_id"], []).append(r)

        if len(by_pair) != N_WORLDS:
            errors.append(f"{condition}: expected {N_WORLDS} pair ids, got {len(by_pair)}")

        for pid, pair in by_pair.items():
            if len(pair) != 2:
                errors.append(f"{pid}: expected 2 variants, got {len(pair)}")
                continue
            a, b = sorted(pair, key=lambda r: r["variant"])

            for field in [
                "world_id", "identities", "items", "query_identity", "query_item",
                "other_item", "identity_order", "layout"
            ]:
                if a[field] != b[field]:
                    errors.append(f"{pid}: {field} changed across variants")

            ids = a["identities"]
            if not (
                a["assignment"][ids[0]] == b["assignment"][ids[1]]
                and a["assignment"][ids[1]] == b["assignment"][ids[0]]
            ):
                errors.append(f"{pid}: assignments are not exact swaps")

            if a["correct_label"] == b["correct_label"]:
                errors.append(f"{pid}: gold label did not flip")

            for r in pair:
                if r["prompt_text"].count(DELIMITER) != 1:
                    errors.append(f"{pid}/v{r['variant']}: delimiter count != 1")
                if r["prompt_text"].find("Queried identity:") < r["prompt_text"].find(DELIMITER):
                    errors.append(f"{pid}/v{r['variant']}: query identity appears before delimiter")

                pre = r["prompt_text"].split(DELIMITER, 1)[0]
                lines = [x.strip() for x in pre.splitlines() if x.strip()]
                if condition == "B":
                    history_lines = [x for x in lines if " prefers " in x and x.endswith(".")]
                else:
                    history_lines = [x for x in lines if " chose " in x and x.endswith(".")]
                if len(history_lines) != 4:
                    errors.append(
                        f"{pid}/v{r['variant']}: expected 4 condition-specific history sentences, got {len(history_lines)}"
                    )

    b_index = {(r["world_id"], r["variant"]): r for r in B}
    c_index = {(r["world_id"], r["variant"]): r for r in C}
    if set(b_index) != set(c_index):
        errors.append("B/C world-variant keys differ.")
    else:
        for key in b_index:
            for field in [
                "identities", "items", "query_identity", "query_item",
                "other_item", "identity_order", "layout", "assignment", "correct_label"
            ]:
                if b_index[key][field] != c_index[key][field]:
                    errors.append(f"{key}: B/C mismatch in {field}")

    for condition, rows in [("B", B), ("C", C)]:
        golds = [r["correct_label"] for r in rows]
        if golds.count("Yes") != golds.count("No"):
            errors.append(f"{condition} gold labels are not balanced.")

    if errors:
        raise RuntimeError("Confirmatory dataset validation failed:\n- " + "\n- ".join(errors))


def main():
    if OUTDIR.exists():
        raise SystemExit(
            f"{OUTDIR} already exists. Refusing to overwrite a confirmatory freeze. "
            "If this version must be abandoned, create confirmatory_v2 with a new seed."
        )

    for required in [PROTOCOL, CONFIG, SELF]:
        if not required.exists():
            raise SystemExit(f"Missing required freeze artifact: {required}")

    rng = random.Random(SEED)
    worlds = [make_world(rng, i) for i in range(N_WORLDS)]
    B = [row for w in worlds for row in rows_for_world(w, "B")]
    C = [row for w in worlds for row in rows_for_world(w, "C")]

    validate(worlds, B, C)

    OUTDIR.mkdir(parents=True, exist_ok=False)
    write_jsonl(OUTDIR / "worlds.jsonl", worlds)
    write_jsonl(OUTDIR / "B.jsonl", B)
    write_jsonl(OUTDIR / "C.jsonl", C)

    files_to_hash = [
        PROTOCOL, CONFIG, SELF,
        OUTDIR / "worlds.jsonl",
        OUTDIR / "B.jsonl",
        OUTDIR / "C.jsonl",
    ]
    manifest = {
        "protocol_version": "confirmatory_v1.0",
        "seed": SEED,
        "n_worlds": N_WORLDS,
        "model_id": "google/gemma-2-2b-it",
        "model_revision": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",
        "sha256": {str(p): sha256(p) for p in files_to_hash},
        "freeze_rules": [
            "Do not edit frozen files in place.",
            "Do not regenerate after seeing confirmatory outputs.",
            "Any required post-output repair creates confirmatory_v2 with a new seed.",
            "Sequential order: B behavior -> B mechanism -> C behavior -> C mechanism.",
        ],
    }
    save_json(OUTDIR / "manifest.json", manifest)
    (OUTDIR / "manifest.sha256").write_text(
        sha256(OUTDIR / "manifest.json") + "  manifest.json\n",
        encoding="utf-8",
    )
    (OUTDIR / ".FROZEN").write_text(
        "CONFIRMATORY V1 FROZEN\n"
        f"seed={SEED}\n"
        f"n_worlds={N_WORLDS}\n"
        "Do not overwrite this directory.\n",
        encoding="utf-8",
    )

    print("=" * 92)
    print("CONFIRMATORY V1 FROZEN")
    print(f"worlds: {len(worlds)}")
    print(f"B rows: {len(B)}")
    print(f"C rows: {len(C)}")
    print(f"output: {OUTDIR}")
    print("validation: PASS")
    print("hash manifest: written")
    print(".FROZEN marker: written")
    print()
    print("STOP HERE.")
    print("Do not run C behavior or activations yet.")
    print("Next stage is a separate B-behavior gate runner.")


if __name__ == "__main__":
    main()
