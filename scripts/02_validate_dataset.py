#!/usr/bin/env python
import argparse,json
from pathlib import Path
from dmbind.utils import read_jsonl
from dmbind.validation import validate_rows,validate_token_lengths
ap=argparse.ArgumentParser(); ap.add_argument("--path",required=True); ap.add_argument("--use-tokenizer",action="store_true"); a=ap.parse_args()
rows=read_jsonl(a.path); errors=validate_rows(rows)
if a.use_tokenizer:
    p=Path("artifacts/preflight.json")
    if not p.exists(): errors.append("--use-tokenizer requested but preflight lock missing")
    else:
        from transformers import AutoTokenizer
        lock=json.loads(p.read_text()); tok=AutoTokenizer.from_pretrained(lock["model_id"],revision=lock["model_revision"]); errors += validate_token_lengths(rows,tok)
if errors:
    print("VALIDATION FAILED"); [print(" -",e) for e in errors]; raise SystemExit(1)
print("Rows checked:",len(rows)); print("VALIDATION PASSED")
