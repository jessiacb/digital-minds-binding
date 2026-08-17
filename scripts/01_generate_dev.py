#!/usr/bin/env python
import argparse
from collections import Counter
from pathlib import Path
from dmbind.generator import generate_dataset
from dmbind.utils import load_json,write_jsonl,save_json,sha256_file

ap=argparse.ArgumentParser(); ap.add_argument("--n-pairs",type=int,default=10); ap.add_argument("--seed",type=int,default=20260816); ap.add_argument("--out",default="data/dev/dev.jsonl"); a=ap.parse_args()
cfg=load_json("configs/experiment.json")
rows=generate_dataset(a.n_pairs,a.seed,cfg["delimiter"],cfg["prompt_template_id"],cfg["min_pairwise_disagreements"]); write_jsonl(a.out,rows)
man={"purpose":"development only; not confirmatory evidence","seed":a.seed,"n_worlds":a.n_pairs,"n_rows":len(rows),"rows_by_condition":dict(Counter(r["condition"] for r in rows)),"sha256":sha256_file(a.out)}; save_json(Path(a.out).with_suffix(".manifest.json"),man)
print(f"Wrote {len(rows)} rows to {a.out}"); print("SHA256:",man["sha256"])
