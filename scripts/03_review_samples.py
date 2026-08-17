#!/usr/bin/env python
import argparse
from collections import defaultdict
from dmbind.utils import read_jsonl
ap=argparse.ArgumentParser(); ap.add_argument("--path",required=True); ap.add_argument("--n",type=int,default=6); a=ap.parse_args()
by=defaultdict(list)
for r in read_jsonl(a.path): by[r["pair_id"]].append(r)
for idx,pid in enumerate(sorted(by)):
    if idx>=a.n: break
    pair=sorted(by[pid],key=lambda r:r["cf_variant"]); print("\n"+"="*90); print("PAIR",pid,"profiles=",pair[0]["profiles"],"test=",pair[0]["test_pair"],"options=",pair[0]["option_order"])
    for r in pair: print("\n--- variant",r["cf_variant"],"assignment",r["assignment"],"correct",r["correct_label"],"---\n",r["prompt_text"])
print("\nCHECK MANUALLY: same ingredients; exact ownership swap; test pair not demonstrated; answer flips; query comes after both histories and options; no accidental clue.")
