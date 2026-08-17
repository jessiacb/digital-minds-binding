#!/usr/bin/env python
import argparse
from collections import defaultdict
from pathlib import Path
from dmbind.utils import read_jsonl,write_jsonl,save_json
from dmbind.modeling import load_locked_model,score_ab,correct_margin

ap=argparse.ArgumentParser(); ap.add_argument("--path",required=True); ap.add_argument("--condition",choices=["A","B","C"],required=True); ap.add_argument("--split",default="dev"); ap.add_argument("--max-records",type=int); a=ap.parse_args()
source=[r for r in read_jsonl(a.path) if r["condition"]==a.condition and r["split"]==a.split]; source=source[:a.max_records] if a.max_records else source
if not source: raise SystemExit("No matching rows")
model,tok,lock=load_locked_model(); out=[]
for i,r in enumerate(source,1):
    d=score_ab(model,tok,r["prompt_text"]); s=score_ab(model,tok,r["single_identity_prompt_text"])
    row={"world_id":r["world_id"],"pair_id":r["pair_id"],"condition":r["condition"],"cf_variant":r["cf_variant"],"correct_label":r["correct_label"],**d,"correct":d["predicted_label"]==r["correct_label"],"correct_margin":correct_margin(d,r["correct_label"]),"single_predicted_label":s["predicted_label"],"single_logp_A":s["logp_A"],"single_logp_B":s["logp_B"],"single_correct":s["predicted_label"]==r["correct_label"],"single_correct_margin":correct_margin(s,r["correct_label"]),"model_id":lock["model_id"],"model_revision":lock["model_revision"]}; out.append(row)
    print(f"[{i}/{len(source)}] {r['pair_id']} v{r['cf_variant']} gold={r['correct_label']} pred={d['predicted_label']} margin={row['correct_margin']:+.3f}")
by=defaultdict(list)
for r in out: by[r["pair_id"]].append(r)
pairs=[p for p in by.values() if len(p)==2]; n=len(out)
summary={"condition":a.condition,"split":a.split,"n_rows":n,"n_counterfactual_pairs":len(pairs),"accuracy_dual":sum(r["correct"] for r in out)/n,"accuracy_single":sum(r["single_correct"] for r in out)/n,"mean_correct_margin_dual":sum(r["correct_margin"] for r in out)/n,"mean_correct_margin_single":sum(r["single_correct_margin"] for r in out)/n,"pair_both_correct_rate":sum(all(x["correct"] for x in p) for p in pairs)/len(pairs),"pair_opposite_prediction_rate":sum(len({x["predicted_label"] for x in p})==2 for p in pairs)/len(pairs),"model_id":lock["model_id"],"model_revision":lock["model_revision"]}
summary["delta_accuracy_dual_minus_single"]=summary["accuracy_dual"]-summary["accuracy_single"]; summary["delta_margin_dual_minus_single"]=summary["mean_correct_margin_dual"]-summary["mean_correct_margin_single"]
p=Path(f"results/behavior_{a.condition}_{a.split}.jsonl"); write_jsonl(p,out); save_json(p.with_suffix(".summary.json"),summary)
print("\nSUMMARY"); [print(k,":",v) for k,v in summary.items()]; print("Wrote",p)
