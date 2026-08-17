from collections import defaultdict
from .generator import adjacent, preferred

REQUIRED = {"schema_version","split","world_id","pair_id","condition","cf_variant","seed","identities","items","profiles","assignment","query_identity","test_pair","option_order","correct_label","history_layout","demonstrations","template_id","delimiter","prompt_text","single_identity_prompt_text"}


def validate_rows(rows):
    errors=[]; by=defaultdict(list)
    for i,r in enumerate(rows):
        miss=REQUIRED-set(r)
        if miss: errors.append(f"row {i}: missing {sorted(miss)}")
        by[r.get("pair_id","missing")].append(r)
    for pid,pair in by.items():
        if len(pair)!=2: errors.append(f"{pid}: expected 2 variants, got {len(pair)}"); continue
        a,b=sorted(pair,key=lambda r:r["cf_variant"])
        for f in ["world_id","condition","identities","items","profiles","query_identity","test_pair","option_order","history_layout","identity_block_order","template_id","delimiter"]:
            if a[f]!=b[f]: errors.append(f"{pid}: {f} changed across pair")
        ids=a["identities"]
        if not (b["assignment"][ids[0]]==a["assignment"][ids[1]] and b["assignment"][ids[1]]==a["assignment"][ids[0]]): errors.append(f"{pid}: assignment not exactly swapped")
        if a["correct_label"]==b["correct_label"]: errors.append(f"{pid}: correct label did not flip")
        p0,p1=tuple(a["profiles"]["R0"]),tuple(a["profiles"]["R1"]); x,y=a["test_pair"]
        if preferred(p0,x,y)==preferred(p1,x,y): errors.append(f"{pid}: profiles agree on test pair")
        for p in (p0,p1):
            if (x,y) in adjacent(p) or (y,x) in adjacent(p): errors.append(f"{pid}: test pair directly demonstrated")
        for r in (a,b):
            shown={frozenset((d["winner"],d["loser"])) for d in r["demonstrations"]}
            if frozenset(r["test_pair"]) in shown: errors.append(f"{pid}/v{r['cf_variant']}: test pair leaked")
        if a["prompt_text"].split(a["delimiter"],1)[1] != b["prompt_text"].split(b["delimiter"],1)[1]: errors.append(f"{pid}: post-delimiter suffix differs")
    return errors


def validate_token_lengths(rows, tokenizer):
    errors=[]; by=defaultdict(list)
    for r in rows: by[r["pair_id"]].append(r)
    for pid,pair in by.items():
        if len(pair)!=2: continue
        a,b=sorted(pair,key=lambda r:r["cf_variant"])
        ap=a["prompt_text"].split(a["delimiter"],1)[0]+a["delimiter"]
        bp=b["prompt_text"].split(b["delimiter"],1)[0]+b["delimiter"]
        la=len(tokenizer(ap,add_special_tokens=False)["input_ids"]); lb=len(tokenizer(bp,add_special_tokens=False)["input_ids"])
        if la!=lb: errors.append(f"{pid}: pre-boundary token lengths differ ({la} vs {lb})")
    return errors
