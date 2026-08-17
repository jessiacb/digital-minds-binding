from __future__ import annotations
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_locked_model(preflight="artifacts/preflight.json"):
    lock=json.loads(Path(preflight).read_text(encoding="utf-8")); mid=lock["model_id"]; rev=lock["model_revision"]
    tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model=AutoModelForCausalLM.from_pretrained(mid,revision=rev,device_map="auto",torch_dtype=dtype); model.eval()
    return model,tok,lock


def prompt_ids(tok,text,device):
    ids=tok.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
    return ids.to(device)

@torch.inference_mode()
def continuation_logprob(model,tok,pids,cont):
    cids=tok(cont,add_special_tokens=False,return_tensors="pt")["input_ids"].to(pids.device)
    full=torch.cat([pids,cids],dim=1); out=model(input_ids=full,attention_mask=torch.ones_like(full))
    start=pids.shape[1]; n=cids.shape[1]
    logits=out.logits[:,start-1:start-1+n,:].float(); lp=torch.log_softmax(logits,dim=-1)
    return float(lp.gather(-1,cids.unsqueeze(-1)).squeeze(-1).sum().item())


def score_ab(model,tok,text):
    device=next(model.parameters()).device; ids=prompt_ids(tok,text,device)
    a=continuation_logprob(model,tok,ids,"A"); b=continuation_logprob(model,tok,ids,"B")
    return {"logp_A":a,"logp_B":b,"predicted_label":"A" if a>b else "B","margin_A_minus_B":a-b,"prompt_tokens":int(ids.shape[1])}


def correct_margin(score,gold):
    return score["margin_A_minus_B"] if gold=="A" else -score["margin_A_minus_B"]
