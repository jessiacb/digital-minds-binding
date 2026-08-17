from __future__ import annotations
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def _select_runtime():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32

def _input_device(model):
    try:
        dev = model.get_input_embeddings().weight.device
        if dev.type != "meta":
            return dev
    except Exception:
        pass
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    raise RuntimeError("Could not find a concrete model device.")

def load_locked_model(preflight_path="artifacts/preflight.json"):
    with open(preflight_path, "r", encoding="utf-8") as f:
        lock = json.load(f)
    model_id = lock["model_id"]
    revision = lock["model_revision"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    device, dtype = _select_runtime()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        device_map=device,
        dtype=dtype,
        use_safetensors=True,
    )
    model.eval()
    lock = dict(lock)
    lock["behavior_runtime_device"] = device
    lock["behavior_runtime_dtype"] = str(dtype).replace("torch.", "")
    lock["hf_device_map"] = getattr(model, "hf_device_map", None)
    return model, tok, lock

def chat_prompt_ids(tok, user_text, device):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    ids = rendered if isinstance(rendered, torch.Tensor) else rendered["input_ids"]
    if not isinstance(ids, torch.Tensor):
        ids = torch.as_tensor(ids)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return ids.to(device)

@torch.inference_mode()
def continuation_logprob(model, tok, pids, cont):
    cids = tok(cont, add_special_tokens=False, return_tensors="pt")["input_ids"].to(pids.device)
    full = torch.cat([pids, cids], dim=1)
    out = model(input_ids=full, attention_mask=torch.ones_like(full))
    pl, cl = pids.shape[1], cids.shape[1]
    logits = out.logits[:, pl-1:pl-1+cl, :]
    lp = torch.log_softmax(logits.float(), dim=-1)
    return float(lp.gather(-1, cids.unsqueeze(-1)).squeeze(-1).sum().item())

def score_ab(model, tok, prompt_text):
    device = _input_device(model)
    ids = chat_prompt_ids(tok, prompt_text, device)
    a = continuation_logprob(model, tok, ids, "A")
    b = continuation_logprob(model, tok, ids, "B")
    return {
        "logp_A": a,
        "logp_B": b,
        "predicted_label": "A" if a > b else "B",
        "margin_A_minus_B": a - b,
        "prompt_tokens": int(ids.shape[1]),
    }

def correct_margin(score, correct_label):
    m = score["margin_A_minus_B"]
    return m if correct_label == "A" else -m
