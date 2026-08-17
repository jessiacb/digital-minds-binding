from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _select_runtime():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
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
    raise RuntimeError("Could not find a concrete model device; parameters appear to be on meta.")


def load_locked_model(preflight_path="artifacts/preflight.json"):
    with open(preflight_path, "r", encoding="utf-8") as f:
        lock = json.load(f)

    model_id = lock["model_id"]
    revision = lock["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

    runtime_device, runtime_dtype = _select_runtime()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        device_map=runtime_device,
        dtype=runtime_dtype,
    )
    model.eval()

    lock = dict(lock)
    lock["behavior_runtime_device"] = runtime_device
    lock["behavior_runtime_dtype"] = str(runtime_dtype).replace("torch.", "")
    lock["hf_device_map"] = getattr(model, "hf_device_map", None)
    return model, tokenizer, lock


def chat_prompt_ids(tokenizer, user_text, device):
    messages = [{"role": "user", "content": user_text}]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    # Transformers may return either a Tensor or a BatchEncoding-like object.
    if isinstance(rendered, torch.Tensor):
        input_ids = rendered
    else:
        try:
            input_ids = rendered["input_ids"]
        except Exception as exc:
            raise TypeError(
                f"Unexpected apply_chat_template return type: {type(rendered)!r}"
            ) from exc

    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.as_tensor(input_ids)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    return input_ids.to(device)


@torch.inference_mode()
def continuation_logprob(model, tokenizer, prompt_ids, continuation):
    candidate_ids = tokenizer(
        continuation,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(prompt_ids.device)

    if candidate_ids.numel() == 0:
        raise ValueError(f"empty continuation: {continuation!r}")

    full = torch.cat([prompt_ids, candidate_ids], dim=1)
    attention_mask = torch.ones_like(full)
    out = model(input_ids=full, attention_mask=attention_mask)
    logits = out.logits

    prompt_len = prompt_ids.shape[1]
    candidate_len = candidate_ids.shape[1]
    prediction_logits = logits[:, prompt_len - 1 : prompt_len - 1 + candidate_len, :]
    log_probs = torch.log_softmax(prediction_logits.float(), dim=-1)
    token_log_probs = log_probs.gather(-1, candidate_ids.unsqueeze(-1)).squeeze(-1)
    return float(token_log_probs.sum().item())


def score_ab(model, tokenizer, prompt_text):
    device = _input_device(model)
    prompt_ids = chat_prompt_ids(tokenizer, prompt_text, device)
    logp_a = continuation_logprob(model, tokenizer, prompt_ids, "A")
    logp_b = continuation_logprob(model, tokenizer, prompt_ids, "B")
    pred = "A" if logp_a > logp_b else "B"
    return {
        "logp_A": logp_a,
        "logp_B": logp_b,
        "predicted_label": pred,
        "margin_A_minus_B": logp_a - logp_b,
        "prompt_tokens": int(prompt_ids.shape[1]),
    }


def correct_margin(score, correct_label):
    margin = score["margin_A_minus_B"]
    return margin if correct_label == "A" else -margin
