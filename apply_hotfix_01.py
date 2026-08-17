from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

MODELING = '''from __future__ import annotations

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
'''

PREFLIGHT = '''#!/usr/bin/env python
from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone

import huggingface_hub
import torch
import transformers
from huggingface_hub import model_info, whoami
from transformers import AutoTokenizer

from dmbind.utils import load_json, save_json, sha256_text


def selected_runtime():
    if torch.cuda.is_available():
        return "cuda", "bfloat16"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "float16"
    return "cpu", "float32"


def main():
    cfg = load_json("configs/experiment.json")
    model_id = cfg["model_id"]

    mps_built = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_built())
    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    runtime_device, runtime_dtype = selected_runtime()

    print(f"Python:       {sys.version.split()[0]}")
    print(f"Torch:        {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"HF Hub:       {huggingface_hub.__version__}")
    print(f"CUDA:         {torch.cuda.is_available()}")
    print(f"MPS built:    {mps_built}")
    print(f"MPS available:{mps_available}")
    print(f"Runtime:      {runtime_device} / {runtime_dtype}")

    try:
        me = whoami()
        print(f"Hugging Face: logged in as {me.get('name', '<unknown>')}")
    except Exception as exc:
        raise SystemExit(f"Hugging Face authentication failed. Run `hf auth login`.\\n{exc}")

    try:
        info = model_info(model_id)
        revision = info.sha
        if not revision:
            raise RuntimeError("Hub returned no model commit SHA")
        print(f"Model revision: {revision}")
    except Exception as exc:
        raise SystemExit(f"Could not resolve {model_id}.\\n{exc}")

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    chat_template = tok.chat_template or ""
    if not chat_template:
        raise SystemExit("Tokenizer has no chat template; do not improvise one silently.")

    lock = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_revision": revision,
        "tokenizer_class": type(tok).__name__,
        "chat_template_sha256": sha256_text(chat_template),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "selected_runtime_device": runtime_device,
        "selected_runtime_dtype": runtime_dtype,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        "config": cfg,
    }
    save_json("artifacts/preflight.json", lock)
    print("Wrote artifacts/preflight.json")
    print("PREFLIGHT PASSED")


if __name__ == "__main__":
    main()
'''

CONFIG = {
    "schema_version": "1.0",
    "model_id": "google/gemma-2-2b-it",
    "delimiter": "### END OF HISTORIES ###",
    "n_items": 6,
    "n_identities": 2,
    "min_pairwise_disagreements": 6,
    "answer_candidates": ["A", "B"],
    "dev_seed": 20260816,
    "conditions": ["A", "B", "C"],
    "behavior_gate_accuracy": 0.80,
    "prompt_template_id": "v1_base",
    "runtime_policy": {"cuda": "bfloat16", "mps": "float16", "cpu": "float32"},
}


def main():
    root = Path.cwd()
    if not (root / "src/dmbind").exists():
        raise SystemExit("Run this from the digital-minds-binding repository root.")

    backup = root / "artifacts/hotfix_01_backup"
    backup.mkdir(parents=True, exist_ok=True)

    replacements = {
        "src/dmbind/modeling.py": MODELING,
        "scripts/00_preflight.py": PREFLIGHT,
        "configs/experiment.json": json.dumps(CONFIG, indent=2) + "\n",
    }

    for rel, content in replacements.items():
        target = root / rel
        if target.exists():
            b = backup / rel
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, b)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    deviations = root / "notes/DEVIATIONS.md"
    deviations.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    with deviations.open("a", encoding="utf-8") as f:
        f.write(
            f"\n### {timestamp} — Hotfix 01: Condition-A startup crash\n\n"
            "**Stage:** development / pre-freeze\n"
            "**What changed:** Normalize chat-template output to a Tensor; replace deprecated `torch_dtype`; use explicit whole-model MPS+fp16 on Apple Silicon (CUDA+bfloat16 on CUDA; CPU+float32 otherwise).\n"
            "**Why:** First Condition-A run crashed before scoring because `apply_chat_template` returned a BatchEncoding-like object and the code tried to access `.device` on it. The original Mac loader also used float32 plus `device_map=auto`, causing disk/meta offload.\n"
            "**What data/results had already been seen:** No Condition-A behavioral score was produced.\n"
            "**Does this affect confirmatory status?** No; development stage, before target results.\n"
            "**Files affected:** `src/dmbind/modeling.py`, `scripts/00_preflight.py`, `configs/experiment.json`.\n\n---\n"
        )

    print("Hotfix 01 applied.")
    print(f"Backups saved under: {backup}")
    print("Deviation log updated.")
    print("NEXT: python scripts/00_preflight.py")


if __name__ == "__main__":
    main()
