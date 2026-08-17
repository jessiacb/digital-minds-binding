#!/usr/bin/env python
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
        raise SystemExit(f"Hugging Face authentication failed. Run `hf auth login`.\n{exc}")

    try:
        info = model_info(model_id)
        revision = info.sha
        if not revision:
            raise RuntimeError("Hub returned no model commit SHA")
        print(f"Model revision: {revision}")
    except Exception as exc:
        raise SystemExit(f"Could not resolve {model_id}.\n{exc}")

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
