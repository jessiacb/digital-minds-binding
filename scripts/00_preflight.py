#!/usr/bin/env python
from __future__ import annotations
import platform, sys
from datetime import datetime, timezone
import torch, transformers, huggingface_hub
from huggingface_hub import model_info, whoami
from transformers import AutoTokenizer
from dmbind.utils import load_json, save_json, sha256_text

def main():
    cfg = load_json("configs/experiment.json")
    model_id = cfg["model_id"]
    mps_built = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_built())
    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if torch.cuda.is_available():
        device, dtype = "cuda", "bfloat16"
    elif mps_available:
        device, dtype = "mps", "bfloat16"
    else:
        device, dtype = "cpu", "float32"
    print(f"Python:       {sys.version.split()[0]}")
    print(f"Torch:        {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"HF Hub:       {huggingface_hub.__version__}")
    print(f"CUDA:         {torch.cuda.is_available()}")
    print(f"MPS built:    {mps_built}")
    print(f"MPS available:{mps_available}")
    print(f"Runtime:      {device} / {dtype}")
    if device == "mps":
        x = torch.ones(1, device="mps", dtype=torch.bfloat16)
        print(f"MPS bf16 test: PASS ({float((x+1).cpu().item())})")
    me = whoami()
    print(f"Hugging Face: logged in as {me.get('name','<unknown>')}")
    info = model_info(model_id)
    revision = info.sha
    print(f"Model revision: {revision}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if not (tok.chat_template or ""):
        raise SystemExit("Tokenizer has no chat template.")
    lock = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_revision": revision,
        "tokenizer_class": type(tok).__name__,
        "chat_template_sha256": sha256_text(tok.chat_template),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_built": mps_built,
        "mps_available": mps_available,
        "selected_runtime_device": device,
        "selected_runtime_dtype": dtype,
        "config": cfg,
    }
    save_json("artifacts/preflight.json", lock)
    print("Wrote artifacts/preflight.json")
    print("PREFLIGHT PASSED")

if __name__ == "__main__":
    main()
