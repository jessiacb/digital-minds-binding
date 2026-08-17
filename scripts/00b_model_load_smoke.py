#!/usr/bin/env python
import time, torch
from dmbind.modeling import load_locked_model, chat_prompt_ids

started = time.time()
print("Loading locked model. Smoke test only.")
model, tok, lock = load_locked_model()
print(f"MODEL LOAD PASSED in {time.time()-started:.1f}s")
device = model.get_input_embeddings().weight.device
dtype = model.get_input_embeddings().weight.dtype
print(f"device={device}")
print(f"dtype={dtype}")
print(f"hf_device_map={getattr(model, 'hf_device_map', None)}")
ids = chat_prompt_ids(tok, "Reply with the single letter A.", device)
with torch.inference_mode():
    out = model(input_ids=ids)
print(f"FORWARD PASS PASSED; logits shape={tuple(out.logits.shape)}")
