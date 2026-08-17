#!/usr/bin/env python
from pathlib import Path
import shutil
from datetime import datetime

MODELING = 'from __future__ import annotations\nimport json\nfrom pathlib import Path\nimport torch\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n\ndef _select_runtime():\n    if torch.cuda.is_available():\n        return "cuda", torch.bfloat16\n    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():\n        return "mps", torch.bfloat16\n    return "cpu", torch.float32\n\ndef _input_device(model):\n    try:\n        dev = model.get_input_embeddings().weight.device\n        if dev.type != "meta":\n            return dev\n    except Exception:\n        pass\n    for p in model.parameters():\n        if p.device.type != "meta":\n            return p.device\n    raise RuntimeError("Could not find a concrete model device.")\n\ndef load_locked_model(preflight_path="artifacts/preflight.json"):\n    with open(preflight_path, "r", encoding="utf-8") as f:\n        lock = json.load(f)\n    model_id = lock["model_id"]\n    revision = lock["model_revision"]\n    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)\n    device, dtype = _select_runtime()\n    model = AutoModelForCausalLM.from_pretrained(\n        model_id,\n        revision=revision,\n        device_map=device,\n        dtype=dtype,\n        use_safetensors=True,\n    )\n    model.eval()\n    lock = dict(lock)\n    lock["behavior_runtime_device"] = device\n    lock["behavior_runtime_dtype"] = str(dtype).replace("torch.", "")\n    lock["hf_device_map"] = getattr(model, "hf_device_map", None)\n    return model, tok, lock\n\ndef chat_prompt_ids(tok, user_text, device):\n    rendered = tok.apply_chat_template(\n        [{"role": "user", "content": user_text}],\n        tokenize=True,\n        add_generation_prompt=True,\n        return_dict=True,\n        return_tensors="pt",\n    )\n    ids = rendered if isinstance(rendered, torch.Tensor) else rendered["input_ids"]\n    if not isinstance(ids, torch.Tensor):\n        ids = torch.as_tensor(ids)\n    if ids.ndim == 1:\n        ids = ids.unsqueeze(0)\n    return ids.to(device)\n\n@torch.inference_mode()\ndef continuation_logprob(model, tok, pids, cont):\n    cids = tok(cont, add_special_tokens=False, return_tensors="pt")["input_ids"].to(pids.device)\n    full = torch.cat([pids, cids], dim=1)\n    out = model(input_ids=full, attention_mask=torch.ones_like(full))\n    pl, cl = pids.shape[1], cids.shape[1]\n    logits = out.logits[:, pl-1:pl-1+cl, :]\n    lp = torch.log_softmax(logits.float(), dim=-1)\n    return float(lp.gather(-1, cids.unsqueeze(-1)).squeeze(-1).sum().item())\n\ndef score_ab(model, tok, prompt_text):\n    device = _input_device(model)\n    ids = chat_prompt_ids(tok, prompt_text, device)\n    a = continuation_logprob(model, tok, ids, "A")\n    b = continuation_logprob(model, tok, ids, "B")\n    return {\n        "logp_A": a,\n        "logp_B": b,\n        "predicted_label": "A" if a > b else "B",\n        "margin_A_minus_B": a - b,\n        "prompt_tokens": int(ids.shape[1]),\n    }\n\ndef correct_margin(score, correct_label):\n    m = score["margin_A_minus_B"]\n    return m if correct_label == "A" else -m\n'
PREFLIGHT = '#!/usr/bin/env python\nfrom __future__ import annotations\nimport platform, sys\nfrom datetime import datetime, timezone\nimport torch, transformers, huggingface_hub\nfrom huggingface_hub import model_info, whoami\nfrom transformers import AutoTokenizer\nfrom dmbind.utils import load_json, save_json, sha256_text\n\ndef main():\n    cfg = load_json("configs/experiment.json")\n    model_id = cfg["model_id"]\n    mps_built = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_built())\n    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())\n    if torch.cuda.is_available():\n        device, dtype = "cuda", "bfloat16"\n    elif mps_available:\n        device, dtype = "mps", "bfloat16"\n    else:\n        device, dtype = "cpu", "float32"\n    print(f"Python:       {sys.version.split()[0]}")\n    print(f"Torch:        {torch.__version__}")\n    print(f"Transformers: {transformers.__version__}")\n    print(f"HF Hub:       {huggingface_hub.__version__}")\n    print(f"CUDA:         {torch.cuda.is_available()}")\n    print(f"MPS built:    {mps_built}")\n    print(f"MPS available:{mps_available}")\n    print(f"Runtime:      {device} / {dtype}")\n    if device == "mps":\n        x = torch.ones(1, device="mps", dtype=torch.bfloat16)\n        print(f"MPS bf16 test: PASS ({float((x+1).cpu().item())})")\n    me = whoami()\n    print(f"Hugging Face: logged in as {me.get(\'name\',\'<unknown>\')}")\n    info = model_info(model_id)\n    revision = info.sha\n    print(f"Model revision: {revision}")\n    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)\n    if not (tok.chat_template or ""):\n        raise SystemExit("Tokenizer has no chat template.")\n    lock = {\n        "timestamp_utc": datetime.now(timezone.utc).isoformat(),\n        "model_id": model_id,\n        "model_revision": revision,\n        "tokenizer_class": type(tok).__name__,\n        "chat_template_sha256": sha256_text(tok.chat_template),\n        "python": platform.python_version(),\n        "platform": platform.platform(),\n        "torch": torch.__version__,\n        "transformers": transformers.__version__,\n        "huggingface_hub": huggingface_hub.__version__,\n        "cuda_available": torch.cuda.is_available(),\n        "mps_built": mps_built,\n        "mps_available": mps_available,\n        "selected_runtime_device": device,\n        "selected_runtime_dtype": dtype,\n        "config": cfg,\n    }\n    save_json("artifacts/preflight.json", lock)\n    print("Wrote artifacts/preflight.json")\n    print("PREFLIGHT PASSED")\n\nif __name__ == "__main__":\n    main()\n'
SMOKE = '#!/usr/bin/env python\nimport time, torch\nfrom dmbind.modeling import load_locked_model, chat_prompt_ids\n\nstarted = time.time()\nprint("Loading locked model. Smoke test only.")\nmodel, tok, lock = load_locked_model()\nprint(f"MODEL LOAD PASSED in {time.time()-started:.1f}s")\ndevice = model.get_input_embeddings().weight.device\ndtype = model.get_input_embeddings().weight.dtype\nprint(f"device={device}")\nprint(f"dtype={dtype}")\nprint(f"hf_device_map={getattr(model, \'hf_device_map\', None)}")\nids = chat_prompt_ids(tok, "Reply with the single letter A.", device)\nwith torch.inference_mode():\n    out = model(input_ids=ids)\nprint(f"FORWARD PASS PASSED; logits shape={tuple(out.logits.shape)}")\n'

root = Path.cwd()
if not (root/"src/dmbind").exists():
    raise SystemExit("Run this from the digital-minds-binding repository root.")

backup = root/"artifacts/hotfix_02_backup"
backup.mkdir(parents=True, exist_ok=True)

for rel, content in {
    "src/dmbind/modeling.py": MODELING,
    "scripts/00_preflight.py": PREFLIGHT,
    "scripts/00b_model_load_smoke.py": SMOKE,
}.items():
    target = root/rel
    if target.exists():
        b = backup/rel
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, b)
    target.write_text(content, encoding="utf-8")

dev = root/"notes/DEVIATIONS.md"
with dev.open("a", encoding="utf-8") as f:
    ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    f.write(f"""
### {ts} — Hotfix 02: preserve Gemma native bfloat16 on MPS

**Stage:** development / pre-freeze
**What changed:** MPS loading now preserves native bfloat16 instead of converting to float16; added a bfloat16 preflight check and an isolated model-load smoke test.
**Why:** Condition-A loading stayed at 0/288 for >17 minutes at ~400% CPU. The interrupted traceback was inside Transformers dynamic weight materialization. Gemma-2-2b-it is natively bfloat16, so the prior fp16 policy imposed an unnecessary dtype conversion.
**What data/results had already been seen:** No Condition-A score; interruption occurred during model loading before row 1.
**Does this affect confirmatory status?** No. Development stage.
**Files affected:** `src/dmbind/modeling.py`, `scripts/00_preflight.py`, `scripts/00b_model_load_smoke.py`.

---
""")
print("Hotfix 02 applied.")
print("Next:")
print("  python scripts/00_preflight.py")
print("  python scripts/00b_model_load_smoke.py")
