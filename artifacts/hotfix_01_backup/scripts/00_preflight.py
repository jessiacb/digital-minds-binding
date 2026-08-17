#!/usr/bin/env python
from datetime import datetime,timezone
import platform
import torch,transformers,huggingface_hub
from huggingface_hub import model_info,whoami
from transformers import AutoTokenizer
from dmbind.utils import load_json,save_json,sha256_text

cfg=load_json("configs/experiment.json"); mid=cfg["model_id"]
try: print("HF user:",whoami().get("name","<unknown>"))
except Exception as e: raise SystemExit(f"Authentication failed. Run `hf auth login` and accept Gemma terms.\n{e}")
try: rev=model_info(mid).sha
except Exception as e: raise SystemExit(f"Cannot resolve {mid}.\n{e}")
if not rev: raise SystemExit("No model commit SHA returned.")
try: tok=AutoTokenizer.from_pretrained(mid,revision=rev)
except Exception as e: raise SystemExit(f"Cannot load locked tokenizer.\n{e}")
if not tok.chat_template: raise SystemExit("Tokenizer has no chat template; do not improvise one.")
lock={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"model_id":mid,"model_revision":rev,"tokenizer_class":type(tok).__name__,"chat_template_sha256":sha256_text(tok.chat_template),"python":platform.python_version(),"torch":torch.__version__,"transformers":transformers.__version__,"huggingface_hub":huggingface_hub.__version__,"cuda_available":torch.cuda.is_available(),"cuda_version":torch.version.cuda,"gpu_names":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],"config":cfg}
save_json("artifacts/preflight.json",lock)
print("Model:",mid); print("Revision:",rev); print("Wrote artifacts/preflight.json"); print("PREFLIGHT PASSED")
