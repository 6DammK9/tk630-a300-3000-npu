"""01b: verify openPangu-Embedded-1B loads and runs CPU-only (short gen)."""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

mp = "/data/models/openpangu--openPangu-Embedded-1B-model"

t0 = time.time()
tok = AutoTokenizer.from_pretrained(mp, use_fast=False, trust_remote_code=True,
                                    local_files_only=True)
print(f"tokenizer ok in {time.time()-t0:.1f}s")

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(mp, trust_remote_code=True,
                                             torch_dtype="auto", local_files_only=True)
model.eval()
print(f"model loaded in {time.time()-t0:.1f}s | device={model.device} "
      f"dtype={next(model.parameters()).dtype} attn={model.config._attn_implementation}")

ids = tok("Give me a short introduction to large language model.",
          return_tensors="pt").to(model.device)
t0 = time.time()
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=16, do_sample=False, eos_token_id=45892)
print(f"generate 16 tokens in {time.time()-t0:.1f}s")
print("text:", repr(tok.decode(out[0], skip_special_tokens=True)[:400]))
print("CPU-ONLY LOAD OK")
