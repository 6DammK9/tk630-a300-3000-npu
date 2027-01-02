#!/usr/bin/env python3
"""
02-export-onnx.py — export openPangu-Embedded-1B (CPU-only, patched remote code) to ONNX.

Runs in cann-3000-pangu-1b inside venv456 (transformers 4.56):
  docker exec -w /data/workspace-270101 cann-3000-pangu-1b bash -c \
      './venv456/bin/python -u 02-export-onnx.py [--dtype fp32|fp16] [--seq 64]'

Notes:
  * attn forced to "eager" (no SDPA/flash) so the graph is opset-11 friendly.
  * use_cache=False: single-pass export, KV cache excluded (LLM ONNX caveat #2).
  * weights >2GB are written via ONNX external-data format; the .onnx protobuf itself
    stays small, the real bytes live in the sibling .onnx.data file.
"""
import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path("/data/workspace-270101")
MP = "/data/models/openpangu--openPangu-Embedded-1B-model"

ap = argparse.ArgumentParser()
ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
ap.add_argument("--seq", type=int, default=64)
ap.add_argument("--opset", type=int, default=14)
args = ap.parse_args()

out_onnx = WS / f"openpangu-embedded-1b-{args.dtype}{('-seq' + str(args.seq)) if args.seq != 64 else ''}.onnx"

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True,
                                    local_files_only=True)
dtype = torch.float32 if args.dtype == "fp32" else torch.float16
model = AutoModelForCausalLM.from_pretrained(MP, trust_remote_code=True,
                                             torch_dtype=dtype, attn_implementation="eager",
                                             local_files_only=True)
model.config.use_cache = False
model.eval()
print(f"loaded in {time.time()-t0:.1f}s dtype={dtype} attn={model.config._attn_implementation}")

text = "大語言模型是什麼？"
ids = tok(text, return_tensors="pt")["input_ids"]
if ids.shape[1] < args.seq:  # pad to dummy seq len
    ids = torch.cat([ids, torch.zeros(1, args.seq - ids.shape[1], dtype=ids.dtype)], dim=1)
ids = ids[:, :args.seq]
mask = torch.ones_like(ids)
pos = torch.arange(args.seq).unsqueeze(0)

print("tracing (first pass warms up)...")
with torch.no_grad():
    ref = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
ref_logits = ref.logits

t0 = time.time()
with torch.no_grad():
    torch.onnx.export(
        model,
        {"input_ids": ids, "attention_mask": mask, "position_ids": pos},
        str(out_onnx),
        input_names=["input_ids", "attention_mask", "position_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "position_ids": {0: "batch", 1: "seq"},
                      "logits": {0: "batch", 1: "seq"}},
        opset_version=args.opset,
        do_constant_folding=True,
        use_external_data_format=True,   # weights >2GB need external data
    )
print(f"exported in {time.time()-t0:.1f}s")

# ---- size accounting ----
files = sorted(out_onnx.parent.glob(out_onnx.stem + "*"))
total = sum(f.stat().st_size for f in files)
print("\n== ONNX artifacts ==")
for f in files:
    print(f"  {f.name:55s} {f.stat().st_size/1e9:8.3f} GB")
print(f"  {'TOTAL':55s} {total/1e9:8.3f} GB")
print(f"  exceeds 2GB protobuf limit? {'YES -> external-data format used' if total > 2**31 else 'no'}")

# ---- validate graph ----
import onnx
g = onnx.load(str(out_onnx), load_external_data=False)
# Astolfo: ONNX Throws error here.
onnx.checker.check_model(onnx.load(str(out_onnx)))
print("opset:", [(o.domain or "ai.onnx", o.version) for o in g.opset_import],
      "ir:", g.ir_version)

# ---- parity vs PyTorch ----
import numpy as np
import onnxruntime as ort
feed = {"input_ids": ids.numpy(), "attention_mask": mask.numpy(), "position_ids": pos.numpy()}
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(str(out_onnx), so, providers=["CPUExecutionProvider"])
out = sess.run(None, feed)[0]
d = float(np.abs(torch.as_tensor(out, dtype=torch.float32) - ref_logits.float()).max())
print(f"max|onnx - torch| = {d:.3e}  (argmax last-pos match: "
      f"{int(out[0,-1].argmax()) == int(ref.logits[0,-1].argmax())})")
print("EXPORT DONE")
