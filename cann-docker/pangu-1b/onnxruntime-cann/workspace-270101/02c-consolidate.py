#!/usr/bin/env python3
"""02c: consolidate torch's loose per-tensor external-data files into ONE .data,
validate the graph, and do a parity check vs PyTorch. Reports fp32 total size.

Prereq: run 02-export-onnx.py first (it writes openpangu-embedded-1b-fp32.onnx +
~290 loose per-tensor weight files in this dir; it CRASHES on its own final
checker step because it reloads the >2GB model into RAM -- that's expected, the
weights are already on disk). Then run THIS.

Run (needs the 4.53.2 venv + patched remote code):
  docker exec -w /data/workspace-270101 cann-3000-pangu-1b ./venv456/bin/python -u 02c-consolidate.py
"""
import gc
from pathlib import Path

import numpy as np
import onnx
from onnx import external_data_helper
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path("/data/workspace-270101")
MP = "/data/models/openpangu--openPangu-Embedded-1B-model"
SRC = WS / "openpangu-embedded-1b-fp32.onnx"
OUT = WS / "openpangu-embedded-1b.onnx"
DATA = "openpangu-embedded-1b.onnx.data"
SEQ = 64                       # the export bakes seq==64 into the graph
GATHER_SCALAR = SEQ - 1        # value the stray 'onnx::Gather_3' input wants (last pos)

assert SRC.exists(), f"run 02-export-onnx.py first ({SRC} missing)"

print("consolidating ->", OUT)
m = onnx.load(str(SRC), load_external_data=True)               # weights from the loose files
external_data_helper.convert_model_to_external_data(
    m, all_tensors_to_one_file=True, location=DATA, size_threshold=4096,
    convert_attribute=True)
onnx.save_model(m, str(OUT))
del m; gc.collect()

proto_gb = OUT.stat().st_size / 1e9
data_gb = (WS / DATA).stat().st_size / 1e9
print(f"proto file = {proto_gb:.4f} GB, single data file = {data_gb:.3f} GB, "
      f"TOTAL = {(proto_gb+data_gb):.3f} GB  (exceeds 2GiB: {'YES' if proto_gb+data_gb>2**31/1e9 else 'no'})")

# remove the loose external files now consolidated into DATA (keep scripts + .onnx/.data)
keep = {OUT.name, DATA}
removed = 0
for p in WS.iterdir():
    if p.is_file() and p.suffix not in (".py", ".npz", ".json", ".log", ".om", ".onnx", ".data") \
       and p.name not in keep and p.name.startswith(("model.", "onnx__")):
        p.unlink(); removed += 1
print("removed loose files:", removed)

onnx.checker.check_model(str(OUT))
m2 = onnx.load(str(OUT), load_external_data=False)
print("checker OK | opset:", [(o.domain or 'ai.onnx', o.version) for o in m2.opset_import],
      "| inputs:", [i.name for i in m2.graph.input], "| outputs:", [o.name for o in m2.graph.output])

# ---- parity vs PyTorch, padded to the baked SEQ length ----
tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MP, trust_remote_code=True, torch_dtype=torch.float32,
                                             attn_implementation="eager", local_files_only=True)
model.config.use_cache = False
model.eval()
ids = tok("大語言模型是什麼？", return_tensors="pt")["input_ids"]
ids = torch.cat([ids, torch.ones(1, SEQ - ids.shape[1], dtype=ids.dtype)], 1)[:, :SEQ]
mask = torch.ones_like(ids)
pos = torch.arange(SEQ).unsqueeze(0)
with torch.no_grad():
    ref = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits.numpy()
del model; gc.collect()

base = {"input_ids": ids.numpy(), "attention_mask": mask.numpy(), "position_ids": pos.numpy()}
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(str(OUT), so, providers=["CPUExecutionProvider"])
feed = {i.name: base.get(i.name, np.array(GATHER_SCALAR, dtype=np.int64)) for i in sess.get_inputs()}
got = np.asarray(sess.run(None, feed)[0])
print("onnx logits shape:", got.shape, "(2-D [batch,vocab] = last-position logits fast-path)")

ref_last = ref[:, -1, :]                                   # [batch, vocab]
got_last = got if got.ndim == 2 else got[:, -1, :]
d = float(np.abs(got_last - ref_last).max())
print(f"parity LAST-POS: max|Δ|={d:.3e}  argmax match: "
      f"{int(got_last[0].argmax()) == int(ref_last[0].argmax())}  "
      f"token={tok.decode([int(got_last[0].argmax())])!r}")
print("02c DONE")
