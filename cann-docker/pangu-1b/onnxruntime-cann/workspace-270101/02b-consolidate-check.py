#!/usr/bin/env python3
"""02b v2: validate the per-tensor-external-data export as-is, parity vs PyTorch, size accounting."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path("/data/workspace-270101")
MP = "/data/models/openpangu--openPangu-Embedded-1B-model"
SRC = WS / "openpangu-embedded-1b-fp32.onnx"
bad = WS / "openpangu-embedded-1b-fp32-consolidated.onnx"
if bad.exists():
    bad.unlink()  # partial save from failed consolidation attempt

m = onnx.load(str(SRC), load_external_data=False)
onnx.checker.check_model(m)
consts = sum(1 for n in m.graph.node if n.op_type == "Constant")
print(f"checker OK | opset={[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]} "
      f"ir={m.ir_version} nodes={len(m.graph.node)} const-nodes={consts}")
print("inputs :", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                   for i in m.graph.input])
print("outputs:", [o.name for o in m.graph.output])

tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MP, trust_remote_code=True, torch_dtype=torch.float32,
                                             attn_implementation="eager", local_files_only=True)
model.config.use_cache = False
model.eval()
ids = tok("大語言模型是什麼？", return_tensors="pt")["input_ids"]
ids = torch.cat([ids, torch.zeros(1, 64 - ids.shape[1], dtype=ids.dtype)], 1)[:, :64]
mask = torch.ones_like(ids)
pos = torch.arange(64).unsqueeze(0)
with torch.no_grad():
    ref = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits.numpy()
del model
import gc; gc.collect()

so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(str(SRC), so, providers=["CPUExecutionProvider"])
base = {"input_ids": ids.numpy(), "attention_mask": mask.numpy(), "position_ids": pos.numpy()}
feed = {}
for inp in sess.get_inputs():
    feed[inp.name] = base.get(inp.name, np.array(0, dtype=np.int64))  # stray scalars -> 0
got = sess.run(None, feed)[0]
d = float(np.abs(got - ref).max())
print(f"parity: max|onnx-torch|={d:.3e} last-pos argmax match: "
      f"{int(got[0,-1].argmax()) == int(ref[0,-1].argmax())}")

# size accounting: model .onnx + every external file it references
files = {"onnx": SRC.stat().st_size}
for nd in m.graph.node:
    for attr in nd.attribute:
        if attr.name == "value" and attr.t.data_location == onnx.TensorProto.EXTERNAL:
            kv = {p.key: p.s.decode() for p in attr.t.external_data}
            p = WS / kv["location"]
            files[p.name] = p.stat().st_size
total = sum(files.values())
print(f"\nfiles: {len(files)}  TOTAL={total/1e9:.3f} GB  "
      f"exceeds 2GiB: {'YES' if total > 2**31 else 'no'}  (fp32 weights only: {1391497728*4/1e9:.3f} GB)")
print("02b DONE")
