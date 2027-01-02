#!/usr/bin/env python3
"""Diagnose fp16 NaN: is it the torch CPU fp16 reference or the ORT fp16 graph?"""
from pathlib import Path
import numpy as np, torch, onnxruntime as ort
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path("/data/workspace-270101"); MP = "/data/models/openpangu--openPangu-Embedded-1B-model"
tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True, local_files_only=True)
ids = tok("大語言模型是什麼？", return_tensors="pt")["input_ids"]
ids = torch.cat([ids, torch.ones(1, 64 - ids.shape[1], dtype=ids.dtype)], 1)[:, :64]
mask = torch.ones_like(ids); pos = torch.arange(64).unsqueeze(0)

def fwd(dtype):
    m = AutoModelForCausalLM.from_pretrained(MP, trust_remote_code=True, torch_dtype=dtype,
                                             attn_implementation="eager", local_files_only=True)
    m.config.use_cache = False; m.eval()
    with torch.no_grad():
        out = m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -1, :]
    del m; return out.float().numpy()

r16 = fwd(torch.float16)
print("torch fp16-ref  NaN count:", int(np.isnan(r16).sum()), "max:", np.nanmax(np.abs(r16)))
r32 = fwd(torch.float32)
print("torch fp32-ref  NaN count:", int(np.isnan(r32).sum()))

so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(str(WS/"openpangu-embedded-1b-fp16.onnx"), so, providers=["CPUExecutionProvider"])
feed = {"input_ids": ids.numpy(), "attention_mask": mask.numpy(), "position_ids": pos.numpy(),
        "onnx::Gather_3": np.array(63, np.int64)}
got = s.run(None, feed)[0].astype(np.float32)
print("ORT   fp16-graph NaN count:", int(np.isnan(got).sum()))
if np.isnan(got).sum() == 0 and np.isnan(r32).sum() == 0:
    print("ORT-fp16 vs torch-fp32: max|d| =", float(np.abs(got - r32).max()),
          "argmax match:", int(got[0].argmax()) == int(r32[0].argmax()))
