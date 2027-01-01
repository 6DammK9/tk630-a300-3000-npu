#!/usr/bin/env python3
"""03a: build the demo QA feed + references (runs in cann-3000-pangu-1b, has transformers).
Writes to /data/workspace-261231: feed.npz, tokens.json, ref_torch.npz, ref_onnx_cpu.npz
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import BertForQuestionAnswering, BertTokenizerFast

WS = Path("/data/workspace-261231")
MODEL_DIR = Path("/data/models/rbt3-onnx")
ONNX_PATH = MODEL_DIR / "rbt3_qa.onnx"

QUESTION = "华为昇腾310是什么？"
CONTEXT = "华为昇腾310是一款面向边缘场景的AI推理芯片，于2018年发布，提供16 TOPS的INT8算力。"

tok = BertTokenizerFast.from_pretrained(MODEL_DIR)
enc = tok(QUESTION, CONTEXT, return_tensors="pt", padding="max_length",
          truncation=True, max_length=128)
feed = {k: enc[k].numpy().astype(np.int64) for k in
        ("input_ids", "attention_mask", "token_type_ids")}
np.savez(WS / "feed.npz", **feed)
tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
(WS / "tokens.json").write_text(json.dumps(
    {"question": QUESTION, "context": CONTEXT, "tokens": tokens}, ensure_ascii=False))

model = BertForQuestionAnswering.from_pretrained(MODEL_DIR, attn_implementation="eager")
model.eval()
with torch.no_grad():
    out = model(**enc)
np.savez(WS / "ref_torch.npz", start=out.start_logits.numpy(), end=out.end_logits.numpy())

sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
so = sess.run(None, feed)
np.savez(WS / "ref_onnx_cpu.npz", start=so[0], end=so[1])
print("OK: feed.npz tokens.json ref_torch.npz ref_onnx_cpu.npz written to", WS)
print("ref torch span:", int(out.start_logits.argmax()), int(out.end_logits.argmax()),
      "| onnx-cpu span:", int(so[0].argmax()), int(so[1].argmax()))
