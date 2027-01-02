"""Make F1/F2 frames + reference CPU-ORT logits at arbitrary --seq (pangu container)."""
import argparse

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--seq", type=int, default=64)
ap.add_argument("--onnx", default="openpangu-embedded-1b-fp16.onnx")
a = ap.parse_args()
SEQ = a.seq

MP = "/data/models/openpangu--openPangu-Embedded-1B-model"
tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True, local_files_only=True)
ids = tok("問題：什麼是大型語言模型？\n答案：", add_special_tokens=False)["input_ids"]
L = len(ids)
w1 = np.full((1, SEQ), 1, np.int64); w1[0, :L] = ids
a1 = np.ones((1, SEQ), np.int64)
p1 = np.arange(SEQ, dtype=np.int64)[None, :]
w2 = np.full((1, SEQ), 1, np.int64); w2[0, SEQ - L:] = ids
a2 = np.zeros((1, SEQ), np.int64); a2[0, SEQ - L:] = 1
p2 = np.zeros((1, SEQ), np.int64); p2[0, SEQ - L:] = np.arange(L)
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
for tag, w, at, p in (("f1", w1, a1, p1), ("f2", w2, a2, p2)):
    feed = {i.name: v for i, v in zip(s.get_inputs(), (w, at, p))}
    for i in s.get_inputs():  # stray gather scalar if present
        if i.name not in feed:
            feed[i.name] = np.array(SEQ - 1, np.int64)
    lg = s.run(None, feed)[0].astype(np.float32)
    np.savez(f"frames_s{SEQ}_{tag}.npz", input_ids=w, attention_mask=at, position_ids=p, cpu_logits=lg)
    print(f"s{SEQ} {tag}", "saved; cpu top3:", np.argsort(lg.reshape(-1))[-3:][::-1].tolist())
print("FRAMES DONE")
