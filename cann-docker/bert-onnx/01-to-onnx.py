#!/usr/bin/env python3
"""Export hfl/rbt3 loaded as BertForQuestionAnswering to ONNX (opset 11) for Ascend310/ATC."""
import json, logging, shutil, sys, time
from pathlib import Path

import torch
import onnx
import onnxruntime as ort
from safetensors.torch import save_file
from transformers import BertForQuestionAnswering, BertTokenizerFast

logging.basicConfig(level=logging.WARNING)

MODEL_DIR = Path("/data/models/hfl--rbt3")
OUT_DIR = Path("/data/models/rbt3-onnx")
ONNX_PATH = OUT_DIR / "rbt3_qa.onnx"
OPSET = 11
SEQ_LEN = 128

print("== 0. convert pytorch_model.bin -> model.safetensors ==")
shutil.copy2(MODEL_DIR / "config.json", OUT_DIR / "config.json")  # needed by from_pretrained(OUT_DIR)
# transformers 4.52 + torch 2.5.1 refuse torch.load on .bin (CVE-2025-32434); trusted local file, so convert.
ST_PATH = OUT_DIR / "model.safetensors"
if not ST_PATH.exists():
    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # tied weights (cls.predictions.decoder <-> word_embeddings) share storage; clone so safetensors can write them
    sd = {k: v.clone().contiguous() for k, v in sd.items()}
    save_file(sd, str(ST_PATH))
    print(f"  wrote {ST_PATH} ({ST_PATH.stat().st_size/1e6:.1f} MB, {len(sd)} tensors)")
else:
    print("  already present:", ST_PATH)

print("\n== 1. load as BertForQuestionAnswering (catch unexpected-key warnings) ==")
# rbt3 checkpoint is BertForMaskedLM; QA head (bert.qa_outputs) is NOT in the ckpt.
records = []
class Capture(logging.Handler):
    def emit(self, r):
        records.append(r.getMessage())
h = Capture(); h.setLevel(logging.WARNING)
logging.getLogger("transformers.modeling_utils").addHandler(h)

model = BertForQuestionAnswering.from_pretrained(OUT_DIR, attn_implementation="eager")
logging.getLogger("transformers.modeling_utils").removeHandler(h)
model.eval()
print("from_pretrained warnings:", records if records else "(none)")
cfg = model.config
print(f"loaded OK: layers={cfg.num_hidden_layers} hidden={cfg.hidden_size} vocab={cfg.vocab_size}")

print("\n== 2. PyTorch CPU sanity forward ==")
tok = BertTokenizerFast.from_pretrained(MODEL_DIR)
question = "昇騰910是什麼？"
context = "昇騰910是華為推出的AI處理器晶片，用於數據中心的人工智慧推理與訓練。"
enc = tok(question, context, return_tensors="pt", padding="max_length",
          truncation=True, max_length=SEQ_LEN)
print("input keys:", list(enc.keys()), "shape:", enc["input_ids"].shape)
with torch.no_grad():
    pt = model(**enc)
pt_start, pt_end = pt.start_logits.numpy().ravel(), pt.end_logits.numpy().ravel()
s, e = int(pt_start.argmax()), int(pt_end.argmax()) + 1
print("PyTorch QA answer span:", s, e, "->", repr(tok.convert_ids_to_tokens(enc["input_ids"][0][s:e])))

print("\n== 3. torch.onnx.export opset", OPSET, "==")
dummy = (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
t0 = time.time()
torch.onnx.export(
    model, dummy, str(ONNX_PATH),
    input_names=["input_ids", "attention_mask", "token_type_ids"],
    output_names=["start_logits", "end_logits"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "token_type_ids": {0: "batch_size", 1: "seq_len"},
        "start_logits": {0: "batch_size", 1: "seq_len"},
        "end_logits": {0: "batch_size", 1: "seq_len"},
    },
    opset_version=OPSET, do_constant_folding=True)
print(f"exported in {time.time()-t0:.1f}s -> {ONNX_PATH} ({ONNX_PATH.stat().st_size/1e6:.1f} MB)")

print("\n== 4. validate graph + parity vs PyTorch ==")
g = onnx.load(str(ONNX_PATH)); onnx.checker.check_model(g)
print("ir_version:", g.ir_version, "opset:", [ (o.domain or 'ai.onnx', o.version) for o in g.opset_import ])
print("graph inputs:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.graph.input])
print("graph outputs:", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.graph.output])

so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
onx = sess.run(None, {k: enc[k].numpy() for k in ("input_ids", "attention_mask", "token_type_ids")})
d0 = abs(onx[0].ravel() - pt_start).max(); d1 = abs(onx[1].ravel() - pt_end).max()
print(f"max|Δ| start={d0:.2e} end={d1:.2e}")
assert max(d0, d1) < 1e-3, "PyTorch vs ONNX mismatch!"
s2, e2 = int(onx[0].argmax()), int(onx[1].argmax()) + 1
print("ONNX answer span:", s2, e2, "->", repr(tok.convert_ids_to_tokens(enc["input_ids"][0][s2:e2])))
assert (s2, e2) == (s, e)

print("\n== 5. copy tokenizer/config into", OUT_DIR, "==")
for f in ["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "added_tokens.json"]:
    src = MODEL_DIR / f
    if src.exists():
        shutil.copy2(src, OUT_DIR / f); print("  copied", f)
print(json.dumps({"onnx": str(ONNX_PATH), "opset": OPSET,
                  "max_abs_diff_start": float(d0), "max_abs_diff_end": float(d1),
                  "size_mb": round(ONNX_PATH.stat().st_size/1e6, 1)}))
print("\nALL OK")
