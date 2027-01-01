"""
Doc: https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html#samples
Model: /data/models/rbt3-onnx/rbt3_qa.onnx  (hfl/rbt3 as BertForQuestionAnswering, opset 11, from step 01)
Goal: see whether onnxruntime-cann triggers an on-the-fly ATC build (writes CANNExecutionProvider_main_graph_*.om
      + kernel_meta/ into cwd) and whether the graph actually executes on this Ascend310 (PCIe 19e5:d100) card.
Run:  docker exec -w /data/workspace-261231 cann-3000-sample python3 02-test-in-runtime.py
"""

import glob
import time

import numpy as np
import onnx
import onnxruntime as ort

MODEL_PATH = "/data/models/rbt3-onnx/rbt3_qa.onnx"
SEQ_LEN = 128

model = onnx.load(MODEL_PATH)
print("IR version:", model.ir_version)
print("Opset version:", model.opset_import[0].version)
print("Available providers:", ort.get_available_providers())

# token ids for int64 inputs (random but fixed seed; qa head is untrained, values are meaningless)
rng = np.random.default_rng(0)
feed = {
    "input_ids": rng.integers(100, 21000, size=(1, SEQ_LEN), dtype=np.int64),
    "attention_mask": np.ones((1, SEQ_LEN), dtype=np.int64),
    "token_type_ids": np.zeros((1, SEQ_LEN), dtype=np.int64),
}

before = set(glob.glob("*_main_graph_*.om")) | set(glob.glob("kernel_meta/*"))

t0 = time.time()
session = ort.InferenceSession(
    MODEL_PATH,
    providers=[("CANNExecutionProvider", {"device_id": "0"}), "CPUExecutionProvider"],
)
print(f"session created in {time.time()-t0:.1f}s; active providers: {session.get_providers()}")

t0 = time.time()
outputs = session.run(None, feed)
first = time.time() - t0
print(f"first run: {first:.2f}s  (long => ATC/graph build happened here)")
print("Output shapes:", [o.shape for o in outputs])

t0 = time.time()
outputs = session.run(None, feed)
print(f"second run: {(time.time()-t0)*1000:.1f} ms")

new = sorted((set(glob.glob("*_main_graph_*.om")) | set(glob.glob("kernel_meta/*"))) - before)
print("new artifacts in cwd:", new or "(none — no on-the-fly build / cache reused)")

for name, o in zip(("start_logits", "end_logits"), outputs):
    print(f"{name}: finite={np.isfinite(o).all()} min={o.min():.4f} max={o.max():.4f} argmax={o.argmax()}")

# parity vs CPU EP for the same graph (CANN runs fp16 on AI Core, so ~1e-2 is expected, not a bug)
cpu = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
ref = cpu.run(None, feed)
d = max(float(np.abs(a - b).max()) for a, b in zip(outputs, ref))
print(f"max|CANN - CPU(fp32)| = {d:.3e}")
