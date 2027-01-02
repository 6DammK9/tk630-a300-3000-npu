"""04b: forensic A/B of OM(NPU) vs ORT-CPU fp16 on identical frames.
F1 = parity frame (64 real tokens, mask all 1) — graph verified vs torch here (1.3e-4)
F2 = left-padded serving frame (10 real tokens at the right edge, mask 0 on pads)
Prints max|d-logits| and top-5 tokens per backend per frame."""
import ctypes
import sys

import numpy as np

sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")
import acl  # noqa: E402
import onnxruntime as ort  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

OM = "/data/workspace-270101/om_fp16/openpangu-embedded-1b-fp16.om"
ONNX = "/data/workspace-270101/openpangu-embedded-1b-fp16.onnx"
MP = "/data/models/openpangu--openPangu-Embedded-1B-model"
SEQ = 64
tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True, local_files_only=True)
ids = tok("問題：什麼是大型語言模型？\n答案：", add_special_tokens=False)["input_ids"]
L = len(ids)

def frame_leftpad():
    w = np.full((1, SEQ), 1, np.int64); w[0, SEQ - L:] = ids
    am = np.zeros((1, SEQ), np.int64);  am[0, SEQ - L:] = 1
    ps = np.zeros((1, SEQ), np.int64);  ps[0, SEQ - L:] = np.arange(L)
    return w, am, ps

def frame_parity():
    w = np.full((1, SEQ), 1, np.int64); w[0, :L] = ids   # RIGHT-aligned, all mask=1
    am = np.ones((1, SEQ), np.int64)
    ps = np.arange(SEQ, dtype=np.int64)[None, :]
    return w, am, ps

# ---- ORT CPU fp16 (last-pos logits; padded row63 = pad token for parity frame) ----
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
def ort_run(fr):
    w, am, ps = fr
    out = sess.run(None, {"input_ids": w, "attention_mask": am, "position_ids": ps,
                          "onnx::Gather_3": np.array(63, np.int64)})[0]
    return np.asarray(out).astype(np.float32).reshape(-1)

# ---- ACL NPU ----
assert acl.init() == 0 and acl.rt.set_device(0) == 0
mid, r = acl.mdl.load_from_file(OM); assert r == 0
desc = acl.mdl.create_desc(); assert acl.mdl.get_desc(desc, mid) == 0
n_in = acl.mdl.get_num_inputs(desc)
h = [np.zeros((1, SEQ), np.int64) for _ in range(n_in)]
dev_in, ds_in, db_in = [], acl.mdl.create_dataset(), []
dev_out, ds_out, db_out = [], acl.mdl.create_dataset(), []
for i in range(n_in):
    p, r = acl.rt.malloc(h[i].nbytes, 0); assert r == 0
    db = acl.create_data_buffer(p, h[i].nbytes); _, r = acl.mdl.add_dataset_buffer(ds_in, db); assert r == 0
    dev_in.append(p); db_in.append(db)
osz = acl.mdl.get_output_size_by_index(desc, 0)
op, r = acl.rt.malloc(osz, 0); assert r == 0
db = acl.create_data_buffer(op, osz); _, r = acl.mdl.add_dataset_buffer(ds_out, db); assert r == 0
dev_out.append(op); db_out.append(db)

def npu_run(fr):
    for dst, src in zip(h, fr):
        dst[:] = src
    for i in range(n_in):
        assert acl.rt.memcpy(dev_in[i], h[i].nbytes, h[i].ctypes.data, h[i].nbytes, 3) == 0
    assert acl.mdl.execute(mid, ds_in, ds_out) == 0
    buf = (ctypes.c_char * osz)()
    assert acl.rt.memcpy(ctypes.addressof(buf), osz, op, osz, 2) == 0
    return np.frombuffer(buf, dtype=np.float16).astype(np.float32)

for name, fr in (("F1 parity(mask all-1, right-aligned)", frame_parity()),
                 ("F2 left-pad serving", frame_leftpad())):
    o, n = ort_run(fr), npu_run(fr)
    top_o, top_n = np.argsort(o)[-5:][::-1], np.argsort(n)[-5:][::-1]
    print(f"{name}\n  max|d| ORT-NPU = {float(np.abs(o - n).max()):.4f}  corr = {np.corrcoef(o, n)[0,1]:.4f}")
    print(f"  ORT top5: {[(int(t), tok.decode([int(t)])) for t in top_o]}")
    print(f"  NPU top5: {[(int(t), tok.decode([int(t)])) for t in top_n]}")
for p in dev_in + dev_out: acl.rt.free(p)
for d in db_in + db_out: acl.destroy_data_buffer(d)
acl.mdl.destroy_dataset(ds_in); acl.mdl.destroy_dataset(ds_out); acl.mdl.unload(mid)
acl.rt.reset_device(0); acl.finalize()
print("04b DONE")
