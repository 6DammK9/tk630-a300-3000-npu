"""04e: verify an ATC-compiled OM against CPU by correlating its logits with ALL-position
CPU logits (row-by-row match; detects miscompiled gather/precision damage). Run in a
container with onnxruntime CPU + transformers + acl (lab: pangu venv456).
Usage: python 04e-row-match.py <om.om> [seq] [baked_atc_onnx]
Good build: best row == seq-1, corr ~1.0, argmax match True."""
import ctypes
import sys

import numpy as np
import onnx

sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")
import acl  # noqa: E402
import onnxruntime as ort  # noqa: E402

WS = "/data/workspace-270101"
OM = sys.argv[1] if len(sys.argv) > 1 else f"{WS}/om_fp16/openpangu-embedded-1b-fp16.om"
SEQ = int(sys.argv[2]) if len(sys.argv) > 2 else 64
ATC_ONNX = sys.argv[3] if len(sys.argv) > 3 else f"{WS}/openpangu-embedded-1b-atc.onnx"
VOCAB = 153376

m = onnx.load(ATC_ONNX, load_external_data=False)
g = m.graph
gather = next(n for n in g.node if n.output[0] == "/Gather_output_0")
src = gather.input[0]
consumer = next(n for n in g.node if "/Gather_output_0" in n.input)
idx = list(consumer.input).index("/Gather_output_0")
consumer.input[idx] = src
old_out = g.output[0]
new_out = onnx.ValueInfoProto()
new_out.name = consumer.output[0]
new_out.type.CopyFrom(old_out.type)
tt = new_out.type.tensor_type
while len(tt.shape.dim) < 3:
    tt.shape.dim.add()
# elem_type already copied from the original graph output (fp16 or fp32 per source)
tt.shape.dim[0].dim_value = 1; tt.shape.dim[1].dim_value = SEQ; tt.shape.dim[2].dim_value = VOCAB
g.ClearField("output")
g.output.append(new_out)
ALL_ONNX = f"{WS}/tmp_allpos_s{SEQ}.onnx"
onnx.save(m, ALL_ONNX)

frames = {t: np.load(f"{WS}/frames_s{SEQ}_{t}.npz") for t in ("f1", "f2")}
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(ALL_ONNX, so, providers=["CPUExecutionProvider"])
allpos = {t: s.run(None, {k: frames[t][k] for k in
               ("input_ids", "attention_mask", "position_ids")})[0].astype(np.float32)[0]
          for t in ("f1", "f2")}

assert acl.init() == 0 and acl.rt.set_device(0) == 0
mid, r = acl.mdl.load_from_file(OM); assert r == 0
desc = acl.mdl.create_desc(); assert acl.mdl.get_desc(desc, mid) == 0
n_in = acl.mdl.get_num_inputs(desc)
h = [np.zeros((1, SEQ), np.int64) for _ in range(n_in)]
dev_in, ds_in, db_in = [], acl.mdl.create_dataset(), []
dev_out, ds_out, db_out = [], acl.mdl.create_dataset(), []
for i in range(n_in):
    p, r = acl.rt.malloc(h[i].nbytes, 0)
    db = acl.create_data_buffer(p, h[i].nbytes)
    dev_in.append(p); db_in.append(db); acl.mdl.add_dataset_buffer(ds_in, db)
osz = acl.mdl.get_output_size_by_index(desc, 0)
op, _ = acl.rt.malloc(osz, 0)
db = acl.create_data_buffer(op, osz)
acl.mdl.add_dataset_buffer(ds_out, db); dev_out.append(op); db_out.append(db)


def npu(fr):
    for dst, srcv in zip(h, (fr["input_ids"], fr["attention_mask"], fr["position_ids"])):
        dst[:] = srcv
    for i in range(n_in):
        acl.rt.memcpy(dev_in[i], h[i].nbytes, h[i].ctypes.data, h[i].nbytes, 3)
    assert acl.mdl.execute(mid, ds_in, ds_out) == 0
    buf = (ctypes.c_char * osz)()
    acl.rt.memcpy(ctypes.addressof(buf), osz, op, osz, 2)
    dt = np.float16 if osz == VOCAB * 2 else np.float32
    return np.frombuffer(buf, dtype=dt).astype(np.float32)


for tag in ("f1", "f2"):
    n = npu(frames[tag])
    A = allpos[tag]
    corr = [float(np.corrcoef(A[i], n)[0, 1]) for i in range(SEQ)]
    best = int(np.argmax(corr))
    print(f"s{SEQ} {tag}: best row = {best} (corr {corr[best]:.4f}, "
          f"max|d| {float(np.abs(A[best] - n).max()):.4f}) | row{SEQ-1} corr {corr[SEQ-1]:.4f} | "
          f"argmax match: {int(A[best].argmax()) == int(n.argmax())}")
for p in dev_in + dev_out:
    acl.rt.free(p)
for d in db_in + db_out:
    acl.destroy_data_buffer(d)
acl.mdl.unload(mid); acl.rt.reset_device(0); acl.finalize()
print("04e DONE")
