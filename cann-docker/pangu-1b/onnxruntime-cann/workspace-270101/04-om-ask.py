#!/usr/bin/env python3
"""04: ASK the compiled NPU model (om_fp16/openpangu-embedded-1b-fp16.om) a question.

Backend: pyACL (AscendCL) directly on the Ascend310 — transformers is used ONLY for
tokenization (it has no OM runtime; same split as chapter 4 of the reference article).
Each generated token costs one full prefill through the OM (graph was exported with
use_cache=False and outputs last-position logits only), seq window fixed at 64.

Run in the PANGU container (has tokenizer + acl; no ORT-CANN EP in this process):
  docker exec -w /data/workspace-270101 cann-3000-pangu-1b ./venv456/bin/python -u 04-om-ask.py ["可选:自定义问题"]
"""
import ctypes
import sys
import time

import numpy as np

sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")
import acl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

OM = "/data/workspace-270101/om_fp16/openpangu-embedded-1b-fp16.om"
if "--om" in sys.argv:
    OM = sys.argv[sys.argv.index("--om") + 1]
MP = "/data/models/openpangu--openPangu-Embedded-1B-model"
SEQ, MAX_NEW = 64, 40
DTYPES = {1: np.float32, 2: np.int32, 9: np.int64, 28: np.float16}

QUESTION = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "--om" else "什麼是大型語言模型？"
prompt = f"問題：{QUESTION}\n答案："

tok = AutoTokenizer.from_pretrained(MP, use_fast=False, trust_remote_code=True, local_files_only=True)
ids = tok(prompt, add_special_tokens=False)["input_ids"]
print(f"prompt: {prompt!r} -> {len(ids)} tokens (window {SEQ})")
assert len(ids) + 1 <= SEQ

# ---- ACL setup (conventions verified on this build in workspace-261231) ----
assert acl.init() == 0 and acl.rt.set_device(0) == 0
mid, ret = acl.mdl.load_from_file(OM)
assert ret == 0, f"load_from_file ret={ret}"
desc = acl.mdl.create_desc()
assert acl.mdl.get_desc(desc, mid) == 0
n_in = acl.mdl.get_num_inputs(desc)
in_names = [str(acl.mdl.get_input_name_by_index(desc, i)) for i in range(n_in)]
print("OM inputs:", in_names, "| outputs:", acl.mdl.get_num_outputs(desc))

host = [np.zeros((1, SEQ), dtype=np.int64) for _ in range(n_in)]
dev_in, ds_in, db_in = [], acl.mdl.create_dataset(), []
dev_out, ds_out, db_out = [], acl.mdl.create_dataset(), []
for i, nm in enumerate(in_names):
    ptr, r = acl.rt.malloc(host[i].nbytes, 0)
    assert r == 0
    db = acl.create_data_buffer(ptr, host[i].nbytes)
    _, r = acl.mdl.add_dataset_buffer(ds_in, db)
    assert r == 0
    dev_in.append(ptr); db_in.append(db)
out_sz = acl.mdl.get_output_size_by_index(desc, 0)
# ATC metadata on this build mislabels the fp16 OM output as float32; trust the byte size
out_dt = np.float16 if out_sz % 2 == 0 and out_sz // 2 == 153376 else np.float32
out_ptr, r = acl.rt.malloc(out_sz, 0)
assert r == 0
db = acl.create_data_buffer(out_ptr, out_sz)
_, r = acl.mdl.add_dataset_buffer(ds_out, db)
assert r == 0
dev_out.append(out_ptr); db_out.append(db)
print(f"OM output: {out_sz} bytes, dtype {np.dtype(out_dt).name}")

# ---- fill frame: LEFT-pad (real tokens end at row 63, which is where the graph
# reads logits). Positions 0..L-1 on real tokens; mask=0 on pads — causal mask
# then reproduces the exact unpadded compute. ----
def set_frame(seq):
    start = SEQ - len(seq)
    host[0][:] = 1
    host[0][0, start:] = seq
    host[1][:] = 0
    host[1][0, start:] = 1
    host[2][:] = 0
    host[2][0, start:] = np.arange(len(seq))
    for i in range(n_in):
        arr = np.ascontiguousarray(host[i])
        assert acl.rt.memcpy(dev_in[i], arr.nbytes, arr.ctypes.data, arr.nbytes, 3) == 0  # HtoD

eos = tok.eos_token_id
gen, times = list(ids), []
for step in range(MAX_NEW):
    set_frame(gen)
    t0 = time.perf_counter()
    assert acl.mdl.execute(mid, ds_in, ds_out) == 0
    buf = (ctypes.c_char * out_sz)()
    assert acl.rt.memcpy(ctypes.addressof(buf), out_sz, out_ptr, out_sz, 2) == 0  # DtoH
    times.append((time.perf_counter() - t0) * 1000)
    logits = np.frombuffer(buf, dtype=out_dt).astype(np.float32)  # [1*vocab], last-pos logits
    if step == 0:
        print(f"[diag] step0 logits: NaN={int(np.isnan(logits).sum())} of {logits.size}, "
              f"finite range [{np.nanmin(logits):.2f}, {np.nanmax(logits):.2f}]")
    nxt = int(logits.argmax())
    if eos is not None and nxt == eos:
        break
    gen.append(nxt)
    if len(gen) >= SEQ:
        break
    if step == 0:
        print(f"[prefill {len(ids)} tok] {times[0]:.1f} ms")

ans = tok.decode(gen[len(ids):], skip_special_tokens=True)
print(f"\nQ: {QUESTION}\nA (OM fp16 on NPU): {ans!r}")
print(f"\n{len(gen) - len(ids)} tokens | prefill {times[0]:.1f} ms | "
      f"mean {np.mean(times[1:]):.1f} ms/token | -> {1000 / np.mean(times[1:]):.2f} tok/s"
      f"  (each step re-prefills: no KV cache in this graph)")

for p in dev_in + dev_out:
    acl.rt.free(p)
for d in db_in + db_out:
    acl.destroy_data_buffer(d)
acl.mdl.destroy_dataset(ds_in); acl.mdl.destroy_dataset(ds_out)
acl.mdl.unload(mid)
acl.rt.reset_device(0); acl.finalize()
print("04 DONE")
