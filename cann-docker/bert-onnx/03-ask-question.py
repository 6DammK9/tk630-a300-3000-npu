#!/usr/bin/env python3
"""
03-ask-question.py — one simple Chinese QA question through every backend, each in its own
subprocess (pyACL and onnxruntime-cann must NOT share a process on this build: segfault).

Backends:
  A. transformers (PyTorch CPU)            — needs pangu container
  B. onnxruntime CPU EP                    — both containers
  C. onnxruntime CANN EP (NPU via EP-ATC)  — needs sample container (onnxruntime-cann)
  D. .om via pyACL (AscendCL runtime)      — both containers; ATC-built om (and EP-dumped om,
                                             loadable only in the container whose CANN built it)

Usage:
  python3 03-ask-question.py            # orchestrates all passes + table
  python3 03-ask-question.py --pass acl|ort|torch --om <path> --label <name>   (internal)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

WS = Path("/data/workspace-261231")
MODEL_DIR = "/data/models/rbt3-onnx"
ONNX_PATH = MODEL_DIR + "/rbt3_qa.onnx"
OM_ATC = str(WS / "rbt3_qa_bs1_seq128.om")
TK = "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
DTYPES = {1: "float32", 2: "int32", 9: "int64", 28: "float16"}


# ============================ worker passes (run in child process) ============================
def pass_torch(out_path):
    import numpy as np
    import torch
    from transformers import BertForQuestionAnswering, BertTokenizerFast
    meta = json.loads((WS / "tokens.json").read_text())
    tok = BertTokenizerFast.from_pretrained(MODEL_DIR)
    enc = tok(meta["question"], meta["context"], return_tensors="pt",
              padding="max_length", truncation=True, max_length=128)
    m = BertForQuestionAnswering.from_pretrained(MODEL_DIR, attn_implementation="eager")
    m.eval()
    with torch.no_grad():
        o = m(**enc)
    np.savez(out_path, start=o.start_logits.numpy(), end=o.end_logits.numpy())


def pass_ort(out_path):
    import numpy as np
    import onnxruntime as ort
    z = np.load(WS / "feed.npz")
    feed = {k: z[k] for k in ("input_ids", "attention_mask", "token_type_ids")}
    provs = ort.get_available_providers()
    out = {}
    if "CPUExecutionProvider" in provs:
        s = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        r = s.run(None, feed)
        out["onnxrt CPU EP"] = (r[0], r[1])
    if "CANNExecutionProvider" in provs:
        s = ort.InferenceSession(ONNX_PATH,
                                 providers=[("CANNExecutionProvider", {"device_id": "0"}),
                                            "CPUExecutionProvider"])
        r = s.run(None, feed)
        out["onnxrt CANN EP"] = (r[0], r[1])
    np.savez(out_path, **{k + "__" + n: v for n, (st, en) in out.items()
                          for k, v in (("start", st), ("end", en))})


def pass_acl(om_path, out_path):
    import ctypes
    sys.path.insert(0, TK)
    import numpy as np
    import acl
    z = np.load(WS / "feed.npz")
    feed = {k: z[k] for k in ("input_ids", "attention_mask", "token_type_ids")}

    assert acl.init() == 0, "acl.init failed"
    assert acl.rt.set_device(0) == 0
    mid, ret = acl.mdl.load_from_file(om_path)
    assert ret == 0, f"load_from_file ret={ret}"
    desc = acl.mdl.create_desc()
    assert acl.mdl.get_desc(desc, mid) == 0

    ds_in, bufs_in, db_in = acl.mdl.create_dataset(), [], []
    for i in range(acl.mdl.get_num_inputs(desc)):
        nm = acl.mdl.get_input_name_by_index(desc, i)
        arr = np.ascontiguousarray(feed[nm], dtype=np.int64)
        ptr, mret = acl.rt.malloc(arr.nbytes, 0)
        assert mret == 0
        cret = acl.rt.memcpy(ptr, arr.nbytes, arr.ctypes.data, arr.nbytes, 3)  # HtoD
        assert cret == 0, f"memcpy h2d ret={cret}"
        db = acl.create_data_buffer(ptr, arr.nbytes)
        _, aret = acl.mdl.add_dataset_buffer(ds_in, db)
        assert aret == 0
        bufs_in.append(ptr)
        db_in.append(db)

    ds_out, out_ptrs, out_sizes, db_out = acl.mdl.create_dataset(), [], [], []
    n_out = acl.mdl.get_num_outputs(desc)
    for i in range(n_out):
        size = acl.mdl.get_output_size_by_index(desc, i)
        ptr, mret = acl.rt.malloc(size, 0)
        assert mret == 0
        db = acl.create_data_buffer(ptr, size)
        _, aret = acl.mdl.add_dataset_buffer(ds_out, db)
        assert aret == 0
        out_ptrs.append(ptr)
        out_sizes.append(size)
        db_out.append(db)

    eret = acl.mdl.execute(mid, ds_in, ds_out)
    assert eret == 0, f"execute ret={eret}"

    res, res_size = {}, {}
    out_names = []
    for i in range(n_out):
        nm = str(acl.mdl.get_output_name_by_index(desc, i))
        out_names.append(nm)
        key = "end" if "end_logits" in nm else "start"
        res[key] = out_ptrs[i]
        res_size[key] = out_sizes[i]
        res[key + "_dt"] = np.dtype(DTYPES.get(acl.mdl.get_output_data_type(desc, i), "float32"))
    for key in ("start", "end"):
        ptr, size = res[key], res_size[key]
        dt = res[key + "_dt"]
        host = (ctypes.c_char * size)()
        rret = acl.rt.memcpy(ctypes.addressof(host), size, ptr, size, 2)  # DtoH
        assert rret == 0, f"memcpy d2h ret={rret}"
        res[key] = np.frombuffer(host, dtype=dt).astype(np.float32)
    res = {k: res[k] for k in ("start", "end")}

    for p in bufs_in + out_ptrs:
        acl.rt.free(p)
    for d in db_in + db_out:
        acl.destroy_data_buffer(d)
    acl.mdl.destroy_dataset(ds_in)
    acl.mdl.destroy_dataset(ds_out)
    acl.mdl.unload(mid)
    np.savez(out_path, **res)


# ============================ orchestrator ============================
def main():
    a = sys.argv[1:]
    if a and a[0] == "--pass":
        kind = a[1]
        if kind == "torch":
            return pass_torch(a[a.index("--out") + 1])
        if kind == "ort":
            return pass_ort(a[a.index("--out") + 1])
        if kind == "acl":
            return pass_acl(a[a.index("--om") + 1], a[a.index("--out") + 1])

    omsp = sorted(str(p) for p in WS.glob("*_main_graph_*.om"))
    jobs = [
        (["torch"], "transformers (PyTorch CPU)", None),
        (["ort"], "onnxruntime", None),
        (["acl"], "acl OM (ATC-built)", OM_ATC),
    ] + [(["acl"], f"acl OM (EP-dumped)", p) for p in omsp]

    results = {}
    for i, (kind, label, om) in enumerate(jobs):
        out = f"/tmp/03_{i}.npz"
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--pass", kind[0], "--out", out]
        if om:
            cmd += ["--om", om]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WS))
        if r.returncode != 0 or not os.path.exists(out):
            tail = (r.stderr.strip().splitlines() or ["(no stderr)"])[-1]
            print(f"  [skip] {label}: rc={r.returncode} {tail[:130]}")
            continue
        z = np_load(out)
        files = list(z.files)
        if "start" in files and "end" in files:
            results[label] = (z["start"].reshape(1, -1), z["end"].reshape(1, -1))
        else:
            for n in sorted({f.split("__", 1)[1] for f in files}):
                results[n] = (z["start__" + n].reshape(1, -1), z["end__" + n].reshape(1, -1))

    meta = json.loads((WS / "tokens.json").read_text())
    tokens = meta["tokens"]

    def span(st, en):
        return int(np.argmax(st)), int(np.argmax(en))

    def span_text(s, e):
        return "".join(t.replace("##", "") for t in tokens[s:e + 1])

    ref = results.get("onnxrt CPU EP")
    print("\nquestion:", meta["question"])
    print("context :", meta["context"])
    print(f"\n{'backend':26s} {'span(s,e)':>10s}  {'max|Δ| vs onnx-CPU':>18s}  answer_text")
    for name, (st, en) in results.items():
        s, e = span(st, en)
        d = (float(np.abs(np.stack([st, en]) - np.stack(ref)).max()) if ref is not None else float("nan"))
        note = " *different random head" if name.startswith("transformers") else ""
        print(f"{name:26s} {str((s, e)):>10s}  {d:18.3e}  {span_text(s, e)!r}{note}")
    print("\nref = onnxrt CPU EP (fp32). transformers re-randomizes the untrained qa head on each")
    print("from_pretrained (its diff is expected); NPU rows (CANN EP / acl) differ only by fp16 AI-Core math.")


def np_load(p):
    import numpy as np
    return np.load(p)


import numpy as np  # noqa: E402  (main-process only)

if __name__ == "__main__":
    main()
