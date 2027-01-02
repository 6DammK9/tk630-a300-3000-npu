"""06: HBM scaling + OOM-behavior probe (pangu container; stop om-api first for clean numbers).
For each seq OM: free-mem before, load OM, free-mem after, one execute with a
real token prefix, timing, then unload. Errors are printed as raw pyACL return
codes (that's what NPU OOM looks like: error codes, not kernel panics).
Measured: OOM-at-load = ret 245000; card total per npu-smi = 7759 MiB.
"""
import ctypes
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")
import acl  # noqa: E402

WS = "/data/workspace-270101"
SEQS = [int(x) for x in sys.argv[1:]] or [64, 256, 1024, 4096, 8192, 16384]
VOCAB = 153376

def hbm_used():
    out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        # device row: "| 0  0 | 0000:04:00.0 | 0  3827 / 7759 |" (last two ints = used/total MiB)
        # the CHIP row ("| 16 310 | OK |...") numbers are NOT memory — don't match on " 310 ".
        if __import__("re").search(r"\|\s*0\s+0\s+\|\s*[0-9a-fA-F:]+\.0", line):
            nums = [int(x) for x in __import__("re").findall(r"\d+", line)]
            if len(nums) >= 2:
                return nums[-2], nums[-1]
    return None, None

used0, total = hbm_used()
print(f"baseline (om-api stopped): used={used0}MiB total={total}MiB")
assert acl.init() == 0 and acl.rt.set_device(0) == 0

def run_seq(S):
    om = f"{WS}/om_s{S}/model.om" if S not in (64, 256) else (
        f"{WS}/om_fp32_forcefp32/model.om" if S == 64 else f"{WS}/om_fp32_s256_forcefp32/model.om")
    mid, ret = acl.mdl.load_from_file(om)
    u1, _ = hbm_used()
    if ret != 0:
        print(f"s{S}: LOAD FAILED ret={ret} (used {u1}MiB) <- OOM-at-load signature")
        return
    desc = acl.mdl.create_desc()
    assert acl.mdl.get_desc(desc, mid) == 0
    n_in = acl.mdl.get_num_inputs(desc)
    h = [np.zeros((1, S), np.int64) for _ in range(n_in)]
    h[0][0, :8] = np.arange(100, 108)          # a few real token ids
    h[1][:] = 1 if S <= 256 else 0
    h[1][0, :8] = 1
    h[2][0, :8] = np.arange(8)
    dev_in, ds_in, dbs = [], acl.mdl.create_dataset(), []
    for i in range(n_in):
        p, r = acl.rt.malloc(h[i].nbytes, 0)
        if r != 0:
            print(f"s{S}: INPUT MALLOC FAILED ret={r} need={h[i].nbytes}B")
            acl.mdl.unload(mid)
            return
        db = acl.create_data_buffer(p, h[i].nbytes)
        acl.mdl.add_dataset_buffer(ds_in, db); dev_in.append(p); dbs.append(db)
        acl.rt.memcpy(p, h[i].nbytes, h[i].ctypes.data, h[i].nbytes, 3)
    osz = acl.mdl.get_output_size_by_index(desc, 0)
    op, r = acl.rt.malloc(osz, 0)
    ds_out = acl.mdl.create_dataset()
    acl.mdl.add_dataset_buffer(ds_out, acl.create_data_buffer(op, osz))
    u2, _ = hbm_used()
    t0 = time.perf_counter()
    eret = acl.mdl.execute(mid, ds_in, ds_out)
    ms = (time.perf_counter() - t0) * 1000
    u3, _ = hbm_used()
    ok = ""
    if eret == 0:
        buf = (ctypes.c_char * min(osz, 153376 * 2))()
        acl.rt.memcpy(ctypes.addressof(buf), min(osz, VOCAB * 2), op, min(osz, VOCAB * 2), 2)
        dt = np.float16 if osz == VOCAB * 2 else np.float32
        lg = np.frombuffer(buf, dtype=dt).astype(np.float32)
        ok = f"argmax={int(lg.argmax())} finite={np.isfinite(lg).all()}"
    print(f"s{S}: load ok | hbm used before={u2}MiB after-exec={u3}MiB | input_buf={h[0].nbytes}B "
          f"| execute ret={eret} ({ms:.0f} ms/token) {ok}" + (" <- OOM-at-execute signature" if eret else ""))
    for p in dev_in + [op]:
        acl.rt.free(p)
    for d in dbs:
        acl.destroy_data_buffer(d)
    acl.mdl.unload(mid)
    time.sleep(1)

for S in SEQS:
    run_seq(S)

# OOM-at-load demo: load the s256 OM 3x concurrently (3 x ~3.6GB > 7759MiB card)
print("== triple-load OOM demo ==")
mids = []
for k in range(3):
    mret, ret = acl.mdl.load_from_file(f"{WS}/om_fp32_s256_forcefp32/model.om")
    u, _ = hbm_used()
    print(f"  load#{k+1}: ret={ret} hbm_used={u}MiB")
    if ret == 0:
        mids.append(mret)
for m in mids:
    acl.mdl.unload(m)

acl.rt.reset_device(0); acl.finalize()
print("06 DONE")
