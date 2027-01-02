#!/usr/bin/env python3
"""02d: one-pass LLM -> ONNX exporter for the lab box (openPangu-Embedded-1B).

Pipeline (single script, replaces 02-export-onnx.py + 02c-consolidate.py):
  1. load HF model on CPU (patched remote code; needs transformers==4.53.2 venv)
  2. compute PyTorch reference logits (last position) while weights are in RAM
  3. TRY a plain single-file ONNX export -> on a >1B model this hits the
     2 GiB protobuf limit (EncodeError). We catch it, print the issue, delete
     the partial file, and continue the only way that works:
  4. external-data export (torch writes a small .onnx + ~290 loose per-tensor
     weight files in the run dir)
  5. consolidate the loose files into ONE .onnx + ONE .onnx.data, then delete
     the loose files and the intermediate .onnx stub
  6. onnx.checker via path (in-RAM serialization would fail again >2GB)
  7. parity check vs the step-2 reference at the baked seq length

Run:
  docker exec -w /data/workspace-270101 cann-3000-pangu-1b \
      ./venv456/bin/python -u 02d-export-onepass.py [--dtype fp32|fp16] [--seq 64] [--opset 14] [--model DIR] [--out NAME]
"""
import argparse
import gc
import shutil
import traceback
from pathlib import Path

import numpy as np
import onnx
from onnx import external_data_helper
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/models/openpangu--openPangu-Embedded-1B-model")
ap.add_argument("--out", default="openpangu-embedded-1b", help="output basename")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
ap.add_argument("--seq", type=int, default=64, help="NOTE: length gets baked into the graph")
ap.add_argument("--opset", type=int, default=14)
args = ap.parse_args()

WS = Path("/data/workspace-270101").resolve()
SEQ = args.seq
PROMPT = "大語言模型是什麼？"
OUT = WS / f"{args.out}{'' if args.dtype == 'fp32' else '-' + args.dtype}.onnx"
DATA = OUT.name + ".data"
SRC = WS / f"{args.out}-export-tmp.onnx"
GATHER_SCALAR = SEQ - 1  # value the stray 'onnx::Gather_3' input wants (last position)

# idempotent re-runs: convert_model_to_external_data raises FileExistsError if
# the consolidated DATA file is still there -> purge previous artifacts first
for p in (OUT, WS / DATA, SRC):
    if p.exists():
        p.unlink()
        print("removed previous", p.name)

print(f"device=cpu  torch={torch.__version__}  onnx={onnx.__version__}  seq={SEQ}")

# ---- 1. load (fp32; torch CPU fp16 forward goes all-NaN on this box) ----
tok = AutoTokenizer.from_pretrained(args.model, use_fast=False, trust_remote_code=True,
                                    local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                             torch_dtype=torch.float32,
                                             attn_implementation="eager", local_files_only=True)
model.config.use_cache = False
model.eval()

ids = tok(PROMPT, return_tensors="pt")["input_ids"]
ids = torch.cat([ids, torch.ones(1, SEQ - ids.shape[1], dtype=ids.dtype)], 1)[:, :SEQ]
mask = torch.ones_like(ids)
pos = torch.arange(SEQ).unsqueeze(0)
names = ("input_ids", "attention_mask", "position_ids")
dummy = (ids, mask, pos)

# ---- 2. reference logits in fp32 (keep only what parity needs) ----
with torch.no_grad():
    ref_last = model(*dummy, use_cache=False).logits[:, -1, :].float().cpu().numpy()
print("reference logits captured (fp32):", ref_last.shape)

if args.dtype == "fp16":
    model.half()  # dummy inputs are all int64 -> weights are the only fp16 part
    print("weights cast to fp16 for export (parity is measured vs the fp32 reference; "
          "expect max|d| ~1e-1 = fp16 rounding, not 1e-4)")

# ---- 3. probe single-file export in a throwaway dir (torch 2.5 "succeeds" at
# >2GiB only by auto-scattering external files next to it; older torch raises) ----
probe_dir = WS / "probe_singlefile"
probe_dir.mkdir(exist_ok=True)
naive = probe_dir / f"{args.out}-singlefile.onnx"
try:
    torch.onnx.export(model, dummy, str(naive), opset_version=args.opset,
                      input_names=list(names), output_names=["logits"], do_constant_folding=True)
    n_ext = len(list(probe_dir.iterdir())) - 1
    print(f"[expected] single-file proto not really possible >2GiB: torch auto-externalized "
          f"into {n_ext} sidecar files instead of writing one model")
except Exception as e:
    print(f"[expected failure] single-file ONNX hits the 2GiB protobuf limit: "
          f"{type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else e}")
finally:
    shutil.rmtree(probe_dir, ignore_errors=True)
print("  -> continuing with explicit external-data export")

# ---- 4. external-data export ----
torch.onnx.export(model, dummy, str(SRC), opset_version=args.opset,
                  input_names=list(names), output_names=["logits"],
                  do_constant_folding=True, use_external_data_format=True,
                  dynamic_axes={n: {0: "batch_size", 1: "seq"} for n in names})
loose = [p for p in WS.iterdir() if p.is_file() and p.name.startswith(("model.", "onnx__"))]
print(f"external-data export OK: {SRC.name} + {len(loose)} loose weight files")
gc.collect()

# ---- 5. consolidate loose files into ONE data file ----
m = onnx.load(str(SRC), load_external_data=True)
external_data_helper.convert_model_to_external_data(
    m, all_tensors_to_one_file=True, location=DATA, size_threshold=4096, convert_attribute=True)
onnx.save_model(m, str(OUT))
del m
gc.collect()
for p in loose + [SRC]:
    p.unlink()
print(f"consolidated: {OUT.name} + {DATA} (loose files + tmp stub removed)")

# ---- 6. structural checks (via path: in-RAM check_model would hit the 2GB wall again) ----
onnx.checker.check_model(str(OUT))
m2 = onnx.load(str(OUT), load_external_data=False)
print("checker OK | opset:", [(o.domain or "ai.onnx", o.version) for o in m2.opset_import],
      "| inputs:", [i.name for i in m2.graph.input], "| outputs:", [o.name for o in m2.graph.output])
del m2
gc.collect()

# ---- 7. parity vs PyTorch reference ----
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(str(OUT), so, providers=["CPUExecutionProvider"])
base = {"input_ids": ids.numpy(), "attention_mask": mask.numpy(), "position_ids": pos.numpy()}
feed = {i.name: base.get(i.name, np.array(GATHER_SCALAR, dtype=np.int64)) for i in sess.get_inputs()}
got = np.asarray(sess.run(None, feed)[0])
got_last = got if got.ndim == 2 else got[:, -1, :]
d = float(np.abs(got_last.astype(np.float32) - ref_last.astype(np.float32)).max())
match = int(got_last[0].argmax()) == int(ref_last[0].argmax())
print(f"onnx logits shape {got.shape} | parity LAST-POS: max|Δ|={d:.3e} "
      f"argmax match: {match} token={tok.decode([int(got_last[0].argmax())])!r}")

# ---- 8. size report ----
tot = OUT.stat().st_size + (WS / DATA).stat().st_size
print(f"SIZES: onnx={OUT.stat().st_size/1e6:.1f} MB  data={(WS/DATA).stat().st_size/1e9:.3f} GB  "
      f"TOTAL={tot/1e9:.3f} GB  (exceeds 2GiB protobuf limit: {'YES' if tot > 2**31 else 'no'})")
print("02d DONE" + ("" if match else "  <-- PARITY MISMATCH, investigate"))
