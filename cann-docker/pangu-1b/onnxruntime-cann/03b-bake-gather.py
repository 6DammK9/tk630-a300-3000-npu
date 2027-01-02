"""03b: make ATC-friendly copies of the ONNX models.
- Turn the stray scalar graph input (last-position gather index) into an
  initializer so ATC sees exactly 3 clean inputs. The baked value is DERIVED
  from each model's input_ids seq dim (seq-1 = last position), so any --seq
  export works (64, 256, ...).
- Normalize ir_version so the toolkit's older onnx parser can read it.
External-data references are kept (copies stay next to the .data files)."""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

KEEP = ["input_ids", "attention_mask", "position_ids"]
JOBS = [("openpangu-embedded-1b.onnx", "openpangu-embedded-1b-atc.onnx"),
        ("openpangu-embedded-1b-fp16.onnx", "openpangu-embedded-1b-fp16-atc.onnx"),
        ("openpangu-embedded-1b-s256.onnx", "openpangu-embedded-1b-s256-atc.onnx")]
if len(sys.argv) > 2:
    JOBS = [(sys.argv[1], sys.argv[2])]
SEQ_OVERRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else None  # graph dims may be symbolic

for src, dst in JOBS:
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    seq = SEQ_OVERRIDE or next(d.dim_value for vi in g.input if vi.name == "input_ids"
                               for d in vi.type.tensor_type.shape.dim if d.dim_value > 1)
    print(f"{src}: ir_version={m.ir_version} seq={seq} inputs="
          f"{[(vi.name, [d.dim_value for d in vi.type.tensor_type.shape.dim]) for vi in g.input]}")
    for vi in [v for v in g.input if v.name not in KEEP]:
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        etype = vi.type.tensor_type.elem_type
        assert etype == onnx.TensorProto.INT64, f"{vi.name} not int64 (elem_type={etype})"
        arr = np.full(dims, seq - 1, dtype=np.int64)  # last position of THIS graph
        g.input.remove(vi)
        g.initializer.append(numpy_helper.from_array(arr, vi.name))
        print(f"  baked {vi.name} (dims={dims}, value={seq - 1}) -> initializer")
    m.ir_version = min(m.ir_version, 8)
    names = [vi.name for vi in g.input]
    assert names == KEEP, f"unexpected inputs {names}"
    onnx.save(m, dst)
    print(f" -> {dst}: inputs={names} ir_version={m.ir_version}  OK")
