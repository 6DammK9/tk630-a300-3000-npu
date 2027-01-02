"""Guard the torch_npu hook in openPangu remote code so CPU/Ascend310 loads work."""
import re
from pathlib import Path

p = Path("/data/models/openpangu--openPangu-Embedded-1B-model/modeling_openpangu_dense.py")
src = p.read_text()

old = re.compile(
    r"import torch_npu\s*\r?\n"
    r"from torch_npu\.contrib import transfer_to_npu\s*\r?\n"
    r"if \"910\" in torch\.npu\.get_device_name\(\):\s*\r?\n"
    r"    NPU_ATTN_INFR = True\s*\r?\n"
    r"    print\(\"[^\n]*\"\)\s*\r?\n"
    r"else:\s*\r?\n"
    r"    NPU_ATTN_INFR = False")

new = '''NPU_ATTN_INFR = False
try:
    import torch_npu
    if "910" in torch.npu.get_device_name():
        from torch_npu.contrib import transfer_to_npu
        NPU_ATTN_INFR = True
        print("[INFO] torch_npu detected. Using NPU fused infer attention.")
except Exception as _e:  # e.g. Ascend310: torch_npu installed but soc unsupported -> stay on CPU
    print(f"[INFO] torch_npu unusable ({type(_e).__name__}: {_e}); CPU/eager attention path.")
    torch_npu = None'''

m = old.search(src)
assert m, "anchor block not found"
backup = p.with_suffix(".py.orig")
if not backup.exists():
    backup.write_text(src)
p.write_text(src[:m.start()] + new + src[m.end():])
print("patched:", p)
print("backup:", backup)
