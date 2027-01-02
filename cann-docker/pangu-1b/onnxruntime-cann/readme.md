# openpangu/openPangu-Embedded-1B-model on Ascend310 with cann-onnxruntume #

- Continued from [pangu-1b](../pangu-1b/readme.md).

- Given the route `torch.onnx.export` works (or `torch==2.5.1` until you call NPU), we could have it working... *with lots of workarounds*.

![27010301.jpg](./27010301.jpg)

## 01: Fix scripts and run in CPU mode ##

- Since the library stack in the container conflicts with the model requirement, `venv` should be created:
  - If you don't see scripts in this directory, go `./workspace-270101` instead.
  - [01-cpuonly.py](./01-cpuonly.py) is basically the same script of [inference/generate.py](https://huggingface.co/openpangu/openPangu-Embedded-1B-model/blob/main/inference/generate.py), but with `device_map` commented out.

```sh
# As in 01-cpuonly-with-venv.sh

# In vllm-ascend container 
python3 -m venv --system-site-packages /data/workspace-270101/venv456
pip install transformers==4.53.2 -U onnx ml_dtypes
cd /data/workspace-270101
# Patch modeling_openpangu_dense to prevent import torch_npu
./venv456/bin/python -u patch_pangu_npu_hook.py
# Around 30s
./venv456/bin/python -u 01b-loadtest.py
# A bit longer
./venv456/bin/python -u 01-cpuonly.py
```

```log
$ ./venv456/bin/python -u 01b-loadtest.py
tokenizer ok in 1.3s
[INFO] torch_npu unusable (RuntimeError: Unsupported soc version: Ascend310); CPU/eager attention path.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
model loaded in 2.5s | device=cpu dtype=torch.bfloat16 attn=sdpa
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
generate 16 tokens in 7.2s
text: 'Give me a short introduction to large language model. \n\nA large language model (LLM) is a type of artificial intelligence model'
CPU-ONLY LOAD OK
```

```log
$ ./venv456/bin/python -u 01-cpuonly.py
[INFO] torch_npu unusable (RuntimeError: Unsupported soc version: Ascend310); CPU/eager attention path.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.

content: A large language model (LLM) is a machine learning model designed to process and generate human language. These models are typically trained on vast amounts of text data and can understand, generate, and respond to natural language in a way that mimics human speech. Large language models are often used for tasks like translation, summarization, question answering, and even creative writing. They are built using advanced techniques such as transformer architectures and can be scaled to enormous sizes to achieve remarkable performance.
```

- You will see [patch_pangu_npu_hook.py](./patch_pangu_npu_hook.py) patch the [modeling_openpangu_dense.py](https://huggingface.co/openpangu/openPangu-Embedded-1B-model/blob/main/modeling_openpangu_dense.py) correctly:

```py
"""
import torch_npu
from torch_npu.contrib import transfer_to_npu
if "910" in torch.npu.get_device_name():
    NPU_ATTN_INFR = True
    print("[INFO] torch_npu detected. Using NPU fused infer attention.")
else:
    NPU_ATTN_INFR = False
"""

NPU_ATTN_INFR = False
try:
    import torch_npu
    if "910" in torch.npu.get_device_name():
        from torch_npu.contrib import transfer_to_npu
        NPU_ATTN_INFR = True
        print("[INFO] torch_npu detected. Using NPU fused infer attention.")
except Exception as _e:  # e.g. Ascend310: torch_npu installed but soc unsupported -> stay on CPU
    print(f"[INFO] torch_npu unusable ({type(_e).__name__}: {_e}); CPU/eager attention path.")
    torch_npu = None
```

## 02: Export to ONNX model ##

- Then exporting it to ONNX model will be a roller coaster:
  - Supplementary scripts are put in `workspace-270101`. The mess needs explainantion.
  - ARM CPU supports FP16 with performance degration. Will export both FP32 and FP16.
  - Also, since `transformer` suggests `opset>=14`, the `opset` version is bumped from `11` which was considered "safe for NPU.

```sh
# As in 02-export-onnx.sh
./venv456/bin/python -u 02d-export-onepass.py --dtype=fp16
```

```log
$ ./venv456/bin/python -u 02d-export-onepass.py --dtype=fp16
onnxruntime cpuid_info warning: Unknown CPU vendor. cpuinfo_vendor value: 15
removed previous openpangu-embedded-1b-fp16.onnx
removed previous openpangu-embedded-1b-fp16.onnx.data
device=cpu  torch=2.5.1  onnx=1.23.2  seq=64
[INFO] torch_npu unusable (RuntimeError: Unsupported soc version: Ascend310); CPU/eager attention path.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
The following generation flags are not valid and may be ignored: ['top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
reference logits captured (fp32): (1, 153376)
weights cast to fp16 for export (parity is measured vs the fp32 reference; expect max|d| ~1e-1 = fp16 rounding, not 1e-4)
/data/workspace-270101/venv456/lib/python3.10/site-packages/transformers/masking_utils.py:187: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if (padding_length := kv_length + kv_offset - attention_mask.shape[-1]) > 0:
/data/workspace-270101/venv456/lib/python3.10/site-packages/transformers/masking_utils.py:494: TracerWarning: torch.tensor results are registered as constants in the trace. You can safely ignore this warning if you use this function to create tensors out of constant variables that would be the same every time you call this function. In any other case, this might cause the trace to be incorrect.
  mask = torch.where(mask, torch.tensor(0.0, device=mask.device, dtype=dtype), min_dtype)
[expected] single-file proto not really possible >2GiB: torch auto-externalized into 289 sidecar files instead of writing one model
  -> continuing with explicit external-data export
external-data export OK: openpangu-embedded-1b-export-tmp.onnx + 289 loose weight files
consolidated: openpangu-embedded-1b-fp16.onnx + openpangu-embedded-1b-fp16.onnx.data (loose files + tmp stub removed)
checker OK | opset: [('ai.onnx', 14)] | inputs: ['input_ids', 'attention_mask', 'position_ids', 'onnx::Gather_3'] | outputs: ['logits']
onnx logits shape (1, 153376) | parity LAST-POS: max|Δ|=4.028e-02 argmax match: True token='###'
SIZES: onnx=1.6 MB  data=2.783 GB  TOTAL=2.784 GB  (exceeds 2GiB protobuf limit: YES)
02d DONE
```

- After exporting to ONNX, do not try to run via pytorch as in [onnx-community/Qwen3.5-0.8B-ONNX-OPT](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX-OPT). As you see `device: "webgpu"`, we have proven the `device: "npu"` will crash.

- Meanwhile, run in `cann-onnxruntime` is also asking for trouble.

## 03: Export to OM model via ATC ##

- We need workaround on the `ops` [Gather](https://onnx.ai/onnx/operators/onnx__Gather.html) in ONNX before conversion.

> **Pre-bake**: the ONNX graphs carry a stray scalar input (`onnx::Gather_3` = last-position index 63) that ATC's `--input_shape` can't express well → baked it into an int64 initializer, producing clean 3-input `*-atc.onnx` copies.

```log
$ python 03b-bake-gather.py
openpangu-embedded-1b.onnx: ir_version=7 inputs=[('input_ids', [0, 0]), ('attention_mask', [0, 0]), ('position_ids', [0, 0]), ('onnx::Gather_3', [])]
  baked onnx::Gather_3 (dims=[], value=63) -> initializer
 -> openpangu-embedded-1b-atc.onnx: inputs=['input_ids', 'attention_mask', 'position_ids'] ir_version=7  OK
openpangu-embedded-1b-fp16.onnx: ir_version=7 inputs=[('input_ids', [0, 0]), ('attention_mask', [0, 0]), ('position_ids', [0, 0]), ('onnx::Gather_3', [])]
  baked onnx::Gather_3 (dims=[], value=63) -> initializer
 -> openpangu-embedded-1b-fp16-atc.onnx: inputs=['input_ids', 'attention_mask', 'position_ids'] ir_version=7  OK
```

- Then we continue the ATC:

```sh
# Expanded to a plain command
atc --framework=5 --model=openpangu-embedded-1b-atc.onnx \
    --output="om_fp32/openpangu-embedded-1b" \
    --input_shape="input_ids:1,64;attention_mask:1,64;position_ids:1,64" \
    --input_format=ND --soc_version=Ascend310
```

```log
[09:01:47] === 03b bake ===
openpangu-embedded-1b.onnx: ir_version=7 inputs=[('input_ids', [0, 0]), ('attention_mask', [0, 0]), ('position_ids', [0, 0]), ('onnx::Gather_3', [])]
  baked onnx::Gather_3 (dims=[], value=63) -> initializer
 -> openpangu-embedded-1b-atc.onnx: inputs=['input_ids', 'attention_mask', 'position_ids'] ir_version=7  OK
openpangu-embedded-1b-fp16.onnx: ir_version=7 inputs=[('input_ids', [0, 0]), ('attention_mask', [0, 0]), ('position_ids', [0, 0]), ('onnx::Gather_3', [])]
  baked onnx::Gather_3 (dims=[], value=63) -> initializer
 -> openpangu-embedded-1b-fp16-atc.onnx: inputs=['input_ids', 'attention_mask', 'position_ids'] ir_version=7  OK
[09:01:47] === ATC fp32 (bs=1 seq=64) ===
ATC start working now, please wait for a moment.
....
ATC run success, welcome to the next use.
W11001: [PID: 112] 2027-01-02-09:02:23.617.334 Op [/model/Cast_1] does not hit the high-priority operator information library, which might result in compromised performance.
W11001: [PID: 112] 2027-01-02-09:02:23.620.401 Op [/model/LessOrEqual] does not hit the high-priority operator information library, which might result in compromised performance.
W11001: [PID: 112] 2027-01-02-09:02:23.623.134 Op [/model/rotary_emb/Cast_1] does not hit the high-priority operator information library, which might result in compromised performance.

[09:02:50] ATC fp32 exit=0
[09:02:50] === ATC fp16 (bs=1 seq=64) ===
ATC start working now, please wait for a moment.
....
ATC run success, welcome to the next use.
W11001: [PID: 589] 2027-01-02-09:03:17.961.588 Op [/model/Cast_1] does not hit the high-priority operator information library, which might result in compromised performance.
W11001: [PID: 589] 2027-01-02-09:03:17.963.127 Op [/model/LessOrEqual] does not hit the high-priority operator information library, which might result in compromised performance.
W11001: [PID: 589] 2027-01-02-09:03:17.967.356 Op [/model/rotary_emb/Cast_1] does not hit the high-priority operator information library, which might result in compromised performance.

[09:03:44] ATC fp16 exit=0
[09:03:44] === results ===
om_fp16:
total 2.6G
-rw------- 1 root root 2.6G Jan  2 09:03 openpangu-embedded-1b-fp16.om

om_fp32:
total 2.6G
-rw------- 1 root root 2.6G Jan  2 09:02 openpangu-embedded-1b.om
/dev/mapper/ubuntu--vg-ubuntu--lv  233G  112G  112G  50% /data
[09:03:44] 03 DONE (fp32=0 fp16=0)
```

- You will see they are having **almost the same size**, because they got converted into FP16.

> The fp32 ONNX has 5.57 GB of fp32 weights, yet its OM came out the *same size* as the fp16 one — the Ascend310's Cube only does fp16/int8 matmul, so ATC downcasts every weight to fp16 regardless of source. The only measurable difference is the output tensor: fp32-OM returns logits as **4 B/elem** (613,504 B = 153,376×4), fp16-OM as **2 B/elem** (306,752 B).

- After rounds of revise, refer [03-convert.sh](./03-convert.sh) for the actual command. Reference of `force_fp32`: [hiascend](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1beta1/devaids/atctool/atlasatcparam_16_0069.html)

> **How `op-s1024-atc.onnx` was made** (it's not a new path — same three-step pipeline, the `-atc` name *is* the 03b output):

```
02d-export-onepass.py --seq 1024 --out op-s1024.onnx   →  op-s1024.onnx.onnx (+5.2GB .data)   # torch trace, fp32, parity checked
03b-bake-gather.py op-s1024.onnx.onnx op-s1024-atc.onnx 1024                                  # bakes scalar Gather → initializer
p2-atc.sh 1024 op-s1024-atc.onnx                                                              # what you saw: ATC → om_s1024/model.om
```

**03b is not optional** — ATC rejects the 0-dim scalar `Gather_3` input the rotary block traces (torch 2.5.1 `dynamo=False` exporter artifact); 03b rewrites it to an `INT64[]` initializer = `seq-1` (the position the OM reads logits from). Every ATC-ready file on both boxes is `*  -atc.onnx` = post-03b.

## 04: Simple QA ##

- *Omitted.* It is eventually included in the next script. Read [04-om-ask.py](./workspace-270101/04-om-ask.py) directly for idea.

> Serving an OM (`04-om-ask.py`): transformers has NO OM backend — pattern is tokenizer via transformers + pyACL execute (same split as ch.4 of the reference article).

## 05: The /v1 container ##

- Eventually the *custom* runtime with API is created and deployed as **a typical docker container with compose**.

- It is tested with Open WebUI. Make sure the model has following setting:
  - Switch to `/chat/completions` instead of `/response`, otherwise it return 404 obviously.
  - Set `max_token` paired with the pipeline setting (1024 here), because original model serves 32k, but our current build **hits < 1tok/s with 1024**.
  - `streaming=false`: Server support SSE but E2E result is weird, the answer just failed to stream.

- Since it is in FastAPI, `GET /docs` will popup the Swagger UI document. We can test the prompts there.

- [Dockerfile.export158](Dockerfile.export158) is a dedicated container for ONNX model export. The ARM machine with 32GB RAM do hit OOM (Linux OOM-killer kills with rc=137) while exporting.

## 06: Scaling Probe ##

- *LLM decided to put it into the skill.* See [llm-context-scaling.md](../../../skills/ascend-npu-model-export/references/llm-context-scaling.md).
