---
name: ascend-npu-model-export
description: Use when converting models for Ascend NPU via ONNX/ATC.
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [ascend, cann, onnx, atc, npu, transformers]
    related_skills: [llm-endpoint-probing]
---

# HF/PyTorch → ONNX → OM for Ascend NPU

Convert HuggingFace transformer models to ONNX (opset 11) for CANN/ATC deployment on Ascend NPUs, and drive the lab Ascend box remotely.

## When to Use
- Exporting a PyTorch/HuggingFace model to ONNX, or compiling an OM with ATC for an Ascend NPU (soc_version Ascend310P3/910B).
- Running commands or scripts inside containers on the lab Ascend box 192.168.50.180.

## Lab box facts (192.168.50.180)
- SSH `user`/`password`; sudo works via `echo password | sudo -S <cmd>` (user is in sudo + docker groups).
- NPU = **Ascend 310 base** (Atlas 300I 'Model 3000', 8GB, NOT 300I Duo/310P3): PCIe `19e5:d100`, npu-smi PCI Device ID `0xD100`, Chip Count 1, fw 1.3.26, driver 24.1.1.3, NPU id 16. torch_npu 2.5.1 **cannot run on it** (`RuntimeError: Unsupported soc version: Ascend310`) — torch_npu/vLLM paths are dead on this card; only ATC→OM + ACL/CANN-EP work. Correct ATC target: `--soc_version=Ascend310` (toolkit opp config dir lists `ascend310`).
- `/data` on host is bind-mounted into the containers (`docker inspect <name> --format '{{json .Mounts}}'`). Models live under `/data/models/…`; `/data/models` and `/data/workspace-*` are root-owned — `chown` them with sudo before writing as `user`.
- Container `cann-3000-pangu-1b` (image `ascendai/vllm-ascend:v0.9.2rc1`, runs as root): torch 2.5.1 + torch-npu 2.5.1.post3 (pip check: vllm-ascend wants post1.dev20250619 — pre-existing mismatch) + transformers 4.52.4, aarch64 python3.10.17. Had no onnx/onnxruntime; added onnx 1.23.2 + onnxruntime 1.23.2 (**CPU EP only** — plain `onnxruntime` lacks CANN EP). pip installs there bump numpy to 2.x; pin back to 1.26.4 afterward. Do NOT upgrade torch/transformers in this shared vllm container.
- Container `cann-3000-sample` (image `ascendai/cann:8.1.RC1`) = ATC + **onnxruntime-cann 1.23.2** (CANNExecutionProvider works), onnx 1.16.1, numpy 1.26.4, atc on PATH (`/usr/local/Ascend/ascend-toolkit/latest/bin/atc`); NO torch/transformers. Same python 3.10.17 aarch64 as pangu, so ONNX artifacts are interchangeable; tokenizer-dependent code must stay in pangu or ship pre-tokenized inputs.
- `/data/sample.py`: ORT-CANN-EP resnet50 demo; run `docker exec -w /data cann-3000-sample python3 sample.py`. Its resnet .om in /data is cached (built 2026-12-28), so the run reuses it and prints no build.

## Remote execution from the Windows host
OpenSSH has no password mode here; use a paramiko wrapper. `pip install paramiko` may fail on a WinError renaming Scripts\*.exe — use `pip install --user paramiko`. Reuse `scripts/sshx.py` (copy to scratch, run with the pip-matched interpreter, e.g. `python3.11 sshx.py "<remote cmd>"`; commands run under `bash -lc`). Upload files with paramiko sftp in the same style. To run inside the container: `docker exec <ctr> bash -c 'cd /data/… && python3 script.py 2>&1'`.

## Export procedure (opset 11 target)
1. Pick the task head the deployment needs (e.g. `BertForQuestionAnswering` instead of `BertForSequenceClassification`) and capture `from_pretrained` warnings. A pretrained MLM checkpoint (like rbt3) lacks the task head — `qa_outputs.* newly initialized` is expected and fine for graph export, but tell the user the head weights are random until fine-tuned.
2. If transformers ≥ 4.52 and torch < 2.6: `torch.load` of `pytorch_model.bin` is refused (CVE-2025-32434 guard). Convert bin → `model.safetensors` once (`torch.load(..., weights_only=True)` on the trusted local file, then `safetensors.torch.save_file`). Clone every tensor (`v.clone().contiguous()`): safetensors rejects shared storage, and BERT checkpoints tie `cls.predictions.decoder.weight` to `bert.embeddings.word_embeddings.weight`. Load from the safetensors dir afterward.
3. Transformers defaults to SDPA attention → `aten::scaled_dot_product_attention`, which needs opset ≥ 14. For an opset-11 graph, load with `attn_implementation="eager"` so the graph is MatMul/Add/Softmax only. Check target opset support before blaming the model.
4. Export on CPU (no torch_npu needed for tracing): `torch.onnx.export` with explicit `input_names`/`output_names` (e.g. `input_ids, attention_mask, token_type_ids` → `start_logits, end_logits`), `dynamic_axes` for batch_size/seq_len, `opset_version=11`, `do_constant_folding=True`.
5. Validate before declaring success: `onnx.checker.check_model`, print graph input/output dims + opset, then run an `onnxruntime` CPU session on the same dummy input and assert max |Δ| vs PyTorch logits < 1e-3 and identical argmax spans. Report the parity number.
6. Copy tokenizer/config files (`config.json`, `vocab.txt`, `tokenizer*.json`, `special_tokens_map.json`, `added_tokens.json`) next to the ONNX output so downstream inference/ATC is self-contained.

## ATC / OM notes
- Dynamic ONNX axes do NOT carry into an OM: compile fixed shapes per batch×seq bucket, e.g. `atc --model=rbt3_qa.onnx --framework=5 --output=rbt3_qa_bs1_seq128 --input_shape="input_ids:1,128;attention_mask:1,128;token_type_ids:1,128" --input_format=ND --soc_version=Ascend310`; choose padded-length buckets at serving time.
- onnxruntime-cann EP **triggers ATC on the fly** on first `session.run()`: builds `CANNExecutionProvider_main_graph_<hash>.om` + `kernel_meta/` **in the cwd** (run from a writable dir like `/data/workspace-*`), ~27s for a 3-layer BERT (73MB .om), then ~3ms/run; later processes reuse the cached .om by hash. FP16 on AI Core ⇒ ~6e-3 abs diff vs CPU fp32 is normal. `providers=[("CANNExecutionProvider", {"device_id": "0"}), "CPUExecutionProvider"]`.

- **Running an OM via pyACL (AscendCL, python)** — both containers ship `acl.so` at `/usr/local/Ascend/ascend-toolkit/latest/python/site-packages` (`sys.path.insert(0, ...)`). This build's conventions differ from Huawei docs — verified working forms:
  - `mid, ret = acl.mdl.load_from_file(path)` (mid is the model id, NOT model_desc); `desc = acl.mdl.create_desc(); acl.mdl.get_desc(desc, mid)`
  - inputs: `acl.rt.malloc(nbytes, 0)` then `acl.rt.memcpy(dev_ptr, nbytes, arr.ctypes.data, nbytes, 3)` — **5-arg memcpy, kind 3=HtoD**; the 6-arg/stream form and copy_host_to_device don't parse. `acl.util.bytes_to_ptr` returns a bare int here, not a tuple.
  - buffers: `acl.create_data_buffer(ptr,size)` (top-level acl, NOT acl.mdl) then `acl.mdl.add_dataset_buffer(dataset, data_buffer)` → `(dataset, ret)`. There is NO `acl.mdl.create_data`.
  - `acl.mdl.execute(mid, ds_in, ds_out)` ret 0=ok. Read outputs via 5-arg `acl.rt.memcpy(host_addr, size, dev_ptr, size, 2)` (DtoH) into a ctypes buffer + `np.frombuffer`; `acl.util.ptr_to_numpy` parse-fails on this build.
  - **Do NOT run onnxruntime-cann (CANN EP) and raw pyACL in the SAME process — segfault (rc139).** Run each backend in its own subprocess. `acl.init()` then returns 100002 if the EP already brought the runtime up.
- ATC-OM output tensor names are ONNX-node-style (`/Squeeze:0:start_logits`); EP-dumped OMs may reverse outputs — map start/end by name substring, never by output index.

## Pitfalls
- CANN EP first build can die with glibc `corrupted size vs. prev_size` abort (exit 134) preceded by plog `TBE ... repository_manager ... task_distribute [Errno 111] Connection refused` — transient TBE daemon race; just rerun the same command.
- Never name a helper script `inspect.py` (or any stdlib name) in the run directory — it shadows the stdlib and breaks onnx imports with a circular-import error.
- ATC needs `python3-config` on PATH; the ascendai/cann image ships only `python3.10-config` → `ln -sf .../python3.10-config .../python3-config` first, else E40001 “PATH invalid when executing python3-config --prefix” / TeFusion init fail (exit 255).
- EP-dumped .om may fail `load_from_file` ret=245000 in a container whose CANN differs from the builder's; ATC-built .om loaded fine in both containers here.
- Windows host quirk: native tools don't see MSYS paths; pass `C:/…` forward-slash paths to python/ssh helpers.
