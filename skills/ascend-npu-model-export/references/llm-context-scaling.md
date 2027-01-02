# LLM context scaling on Ascend 310 (KV-less decoder design)

## Memory math (fixed-window, no KV cache, force_fp32 build)
Attention scores are MATERIALIZED per layer: `heads × seq² × 4B` (openPangu-1B: 12 heads × 1536 hidden; ATC reuses the workspace across layers, so peak ≈ one score tensor + softmax/mask temporaries, roughly ×2-3):

| seq | score tensor | verdict on 8GB card (weights ~3.1GB resident) |
|---|---|---|
| 64 | 0.2 MB | 8.6 tok/s (measured) |
| 256 | 3 MB | 2.7 tok/s = 368 ms/tok (measured; ~49% HBM incl. overhead) |
| 1024 | 50 MB | 0.56 tok/s = **1773 ms/tok (measured)** |
| 4096 | 0.8 GB | fits (budget ~4 GB activations) |
| 8192 | 3.2 GB | borderline |
| 16384 | 12.9 GB | exceeds card at execute; also crosses GE's 2^31-element tensor limit (3.2e9 elems) → may fail at COMPILE |
| 32768 | 51.5 GB | impossible without flash-style tiling (absent on 310's ATC path) |

Card budget is **7759 MiB usable** (npu-smi device-row total, not 8192). One loaded s256 OM ≈ 3.6 GB incl. runtime workspace ⇒ two OM loads fit, the third fails.

Practical ceiling for the re-prefill design: **~1-4k, stretch 8k**. Model-card "32k context" assumes 910-class flash attention.

## Latency
No KV cache ⇒ every generated token re-prefills the whole window (~O(seq²)): 115 ms/tok @64, 368 ms @256, **1773 ms @1024 (measured)**, projected ~7 s @4k, ~30-60 s @32k (attention alone ≈168 TFLOP/forward at 32k vs ~8 TFLOPS fp16 on the 310). Latency, not HBM, is the binding constraint past ~1k tokens.

## The export side has its OWN host wall (below the NPU one)
torch fp32 tracing at seq 4096 peaked ~28 GB RSS even with PARITY=0 (multiple live
copies of scores + full-seq logits); on a 31 GB ARM host that is the real 4k blocker
(rc=137, dmesg OOM lines). Fixes, in order: `PARITY=0` env in 02d, `--dtype fp16`
(halves trace RSS — fp16-source ATC force_fp32 OMs verified equivalent on the
310), or export on the x86 farm (192.168.50.158, 503 GB — 16k fp32 full-parity
fits comfortably; only the 3.1 GB OM ships back). Never run ATC concurrently with
exports on the same host — their RSS add up and the OOM killer hits the export.

## KV-cache rebuild (the path to >4k)
- KV per token = 2(K,V) × hidden(1536) × 26 layers: **160 KB/token fp16** → 32k tokens ≈ 5.1 GB; +3.1 GB weights ≈ 8.2 GB ⇒ **~20-24k context fp16 on one card, full 32k with int8-KV**. Decode becomes bandwidth-bound: 3.1 GB / 68 GB/s ≈ 45 ms floor ≈ 15-20 tok/s.
- Cost/complexity: ATC static shapes force a **prefill-OM + decode-OM pair** (padded/fixed context slots, or bucketed decode OMs — each embeds its own 3.1 GB weights unless weight-sharing compile flags work on 310-base). Budget a day or two with 04e-style verification per stage.

## OOM signatures (neither needs a power cycle)
- NPU side, MEASURED: `acl.mdl.load_from_file` returns **ret=245000** (RT memory-allocation family) when the card is full — no kernel panic, no dmesg storm, process exits cleanly, compose restarts. Execute-time codes for oversized windows not yet captured. Reproduce cheaply: load the same ~3.6GB OM 3× on the 7759 MiB card (scripts/06-hbm-probe.py triple-load demo: #1 #2 ret=0, #3 ret=245000).
- Host side: export/parity pipeline dies with rc=137 = Linux OOM killer (RAM) — check `dmesg` / `free -g` first; fix = `PARITY=0` + fp16 export or the x86 farm.

## Multi-chip (4× 310 base, e.g. 4×8GB sourced hardware)
- **dp=N is the cheap win** (~an hour): one OM session per card — the 05-om-api engine thread already encapsulates it (add `--device N`, or one container per card with `ASCEND_RT_VISIBLE_DEVICES=N`), round-robin via nginx (Open WebUI takes a single base URL). Linear throughput for concurrent sessions; single-request latency unchanged; no cross-card memory pooling (no HCCS-grade HCCL toolchain on 310-base).
- **vllm-ascend tiers** (check current matrix; as of CANN 8.1/9.1 era): plain Ascend310 NOT supported (torch_npu rejects the SoC — reason the pyACL stack exists); 310P is EXPERIMENTAL (Atlas 300I DUO pinned to vllm-ascend v0.10.0rc1; no triton/triton-ascend; must pass `--max-model-len` explicitly or their attention impl OOMs). Real TP/continuous-batching serving ⇒ buy 310P-class cards, not more 310-base.
