# Alternative non torch-npu path: ONNX #

- Continued from [pangu-1b](../pangu-1b/readme.md).

- [BERT in CANN](https://www.cnblogs.com/clnchanpin/p/19319535), convert from [hfl/rbt3](https://huggingface.co/hfl/rbt3) with PT > ONNX > CANN path.
  - You may find that [our sample](../sample/) is an automatic converter instead of a real runtime.
  - 310's lack of ops may lead to failure, even the CANN version looks great.

- Run files in sequence. Files in `./workspace-261231` are supplementary.

- Read the [generated skill](../../skills/ascend-npu-model-export/SKILL.md) for the workarounds.

- Read the [limitation of this approach](./chat/26123101.md).

```log
$ python 02-test-in-runtime.py
onnxruntime cpuid_info warning: Unknown CPU vendor. cpuinfo_vendor value: 15
IR version: 6
Opset version: 11
Available providers: ['CANNExecutionProvider', 'CPUExecutionProvider']
session created in 1.8s; active providers: ['CANNExecutionProvider', 'CPUExecutionProvider']
first run: 0.29s  (long => ATC/graph build happened here)
Output shapes: [(1, 128), (1, 128)]
second run: 3.1 ms
new artifacts in cwd: (none — no on-the-fly build / cache reused)
start_logits: finite=True min=0.0715 max=0.6602 argmax=126
end_logits: finite=True min=-0.0350 max=0.4514 argmax=60
max|CANN - CPU(fp32)| = 6.323e-03
```

- However don't expect it is useful.

```log
$ docker exec -w /data/workspace-261231 cann-3000-pangu-1b python3 -u 03-make-feed.py
onnxruntime cpuid_info warning: Unknown CPU vendor. cpuinfo_vendor value: 15
Some weights of BertForQuestionAnswering were not initialized from the model checkpoint at /data/models/rbt3-onnx and are newly initialized: ['qa_outputs.bias', 'qa_outputs.weight']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
OK: feed.npz tokens.json ref_torch.npz ref_onnx_cpu.npz written to /data/workspace-261231
ref torch span: 36 36 | onnx-cpu span: 0 60

$ docker exec -w /data/workspace-261231 cann-3000-pangu-1b python3 -u 03-ask-question.py

question: 华为昇腾310是什么？
context : 华为昇腾310是一款面向边缘场景的AI推理芯片，于2018年发布，提供16 TOPS的INT8算力。

backend                     span(s,e)  max|Δ| vs onnx-CPU  answer_text
transformers (PyTorch CPU)   (38, 23)           1.236e+00  '' *different random head
onnxrt CPU EP                 (0, 60)           0.000e+00  '[CLS]华为昇腾310是什么？[SEP]华为昇腾310是一款面向边缘场景的ai推理芯片，于2018年发布，提供16tops的int8算力。[SEP][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD]'
acl OM (ATC-built)            (0, 15)           2.053e-01  '[CLS]华为昇腾310是什么？[SEP]华为昇腾310'
acl OM (EP-dumped)            (0, 15)           2.053e-01  '[CLS]华为昇腾310是什么？[SEP]华为昇腾310'

ref = onnxrt CPU EP (fp32). transformers re-randomizes the untrained qa head on each
from_pretrained (its diff is expected); NPU rows (CANN EP / acl) differ only by fp16 AI-Core math.
```
