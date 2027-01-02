# openpangu/openPangu-Embedded-1B-model on Ascend310 #

Suggested reading sequence:

1. Get [CANN container sample](../sample/) working.
2. Get familiar with ONNX models, and the [conversion path](../../skills/ascend-npu-model-export/SKILL.md).
3. Get a [BERT model](../bert-onnx/readme.md) running. Online materials kinda stops here.
4. Get it [converted in ONNX](./onnxruntime-cann/readme.md).
5. Eventually covert to OM via ACL toolkit, inferenece with pyACL and HF Transformer, and pack into OpenAPI API and deploy as an [docker container](./onnxruntime-cann/docker/).
