# Sample CANN container with ONNX runtime #

- [sample.sh](./sample.sh): Create a CANN docker, with paired libraries.
  - As simple as possible. You still need mount the device and driver repos.
  - From [the community skill](https://github.com/ascend-ai-coding/awesome-ascend-skills/blob/main/skills/inference/migration-ascend-torchnpu-skills/migration-ascend-torchnpu-skills-environment-setup/SKILL.md#11b-cann%E4%B8%8Eascend-hdk%E9%A9%B1%E5%8A%A8%E5%9B%BA%E4%BB%B6%E7%89%88%E6%9C%AC%E5%AF%B9%E5%BA%94%E5%85%B3%E7%B3%BB), **the driver 24.x.x pairs with CANN 8.1.RC1**. It is confirmed with the [8.1 RC1 release notes](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1beta1/releasenote/releasenote_0000.html).
  - With the matching docker image [docker.io/ascendai/cann:8.1.RC1](https://hub.docker.com/layers/ascendai/cann/8.1.rc1/images/sha256-dd8147a469d29928ec9891b2d8be8d43b672f70be4d459fe368fd302b3d5147e), it uses Python 3.10.

- [sample.py](./sample.py): A simple python program to perform inference on an ONNX Model.
  - Beware its strict version match. [Sample Model with opset 16](https://github.com/onnx/models/blob/main/Computer_Vision/resnet50_Opset16_timm/resnet50_Opset16.onnx), and [CANN ONNX runtime](https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html#samples).

```log
$ python sample.py
onnxruntime cpuid_info warning: Unknown CPU vendor. cpuinfo_vendor value: 15
IR version: 8
Opset version: 16
Available providers: ['CANNExecutionProvider', 'CPUExecutionProvider']
Output shapes: [(1, 1000)]
```
