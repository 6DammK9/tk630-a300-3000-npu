# openpangu/openPangu-Embedded-1B-model on Ascend310 with vllm-ascend #

## Approach different from HF repo ##

- [HF repo](https://huggingface.co/openpangu/openPangu-Embedded-1B-model/blob/main/inference/vllm_ascend_for_openpangu_embedded_1b.zh.md)
  - `ascend/vllm-ascend:v0.9.1-dev` is not found. Instead, [ascendai/vllm-ascend:v0.9.2rc1](https://hub.docker.com/layers/ascendai/vllm-ascend/v0.9.2rc1/images/sha256-537bc98c7ea4a9ce3a81c402825f7c059d65c1e5ae85b93bef058283ee253d0d) is found.
  - Probably the session "replace v0.9.2rc1 over v0.9.1-dev" can be skipped.
  - Somehow I can run the `serve.sh`.
  - Also, by comparing the [code in HF](https://huggingface.co/openpangu/openPangu-Embedded-1B-model/blob/main/inference/vllm_ascend/quantization/w8a8.py) and the [code in Github](https://github.com/vllm-project/vllm-ascend/blob/v0.9.2rc1/vllm_ascend/quantization/w8a8.py), I think they are the same.

## Issue faced ##

- Current progress:
  - `26122901.log`: [Unsupported soc version: Ascend310](#unsupported-soc-version-ascend310)

### Unsupported soc version: Ascend310 ###

- It is so obvious. [gitee.](https://gitee.com/ascend/pytorch/issues/IBW5G4?skip_mobile=true) [gitee.](https://gitee.com/ascend/pytorch/issues/I68UDG?from=project-issue)

```log
(VllmWorker rank=0 pid=184) ERROR 12-29 15:50:39 [multiproc_executor.py:487] RuntimeError: Unsupported soc version: Ascend310
```

- pip log:

```log
torch                             2.5.1
torch-npu                         2.5.1.post1.dev20250619
torchvision                       0.20.1
```

- Installing latest `torch-npu=2.5.1.post3` still no luck.

- However in [vllm forum](https://discuss.vllm.ai/t/do-we-support-npu-310/1938/2), [ascendai/vllm-ascend:v0.10.0rc1](https://hub.docker.com/layers/ascendai/vllm-ascend/v0.10.0rc1/images/sha256-3a5625743ba593b6a5ff4e6ec38b6f5c680c6014cdde6b9f95c2551ada88ab0e) may have hope.

```log
torch                             2.7.1+cpu
torch_npu                         2.7.1.dev20250724
torchvision                       0.22.1

Python 3.11.13
```

- Then rerun... [no, it supports 310p instead of 310](https://docs.vllm.ai/projects/ascend/en/v0.10.0rc1/tutorials/single_node_300i.html).

```sh
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=3
python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
```

## Alternative approach ##

- Will be continued in [onnx attempt](../onnxruntime-cann/readme.md) based from [bert-onnx](../bert-onnx/readme.md).
