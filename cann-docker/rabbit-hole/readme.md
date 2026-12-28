# Rabbit hole: Customized docker image and compose file #

- This is converted ~~vibed~~ from an CUDA image to run CANN.
  - CUDA: Was deployed in an Ampere / 30 series GPU.
  - Python: Was 3.12.

- Current progress:
  - `26122701.log`: NPU is accessible in docker container. Right before using custom image.
  - `26122702.log`: [User privilage mismatch.](#user-privilage-mismatch)
  - `26122703.log`: [Graph Optimization Failed.](#graph-optimization-failed) *Runtime error from now on.*
  - `26122704.log`: [Unsupported opset domain for CANN ONNX runtime.](#unsupported-opset-domain-for-cann-onnx-runtime)
  - `26122705.log`: [CANN Native module 'tbe' not found.](#cann-native-module-tbe-not-found)
  - `26122706.log`: [INT64 is not supported.](#int64-is-not-supported) *I basically want to give up here.*

- **Python code is not pubished.** It is messy and incomplete.

## Common issues ##

- Currently I'm out of reach to LLM. I'm using Google AI Search at this moment.

- **Enable internal debug logs with following envrionment variables.**

```yaml
environment:
  # Debug log for ONNX opset
  - "ASCEND_SLOG_PRINT_TO_STDOUT=1"
  - "ASCEND_GLOBAL_LOG_LEVEL=3"
```

### User privilage mismatch ###

- Key message: `Failed to drvGetPlatformInfo, ret=2`.

```log
[ERROR] PROFILING(1,python3.12):2026-12-27-22:38:21.993.553 [ai_drv_dev_api.cpp:78] >>> (tid:1) Failed to drvGetPlatformInfo, ret=2
```

- Error in `npu-smi info`.

```log
$ npu-smi info
DrvMngGetConsoleLogLevel failed. (g_conLogLevel=3)
dcmi model initialized failed, because the device is used. ret is -8020
```

- Fix: Add `--privileged` in `docker run`, or `privileged: true` in `docker compose`.

- This assume you doesn't accidentally installed the CANN as native module, otherwise this message shows the native install is incorrect and being corrupted (e.g. wrong version, wrong path).

### Graph Optimization Failed ###

- [Graph Optimization in ONNX Runtime.](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)

- Key message: `CANNGRAPH failure` and `CANN Graph error` with `aclgrphParseONNXFromMem` mentioned.

```log
2026-12-27 23:49:11.279888381 [E:onnxruntime:Default, cann_call.cc:144 CannCall] CANNGRAPH failure -1: GRAPH_FAILED ; NPU=0 ; hostname=analysis_workers ; expr=ge::aclgrphParseONNXFromMem(string_model.data(), string_model.size(), parser_params, graph);
2026-12-27 23:49:11.355051044 [E:onnxruntime:, sequential_executor.cc:572 ExecuteKernel] Non-zero status code returned while running main_graph_5966938492036757334_3 node. Name:'CANNExecutionProvider_main_graph_5966938492036757334_3_3' Status Message: CANN Graph error executing ge::aclgrphParseONNXFromMem(string_model.data(), string_model.size(), parser_params, graph)
```

- Preferred fix: [Reduce level of Graph Optimization](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html#usage) to `ORT_ENABLE_BASIC`.

- Workaround: [Disable enable_cann_graph](https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html#enable_cann_graph) for `CANNExecutionProvider`.

```py
import onnxruntime as ort

# Reduce level of Graph Optimization
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
# Disable enable_cann_graph
providers=[("CANNExecutionProvider", {"device_id": 0,"enable_cann_graph": False}), 'CPUExecutionProvider']

session = ort.InferenceSession(
    "cooked_model.onnx",
    sess_options=sess_options,
    providers=providers
)
```

- Notice that `npu-smi info` shows `python3.12`.

### Unsupported opset domain for CANN ONNX runtime ###

- It looks like another graph optimization fail, but it is actually different.

- Key message: `The opset of domain[com.microsoft] has no responding version.`

```log
[ERROR] GE(1,python3.12):2026-12-28-00:24:11.838.466 [onnx_parser.cc:429]1 ConstructOriType: ErrorNo: 1343225857(Parameter invalid!) [COMP][PARSER][Check][Param]The opset of domain[com.microsoft] has no responding version.
```

- AI search suggests looking for such opset in ONNX model, however it is negative.

```py
import onnx
from onnx import helper

model = onnx.load("cooked_model.onnx")

# Check if com.microsoft is already declared
has_ms_domain = any(opset.domain == "com.microsoft" for opset in model.opset_import)

# False
print(has_ms_domain)
```

- Apply the workaround `"enable_cann_graph": False` above. Bascially the optimization is cooked.
  - opset `com.microsoft` likely comes from `ORT_ENABLE_BASIC`.

### CANN Native module 'tbe' not found ###

- This is a common issue on **overriding bundled python in the CANN container**. If you use `venv` / `conda` etc. without properly override the envrionment variables also, you will see this error. [hiascend.](https://www.hiascend.com/dev/forum/thread-0296165549473129090-1-1.html) [github.](https://github.com/Ascend/pytorch/issues/29)
[gitee.](https://gitee.com/ascend/pytorch/issues/ICVW6U)

```log
[ERROR] TUNE(1,python3.12):2026-12-28-02:13:50.348.998 [pywrapper.cpp:95][CANNKB][Tid:1]"ModuleNotFoundError: No module named 'tbe'"
```

- This is tricky: `tbe` is linked library from python to `ascend-toolkit`.

```sh
find /usr/local/Ascend -name "tbe"
# /usr/local/Ascend/ascend-toolkit/8.1.RC1/opp/built-in/op_impl/ai_core/tbe
```

- Then you need to include the toolkit in `PYTHONPATH`:

```sh
export PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:$PYTHONPATH
```

- Which is better to include in docker image instead of shell scripts.

```Dockerfile
ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
ENV PYTHONPATH=${ASCEND_TOOLKIT_HOME}/python/site-packages:${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH}
ENV LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}
ENV LD_LIBRARY_PATH=${ASCEND_TOOLKIT_HOME}/lib64:${ASCEND_TOOLKIT_HOME}/lib64/plugin/opskernel:${ASCEND_TOOLKIT_HOME}/lib64/plugin/nnengine:${LD_LIBRARY_PATH}
ENV PATH=${ASCEND_TOOLKIT_HOME}/bin:${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin:${PATH}
```

- Official CANN guide has mentioned `set_env.sh`, however it looks like incomplete and not included the variables above.

### INT64 is not supported ###

- Key message: `data type DT_INT64 of input [x] is not supported.`

- Our SoC `Ascend310` (yep, no P, no B, just simple `310`) just doesn't support `INT64`. [hiascend.](https://www.hiascend.com/app-forum/topic-detail/0296165549473129090). Use [ATC](https://www.hiascend.com/developer/techArticles/20230321-2) (Ascend Tensor Compiler) to convert the ONNX model to something supported.

- Shell script available once I have access to LLM again.
