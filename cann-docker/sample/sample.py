
"""
Doc: https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html#samples 
Model: https://github.com/onnx/models/blob/main/Computer_Vision/resnet50_Opset16_timm/resnet50_Opset16.onnx
Code: Google AI Search

$ python sample.py
onnxruntime cpuid_info warning: Unknown CPU vendor. cpuinfo_vendor value: 15
IR version: 8
Opset version: 16
Available providers: ['CANNExecutionProvider', 'CPUExecutionProvider']
Output shapes: [(1, 1000)]
"""

import numpy as np
import onnx
import onnxruntime as ort

MODEL_PATH = "resnet50_Opset16.onnx"

model = onnx.load(MODEL_PATH)
print("IR version:", model.ir_version)
print("Opset version:", model.opset_import[0].version)

# Optional: inspect available execution providers
print("Available providers:", ort.get_available_providers())

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CANNExecutionProvider", "CPUExecutionProvider"],
)

input_meta = session.get_inputs()[0]
input_name = input_meta.name

# Replace with your real preprocessed NumPy array matching dtype and shape
dummy_input = np.zeros((1, 3, 224, 224), dtype=np.float32)

outputs = session.run(None, {input_name: dummy_input})
print("Output shapes:", [o.shape for o in outputs])