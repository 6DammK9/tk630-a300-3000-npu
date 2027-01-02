
import numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession("openpangu-embedded-1b-fp16.onnx", so, providers=[("CANNExecutionProvider",{"device_id":"0"}),"CPUExecutionProvider"])
for tag in ("f1","f2"):
    z = np.load(f"frames_{tag}.npz")
    feed = {k: z[k] for k in ("input_ids","attention_mask","position_ids")}
    feed["onnx::Gather_3"] = np.array(63, np.int64)
    out = s.run(None, feed)[0].astype(np.float32).reshape(-1)
    ref = z["cpu_logits"].reshape(-1)
    print(tag, "max|d|", float(np.abs(out-ref).max()), "corr", round(float(np.corrcoef(out,ref)[0,1]),4), "argmax match", int(out.argmax())==int(ref.argmax()))

