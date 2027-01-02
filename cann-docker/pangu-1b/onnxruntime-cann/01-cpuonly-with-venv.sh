# python3 -m venv --system-site-packages /data/workspace-271001/venv456
# pip install transformers==4.53.2 -U onnx ml_dtypes
./venv456/bin/python -u patch_pangu_npu_hook.py
./venv456/bin/python -u 01b-loadtest.py
./venv456/bin/python -u 01-cpuonly.py