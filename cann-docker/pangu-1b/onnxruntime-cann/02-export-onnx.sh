# python3 -m venv --system-site-packages /data/workspace-271001/venv456
# pip install transformers==4.53.2 -U onnx ml_dtypes

# Will generate many files. Exit with error.
# ./venv456/bin/python -u 02-export-onnx.py
# This is optional
# ./venv456/bin/python -u 02b-consolidate-check.py
# Pack it into ONNX + Data
# ./venv456/bin/python -u 02c-consolidate.py

# Export and pack (there will be a mess in the $PWD, wait patiently)
# Default in FP32. E2E shows that it has to be full precision for the final OM conversion
# It takes RAM to export - 1k requires 16G already. NPU can take around 8k, however it takes > 1h to export to onnx, meanwhile it is alredy < 1 tok/s when it is in 1024.
./venv456/bin/python -u 02d-export-onepass.py --dtype=fp32 --seq 1024 --out op-s1024.onnx


02d-export-onepass.py --seq 1024 --out op-s1024.onnx   →  op-s1024.onnx.onnx (+5.2GB .data)   # torch trace, fp32, parity checked
03b-bake-gather.py op-s1024.onnx.onnx op-s1024-atc.onnx 1024                                  # bakes scalar Gather → initializer
p2-atc.sh 1024 op-s1024-atc.onnx                                                              # what you saw: ATC → om_s1024/model.om