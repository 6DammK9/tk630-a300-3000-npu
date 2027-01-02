#!/bin/bash
# 03s: seq-256 build chain (run INSIDE cann-3000-sample for the ATC step).
# Assumes 02d already produced openpangu-embedded-1b-s256.onnx(+.data) and
# 03b baked the gather (openpangu-embedded-1b-s256-atc.onnx).
set -o pipefail
cd /data/workspace-270101 || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
command -v python3-config >/dev/null 2>&1 || ln -sf "$(command -v python3.10-config)" /usr/local/bin/python3-config
mkdir -p om_fp32_s256_forcefp32
atc --framework=5 --model=openpangu-embedded-1b-s256-atc.onnx \
    --output=om_fp32_s256_forcefp32/model \
    --input_shape="input_ids:1,256;attention_mask:1,256;position_ids:1,256" \
    --input_format=ND --soc_version=Ascend310 --precision_mode=force_fp32 2>&1 | tail -3
echo "ATC s256 exit=$?"; ls -lh om_fp32_s256_forcefp32
