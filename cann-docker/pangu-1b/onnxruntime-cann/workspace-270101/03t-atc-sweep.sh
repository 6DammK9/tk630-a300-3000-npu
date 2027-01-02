#!/bin/bash
# ATC batch for the scaling experiment (run INSIDE cann-3000-sample).
cd /data/workspace-270101 || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
command -v python3-config >/dev/null 2>&1 || ln -sf "$(command -v python3.10-config)" /usr/local/bin/python3-config
for S in 1024 4096 8192 16384; do
  [ -f op-s$S-atc.onnx ] || { echo "s$S: no baked onnx, skip"; continue; }
  mkdir -p om_s$S
  echo "=== ATC s$S $(date +%H:%M:%S) ==="
  timeout 1500 atc --framework=5 --model=op-s$S-atc.onnx --output=om_s$S/model \
      --input_shape="input_ids:1,$S;attention_mask:1,$S;position_ids:1,$S" \
      --input_format=ND --soc_version=Ascend310 --precision_mode=force_fp32 2>&1 | tail -2
  echo "s$S exit=$? $(ls -lh om_s$S/model.om 2>/dev/null | awk '{print $5}')"
done
echo ATC_BATCH_DONE
