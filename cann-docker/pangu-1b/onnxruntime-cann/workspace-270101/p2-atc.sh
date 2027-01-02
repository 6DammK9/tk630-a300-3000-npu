#!/bin/bash
# p2: ATC one window. usage: p2.sh <seq> <model.onnx>
cd /data/workspace-270101 || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
command -v python3-config >/dev/null 2>&1 || ln -sf "$(command -v python3.10-config)" /usr/local/bin/python3-config
S=$1; MODEL=$2
mkdir -p om_s$S
echo "=== ATC s$S $(date +%H:%M:%S) model=$MODEL"
timeout 2400 atc --framework=5 --model="$MODEL" --output=om_s$S/model \
  --input_shape="input_ids:1,$S;attention_mask:1,$S;position_ids:1,$S" \
  --input_format=ND --soc_version=Ascend310 --precision_mode=force_fp32 > atc_s$S.log 2>&1
RC=$?
tail -2 atc_s$S.log
echo "ATC_s$S_EXIT rc=$RC size=$(stat -c%s om_s$S/model.om 2>/dev/null)"
