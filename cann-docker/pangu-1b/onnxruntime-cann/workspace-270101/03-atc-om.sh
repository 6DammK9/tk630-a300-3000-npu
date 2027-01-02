#!/bin/bash
# 03: ATC compile ONNX -> OM for Ascend310, fp32 and fp16 into separate folders.
# Run INSIDE cann-3000-sample (has atc; pangu container does not).
# Launch detached:  docker exec -d cann-3000-sample bash /data/workspace-270101/03-atc-om.sh
set -o pipefail
cd /data/workspace-270101 || exit 1
LOG() { echo "[$(date +%H:%M:%S)] $*"; }

source /usr/local/Ascend/ascend-toolkit/set_env.sh
command -v atc >/dev/null || { LOG "FATAL: atc not on PATH"; exit 1; }
if ! command -v python3-config >/dev/null 2>&1; then
    ln -sf "$(command -v python3.10-config)" /usr/local/bin/python3-config \
        && LOG "[setup] linked python3-config -> python3.10-config (E40001 fix)"
fi

LOG "=== 03b bake ==="
python3 03b-bake-gather.py || { LOG "bake FAILED"; exit 1; }

mkdir -p om_fp32 om_fp16
IN_SHAPE="input_ids:1,64;attention_mask:1,64;position_ids:1,64"
ATC_COMMON="--input_shape=$IN_SHAPE --input_format=ND --soc_version=Ascend310"

LOG "=== ATC fp32 (bs=1 seq=64) ==="
atc --framework=5 --model=openpangu-embedded-1b-atc.onnx \
    --output=om_fp32/openpangu-embedded-1b $ATC_COMMON 2>&1 | tail -8
RC32=${PIPESTATUS[0]}
LOG "ATC fp32 exit=$RC32"

LOG "=== ATC fp16 (bs=1 seq=64) ==="
atc --framework=5 --model=openpangu-embedded-1b-fp16-atc.onnx \
    --output=om_fp16/openpangu-embedded-1b-fp16 $ATC_COMMON 2>&1 | tail -8
RC16=${PIPESTATUS[0]}
LOG "ATC fp16 exit=$RC16"

# NOTE: om_fp32/ + om_fp16 above used ATC's DEFAULT --precision_mode=force_fp16.
# For this 27-layer decoder that silently produces WRONG logits on NPU
# (corr ~0.5-0.7 vs CPU; argmax garbage, no NaN). The usable builds are below.
# See 04e-row-match.py for the verification harness.
LOG "=== ATC precision sweep (fp32 source) ==="
mkdir -p om_fp32_forcefp32 om_fp32_cube16in32out
atc --framework=5 --model=openpangu-embedded-1b-atc.onnx \
    --output=om_fp32_forcefp32/model $ATC_COMMON --precision_mode=force_fp32 2>&1 | tail -3
LOG "force_fp32 exit=$?  <- THE WORKING BUILD (used by 05-om-api.py)"
atc --framework=5 --model=openpangu-embedded-1b-atc.onnx \
    --output=om_fp32_cube16in32out/model $ATC_COMMON --precision_mode=cube_fp16in_fp32out 2>&1 | tail -3
LOG "cube_fp16in_fp32out exit=$?  (verified identical quality to force_fp32)"

LOG "=== results ==="
ls -lh om_fp32 om_fp16 om_fp32_forcefp32 om_fp32_cube16in32out 2>/dev/null
df -h /data | tail -1
LOG "03 DONE (fp32=$RC32 fp16=$RC16)"
