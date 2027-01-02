#!/bin/bash
# p1: fp16 exports for the big windows (halves torch-trace RSS vs fp32).
cd /data/workspace-270101 || exit 1
for S in 4096 8192; do
  echo "=== s$S export $(date +%H:%M:%S)"
  free -g | awk 'NR==2{print "  host free GB:", $7}'
  PARITY=0 ./venv456/bin/python -u 02d-export-onepass.py --dtype fp16 --seq $S --out op-s$S.onnx 2>&1 | grep -E "PARITY|consolidated|checker|02d DONE|TOTAL|Killed|Error" || true
  [ -f op-s$S.onnx.onnx ] || { echo "s$S EXPORT_DIED"; continue; }
  ./venv456/bin/python 03b-bake-gather.py op-s$S.onnx.onnx op-s$S-fp16-atc.onnx $S 2>&1 | tail -1
done
echo P1_DONE
