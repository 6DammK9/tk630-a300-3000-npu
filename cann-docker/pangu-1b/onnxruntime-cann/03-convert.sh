# 03: ATC compile ONNX -> OM for Ascend310, fp32 and fp16 into separate folders.
# Run INSIDE cann-3000-sample (has atc; pangu container does not).
# Launch detached:  docker exec -d cann-3000-sample bash /data/workspace-270101/03-atc-om.sh

cd /data/workspace-270101

# force_fp32 is the key - Size close to fp16, but precision still holds.
mkdir -p om_s$S/model
python3 03b-bake-gather.py op-s$S.onnx.onnx op-s$S-atc.onnx 1024     
atc --framework=5 --model=op-s$S-atc.onnx --output=om_s$S/model \
    --input_shape="input_ids:1,$S;attention_mask:1,$S;position_ids:1,$S" \
    --input_format=ND --soc_version=Ascend310 --precision_mode=force_fp32
