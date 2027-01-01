# docker exec -it cann-3000-sample /bin/bash

# ATC hardcoded generic python3-config
# https://www.hiascend.com/developer/blog/details/0296198056779866332
ln -sf /usr/local/python3.10.17/bin/python3.10-config /usr/local/python3.10.17/bin/python3-config
python3-config --prefix

cd /data/workspace-261231

# ~30 s, one warning about a cast-op fusion tier
atc --model=/data/models/rbt3-onnx/rbt3_qa.onnx \
    --framework=5 \
    --output=/data/workspace-261231/rbt3_qa_bs1_seq128 \
    --input_shape="input_ids:1,128;attention_mask:1,128;token_type_ids:1,128" \
    --input_format=ND \
    --soc_version=Ascend310