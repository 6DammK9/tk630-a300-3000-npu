# https://huggingface.co/openpangu/openPangu-Embedded-1B-model/blob/main/inference/vllm_ascend_for_openpangu_embedded_1b.zh.md
# 261231: v0.10.0rc1 is confirmed has CANN mismatched.
# Astolfo: Why v0.9.2rc1 over v0.9.1 dev?
# Astolfo: No hccn_tool for 310p or older

# -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \

docker run -itd --name=cann-3000-pangu-1b --net=host --user=root --privileged  \
--device=/dev/davinci0 \
--device=/dev/davinci_manager \
--device=/dev/devmm_svm \
--device=/dev/hisi_hdc \
-e LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /var/log/npu:/var/log/npu \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/slog:/usr/slog \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
-v /usr/local/Ascend/driver/tools/:/usr/local/Ascend/driver/tools/ \
-v /usr/local/Ascend/add-ons/:/usr/local/Ascend/add-ons/ \
-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /data/vllm-cache:/root/.cache \
-v /data:/data \
docker.io/ascendai/vllm-ascend:v0.9.2rc1 \
/bin/bash

echo 'Post install: '
echo 'docker exec -it cann-3000-pangu-1b /bin/bash'
echo 'wget https://gitee.com/ascend/pytorch/releases/download/v7.1.0.2-pytorch2.5.1/torch_npu-2.5.1.post3-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl'
#echo 'wget https://gitee.com/ascend/pytorch/releases/download/v7.1.RC1.alpha002-pytorch2.7.1/torch_npu-2.7.1rc1-cp311-cp311-manylinux_2_28_aarch64.whl' 
# vllm-ascend 0.9.2rc1 requires torch-npu==2.5.1.post1.dev20250619, but you have torch-npu 2.5.1.post3 which is incompatible.
echo 'pip3 install torch_npu-2.5.1.post3-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl --no-deps'
echo 'Note: Run script and models in /data'
