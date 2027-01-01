docker run -itd --name=cann-3000-sample --net=host --user=root --privileged  \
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
-v /data:/data \
docker.io/ascendai/cann:8.1.RC1 \
/bin/bash

echo 'Post install: '
echo 'docker exec -it cann-3000-sample /bin/bash'
echo 'pip install "ml-dtypes<0.6.0" "numpy==1.26.4" "protobuf>=4.25.3,<6.0.0"'
echo 'pip install onnxruntime-cann "onnx==1.16.1" jinja2 cloudpickle tornado --no-deps'
echo 'pip install ascend-nputop'
echo 'Note: Run script and models in /data'