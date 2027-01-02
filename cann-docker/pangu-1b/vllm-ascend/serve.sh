export VLLM_USE_V1=1
export ASCEND_RT_VISIBLE_DEVICES=0
#LOCAL_CKPT_DIR=/root/.cache/pangu_embedded_1b  # The pangu_embedded_1b bf16 weight
#SERVED_MODEL_NAME=pangu_embedded_1b

vllm serve openpangu/openPangu-Embedded-1B-model \
    --served-model-name pangu_embedded_1b \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000 \
    --max-num-seqs 1 \
    --max-model-len 32768 \
    --max-num-batched-tokens 4096 \
    --tokenizer-mode "slow" \
    --dtype bfloat16 \
    --distributed-executor-backend mp \
    --gpu-memory-utilization 0.93 \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill