# OM inference API for Ascend 310 (pyACL) — built from the vllm-ascend image
# (same base as the cann-3000-pangu-1b container; includes CANN toolkit + acl).
FROM docker.io/ascendai/vllm-ascend:v0.9.2rc1

# venv keeps the image's torch/numpy; pins transformers==4.53.2 (required by
# openPangu remote code; image ships 4.52.4 which lacks transformers.masking_utils)
RUN python3 -m venv --system-site-packages /opt/omenv \
 && /opt/omenv/bin/pip install --no-cache-dir "transformers==4.53.2" fastapi uvicorn

COPY 05-om-api.py /srv/05-om-api.py
EXPOSE 18000

# model dir + OM are expected as mounts (see docker-compose.yaml);
# run script directly as the command.
# NOTE: keep the base image's env-sourcing entrypoint (set_env.sh supplies
# LD_LIBRARY_PATH incl. driver libs — a bare ENTRYPOINT override loses it and
# `import acl` fails with libascend_hal.so not found).
ENTRYPOINT ["/bin/bash","-c","source /usr/local/Ascend/ascend-toolkit/set_env.sh && source /usr/local/Ascend/nnal/atb/set_env.sh && exec /opt/omenv/bin/python -u /srv/05-om-api.py \"$@\"","--"]
CMD ["--port", "18000"]
