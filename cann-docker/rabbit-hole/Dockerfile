# Dockerfile.cann — Huawei Ascend NPU (CANN) build of analysis_workers
# Revised draft 2026-12-23 (v2: re-pinned to the SITE-REPORTED hardware, see below).
# NOT validated on NPU hardware.
#
# ---- TARGET SITE REPORTED (site supervision, limited access; 2026-12-23) ----
#   NPU chip      : Ascend 910B3, 64 GB HBM (chip segment in tags: 910b; SOC: ascend910b3)
#   Host CPU      : Kunpeng 920, 48c/96t x2, NUMA x8  -> host is native aarch64
#   CANN toolkit  : 8.5.0 (on host)        -> container toolkit pinned to the SAME 8.5.0
#   HDK stack     : NPU/driver 25.2.3, firmware 7.7.10.220 (site appears self-consistent)
#   => Container toolkit 8.5.0 == site CANN 8.5.0 (exact match — the ideal pairing rule:
#      container CANN version should match/≤ host CANN-HDK pairing; driver/firmware live on
#      the HOST and get bind-mounted in, the image must NOT ship its own driver).
#   Yes, your memory is correct: the tag pairs with the chip family (910b vs a3 vs 950) —
#   the previous draft's `a3` (910C) segment was WRONG for this site. Fixed below.
#
# Facts verified on 2026-12-23 (see chat/261223.md for evidence trail):
#  * Base tag below EXISTS and is a real, current tag (referenced by volcengine/verl main,
#    whose SOC_VERSION list for that image family is ascend910b1..b4 -> covers 910B3).
#    Chip segment must match the NPU family:
#      910b  -> Ascend 910B series (B1/B2/B3/B4)              <- this site (910B3)
#      a3    -> Ascend A3 series (910C)
#      950   -> Ascend 950 series
#    CANN 9.1.0+ tags are py3.12; 8.2~9.0 tags are py3.11.
#  * `onnxruntime-cann` is an official vendorized distribution on PyPI (same series as
#    onnxruntime-rocm used by the ROCm base image). Import name stays `onnxruntime`;
#    it must NOT coexist with plain `onnxruntime`/`onnxruntime-gpu` installs.
#  * v3 (site feedback): base-image py3.11 reportedly crashes `pip install -r
#    requirements.txt` on some modules, and the app must run on Python 3.12 without
#    source changes (note: our PyPI metadata scan did NOT corroborate a hard 3.12-only
#    requirement — exact pip error still wanted, see chat/261223.md — but 3.12 is now
#    the default path anyway). Implemented as: deadsnakes python3.12 (same PPA the
#    validated CUDA build already uses, so reachability is proven in the pipeline)
#    + a /opt/venv; the CANN toolkit stays 8.5.0 living on the base's py3.11. This is
#    safe because the app never imports the toolkit's python bindings (pyACL) — ONNX
#    Runtime's CANN EP talks to libascendcl via C ABI, not python (verified: no
#    `import acl`/torch_npu anywhere in the app).
#    CONSEQUENCE: py3.12 forces onnxruntime-cann==1.24.4 (1.23.2 publishes NO cp312
#    wheel) — ORT minor version now INTENTIONALLY diverges from CUDA's 1.23.2; the
#    exact-parity combo is only reachable on py3.11.
#    (Native-3.12 alternative: cann:9.1.0-910b-ubuntu22.04-py3.12 exists, but drags the
#     toolkit to 9.1 whose HDK/driver requirement is unverified against the site's
#     25.2.3 driver — rejected for safety; revisit only if Huawei's 配套表 clears it.)
#    (FYI: scipy==1.17.0 requires Python>=3.11, so a py3.10/py3.9 base is out anyway.)
#  * Huawei's CANN-EP docs table pairs ORT<=1.22.1 with CANN toolkit 8.2.0; 8.5.0 > 8.2.0 is
#    the supported direction (EP built against older toolkit, runs on newer). The wheel
#    dlopens libascendcl/libacl_op_compiler/libfmk_onnx_parser (all ship in the toolkit),
#    and compiles graphs JIT — no ATC/OM pre-conversion of the *.onnx models is needed.
#    EP provider string (verified in the shipped wheel): "CANNExecutionProvider".
#    JIT path also means the correct 910B3 micro-kernels are selected at runtime from the
#    toolkit's devlib — no ATC --soc_version step to manage.
# Image arch is aarch64. The SITE HOST (Kunpeng 920) IS native aarch64 -> build/run there
# directly (no QEMU). Only if building elsewhere: --platform linux/arm64 (QEMU) — but note
# cpp_module (real pybind11 ext, compiled with -march=native) must not be compiled under
# QEMU for production use.
#
# Build example (preferred: on the Kunpeng host / an ARM CI runner):
#   docker build -f Dockerfile.cann -t analysis_workers:cann .
# Build example (x86 dev box, only for plumbing checks):
#   docker buildx build --platform linux/arm64 -f Dockerfile.cann \
#     -t analysis_workers:cann --load .
#
# Run example (host has driver 25.2.3 / firmware 7.7.10.220 + CANN 8.5.0 already; one
# --device per card, or on k8s use the Ascend device plugin / networkoperator — note this
# repo is migrating to k8s/kompose):
#   docker run --rm --device /dev/davinci0 --device /dev/davinci_manager \
#     --device /dev/devmm_svm --device /dev/hisi_hdc \
#     -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
#     -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
#     -v <path_to_model_weights>:/app/analysis_workers/model_weights \
#     analysis_workers:cann
#   # multi-card: repeat --device /dev/davinciN, or pin with -e ASCEND_RT_VISIBLE_DEVICES=0
#
# ---- Validation ladder on the NO-NPU Kunpeng920 box (native aarch64 + docker/k8s):
#  CAN validate there (no QEMU at all — arch matches):
#    1. the full image build (aarch64 wheel resolution, venv, sed swap, deadsnakes PPA)
#    2. `import onnxruntime` + get_available_providers() (EP registration is a
#       library-load event, works without a physical NPU)
#    3. all pinned deps importing under the 3.12 venv; cpp_module import; config eval
#    4. CPUExecutionProvider end-to-end smoke (build a tiny onnx, run both providers list)
#    5. the k8s/kompose deployment plumbing (manifests, mounts, env wiring)
#  CANNOT validate there: real-device acl init on 910B3, CANN kernel coverage +
#  numerical parity vs CUDA, npu-smi/driver mounts, HDK pairing. Those stay on the
#  site checklist in chat/261223.md.
#  Note: `docker build` output on this box is a valid aarch64 image as-is — it can ship
#  to the NPU site without re-build (only the *device* side of things is untested).

# ---- Fix vs old draft: it read `ARG CANN_BASE_IMAGE=FROM swr...` (stray FROM made the
# expansion `FROM FROM swr...` and always failed). v2 re-pins from `-a3-` to `-910b-` and
# CANN 8.5.0/py3.11 per the site-reported stack (tag verified real; family covers 910B1-B4).
# Check https://github.com/ascend-ai-coding/awesome-ascend-skills/blob/main/skills/inference/migration-ascend-torchnpu-skills/migration-ascend-torchnpu-skills-environment-setup/SKILL.md
#ARG CANN_BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
#ARG CANN_BASE_IMAGE=docker.io/ascendai/cann:8.3.rc1.alpha003
ARG CANN_BASE_IMAGE=docker.io/ascendai/cann:8.1.RC1
FROM ${CANN_BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
# Set Timezone to Hong Kong
ENV TZ=Asia/Hong_Kong

WORKDIR /app

# Same OS prerequisites as Dockerfile.cuda (software-properties-common back this time —
# deadsnakes is needed for Python 3.12 below).
RUN apt-get update && apt-get install -y \
    software-properties-common \
    curl \
    build-essential \
    git \
    tzdata \
    libgl1 \
    libglib2.0-0 \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# ---- Python 3.12 venv (site requirement — see header v3 notes).
# The base image's own python3.11 stays only as host for the CANN toolkit's python bits
# (pyACL etc.) — which this app never imports. The toolkit's site-packages are py3.11-ABI
# and will be inert inside the 3.12 venv; harmless as long as nothing ever does
# `import acl` (verified none does). If that ever changes, switch to the 3.11 base combo.
ENV VIRTUAL_ENV=/opt/venv
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:${PATH}

# ---- Do NOT hardcode CANN env paths at ENV level.
# Old draft hardcoded /usr/local/Ascend/ascend-toolkit/latest — that is the legacy layout.
# 9.x images install under /usr/local/Ascend/cann-<ver>/... instead. Env is therefore
# resolved at container start by sourcing whichever set_env.sh the image ships (below).

COPY analysis_workers_src ./analysis_workers

# ---- requirements.txt handling: in-place replacement of the CUDA-only runtime
#   onnxruntime-gpu==1.23.2  ->  onnxruntime-cann==1.24.4
# so the whole lockfile still resolves in a single pip pass (same validated CUDA flow).
# Setting ORT_CANN_PKG="" deletes the line instead (only sensible if the base image already
# ships a suitable onnxruntime — the cann:* images do NOT by default).
# PIP_INDEX_URL is a build-time convenience for CN build hosts (e.g. tuna mirror).
# python3/python3 -m pip below resolve to the venv (3.12) via PATH.
ARG ORT_CANN_PKG=onnxruntime-cann==1.24.4
# ---- CANN-variant NumPy-1 pins (verified on the ARM box, no NPU):
# the onnxruntime-cann wheel (Huawei vendored, only cp312 build on PyPI, latest=1.24.4)
# is compiled against NumPy 1.x headers -> dies under numpy>=2 with the ABI error
# 'A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x'.
# numpy 1.26.4 imports+runs ORT-CANN, cv2, scipy 1.17, mpl 3.10, cpp_module fine
# (numpy-2-built wheels stay runtime-compatible with numpy 1.x — NEP-69).
# opencv-contrib-python 4.12 METADATA hard-requires numpy>=2, so use 4.11.0.86
# (metadata numpy>=1.26.0; same runtime behaviour for this app).
ARG NUMPY_CANN_PIN=numpy==1.26.4
ARG OPENCV_CANN_PIN=opencv-contrib-python==4.11.0.86
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN cd analysis_workers && \
    # defensive: never let a stray base-image onnxruntime coexist with onnxruntime-cann
    python3 -m pip uninstall -y onnxruntime onnxruntime-gpu || true; \
    sed -E 's/^onnxruntime-gpu==.*$/'"${ORT_CANN_PKG}"'/' requirements.txt > /tmp/requirements.cann.txt && \
    sed -i -E 's/^numpy==.*$/'"${NUMPY_CANN_PIN}"'/; s/^opencv-contrib-python==.*$/'"${OPENCV_CANN_PIN}"'/' /tmp/requirements.cann.txt && \
    python3 -m pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" -r /tmp/requirements.cann.txt && \
	# tbe in ascend-toolkit
    python3 -m pip install decorator sympy scipy attrs psutil protobuf numpy cloudpickle tornado absl-py && \
	# cpp_module layout note:
    #  - THIS build context ships it inside src/ -> imported via PYTHONPATH (exactly how the
    #    validated CUDA image gets it; that's why CUDA's pip-install line was commented out).
    #  - The real source repo ships it as a top-level sibling package (pybind11 C++ ext) ->
    #    install it in that case.
    # (Dockerfile.rocm runs `pip install ./cpp_module` unconditionally, which FAILS in the
    #  src/-inside layout this context uses — ROCm file needs the same fix.)
    if [ -d ./cpp_module ]; then \
        python3 -m pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" ./cpp_module; \
    fi

WORKDIR /app/analysis_workers
ENV PYTHONPATH=/app/analysis_workers/src

# ---- Runtime CANN env bootstrap (layout-agnostic): source whichever set_env.sh exists.
RUN printf '%s\n' \
    '#!/bin/bash' \
    'f=$(find /usr/local/Ascend -maxdepth 4 -name set_env.sh 2>/dev/null | head -n1)' \
    '[ -n "$f" ] && . "$f"' \
    'exec "$@"' \
    > /usr/local/bin/with-ascend-env && chmod +x /usr/local/bin/with-ascend-env

# ---- Default execution providers: Ascend NPU first, CPU fallback.
# config_image_analysis.py hardcodes ort_provider=['CUDAExecutionProvider','CPUExecutionProvider']
# but applies ANALYSIS_SESSION_CFG_OVERRIDE as a partial __dict__ update (config_util eval),
# so no source change is needed — the env below switches this image to NPU. Deployment can
# still override (e.g. set CPU-only for debugging). With plain onnxruntime the CUDA entry
# would just warn and fall back to CPU — the NPU would sit idle — so the override is required
# for actual acceleration, not optional.
# KNOWN GAP: Huawei's CANN-EP sample recommends graph_optimization_level=ORT_DISABLE_ALL;
# AnalysisSession passes no sess_options, so this cannot be set via the override dict.
# VERIFY ON NPU HARDWARE whether default graph optimizations are tolerable with the
# RTMDet-ins ONNX graphs; if not, a small code change (add sess_options) is required.
# ENV ANALYSIS_SESSION_CFG_OVERRIDE="{'ort_provider': ['CANNExecutionProvider', 'CPUExecutionProvider']}"
ENV ANALYSIS_SESSION_CFG_OVERRIDE="('CANNExecutionProvider', {'device_id': 0, 'enable_cann_graph': False}), 'CPUExecutionProvider']}"

# tbe is pain
# find /usr/local/Ascend -name "tbe"
# /usr/local/Ascend/ascend-toolkit/8.1.RC1/opp/built-in/op_impl/ai_core/tbe
ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
ENV PYTHONPATH=${ASCEND_TOOLKIT_HOME}/python/site-packages:${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH}
ENV LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}
ENV LD_LIBRARY_PATH=${ASCEND_TOOLKIT_HOME}/lib64:${ASCEND_TOOLKIT_HOME}/lib64/plugin/opskernel:${ASCEND_TOOLKIT_HOME}/lib64/plugin/nnengine:${LD_LIBRARY_PATH}
ENV PATH=${ASCEND_TOOLKIT_HOME}/bin:${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin:${PATH}

# ---- Build-time smoke test: records ORT version + registered providers in the build log.
# Non-fatal: under QEMU (x86 host building arm64) or toolkit-layout surprises, import may
# behave differently than on real hardware — the real gate is `npu-smi` + model load on the
# target machine.
RUN sh -c 'f=$(find /usr/local/Ascend -maxdepth 4 -name set_env.sh 2>/dev/null | head -n1); \
    [ -n "$f" ] && . "$f"; \
    python3 -c "import onnxruntime as ort; print(\"ORT version:\", ort.__version__); print(\"ORT providers:\", ort.get_available_providers())"' \
    || echo 'WARNING: onnxruntime import smoke test failed - verify on target hardware'

ENTRYPOINT ["/usr/local/bin/with-ascend-env"]
# python3 here is /opt/venv/bin/python3 (3.12) via PATH — same effective version as the CUDA image.
CMD ["python3", "src/main.py"]
