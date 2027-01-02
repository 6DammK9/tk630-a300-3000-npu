# docker exec -it cann-3000-pangu-1b /bin/bash
mkdir -p /data/models/openpangu--openPangu-Embedded-1B-model
huggingface-cli download openpangu/openPangu-Embedded-1B-model --local-dir /data/models/openpangu--openPangu-Embedded-1B-model