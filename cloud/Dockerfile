FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/customs
COPY cloud/requirements.lock cloud/requirements.lock
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -r cloud/requirements.lock
COPY backend backend
ENTRYPOINT ["/opt/venv/bin/python","backend/cloud_worker.py"]
