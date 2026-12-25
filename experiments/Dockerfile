# Byte-identical Python, packages and code to the native and KVM environments.
FROM ubuntu:24.04
COPY runtime /opt/tb
ENV PYTHONPATH=/opt/tb/site:/opt/tb/backend OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/opt/tb/python/bin/python3.12", "/opt/tb/experiments/worker.py"]
