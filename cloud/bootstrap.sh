#!/usr/bin/env bash
set -euo pipefail
cd /opt/customs
umask 077
password=$(python3 -c 'import os,boto3; print(boto3.client("secretsmanager").get_secret_value(SecretId=os.environ["SECRET_ID"])["SecretString"])')
if [[ $1 == app ]]; then
    echo "CUSTOMS_DB_PASSWORD=$password" > .env
    private_ip=$(hostname -I | awk '{print $1}')
    echo "DB_BIND=$private_ip" >> .env
    python3 -m venv /opt/venv
    /opt/venv/bin/pip install -r cloud/requirements.lock
    echo "DATABASE_URL=postgresql://postgres:$password@$private_ip/customs" > /opt/customs/db.env
    docker compose -f compose.yaml -f cloud/app.compose.yaml up -d --build --wait
    touch /opt/customs/app-ready
    exit
fi
token=$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)
worker=$(curl -fsS -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)
mkdir -p /run/customs-worker
cat > worker.env <<EOF
DATABASE_URL=postgresql://postgres:$password@$DB_HOST/customs
WORKER_ID=$worker
READY_FILE=/run/customs-worker/ready
FLEET=$FLEET
QUEUE_URL=$QUEUE_URL
AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION
OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1
EOF
if [[ $1 == A ]]; then
    python3 -m venv /opt/venv
    /opt/venv/bin/pip install -r cloud/requirements.lock
    command='/opt/venv/bin/python backend/cloud_worker.py direct'
else
    apt-get install -y docker.io
    docker build -t customs-worker -f cloud/Dockerfile .
    mode=sqs
    [[ $1 != B ]] || mode=direct
    command="/usr/bin/docker run --rm --volume /run/customs-worker:/run/customs-worker --env-file /opt/customs/worker.env customs-worker $mode"
fi
cat >/etc/systemd/system/customs-worker.service <<EOF
[Unit]
After=network-online.target docker.service
[Service]
WorkingDirectory=/opt/customs
EnvironmentFile=/opt/customs/worker.env
ExecStart=$command
Restart=always
RestartSec=3
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now customs-worker
timeout 300 bash -c 'until test -f /run/customs-worker/ready; do sleep 1; done'
export WORKER_ID="$worker"
python3 - <<'PYTHON'
import boto3, os
boto3.client("autoscaling").complete_lifecycle_action(
    AutoScalingGroupName=os.environ["FLEET"], LifecycleHookName="worker-ready",
    InstanceId=os.environ["WORKER_ID"], LifecycleActionResult="CONTINUE")
PYTHON
