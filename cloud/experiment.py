"""Deploy and operate the AWS comparison from a workstation using AWS CLI v2."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shlex
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ["A", "B", "C1", "C2", "C3", "D"]


def aws(*args, capture=True):
    result = subprocess.run(
        ["aws", *args, "--no-cli-pager", "--output", "json"],
        check=True,
        stdout=subprocess.PIPE if capture else None,
        text=True,
    )
    return (
        json.loads(result.stdout)
        if capture and result.stdout and result.stdout.strip()
        else None
    )


def stack(name):
    return aws("cloudformation", "describe-stacks", "--stack-name", name)["Stacks"][0]


def deploy(name, template, params):
    aws(
        "cloudformation",
        "deploy",
        "--stack-name",
        name,
        "--template-file",
        str(ROOT / "cloud" / template),
        "--capabilities",
        "CAPABILITY_IAM",
        "--tags",
        "Project=Trade-Observatory",
        f"Scenario={params.get('Scenario','Shared')}",
        f"Name={name}",
        "--parameter-overrides",
        *[f"{k}={v}" for k, v in params.items()],
        capture=False,
    )


def remove(name):
    aws("cloudformation", "delete-stack", "--stack-name", name)
    aws("cloudformation", "wait", "stack-delete-complete", "--stack-name", name)


def shell(server, commands, timeout):
    response = aws(
        "ssm",
        "send-command",
        "--document-name",
        "AWS-RunShellScript",
        "--instance-ids",
        server,
        "--parameters",
        json.dumps(dict(commands=commands, executionTimeout=[str(timeout)])),
    )
    command = response["Command"]["CommandId"]
    deadline = time.monotonic() + timeout + 60
    try:
        while time.monotonic() < deadline:
            entries = aws("ssm", "list-command-invocations", "--command-id", command)[
                "CommandInvocations"
            ]
            if entries and entries[0]["Status"] == "Success":
                return
            if entries and entries[0]["Status"] not in (
                "Pending",
                "InProgress",
                "Delayed",
            ):
                failure = aws(
                    "ssm",
                    "get-command-invocation",
                    "--command-id",
                    command,
                    "--instance-id",
                    server,
                )
                raise RuntimeError(
                    failure.get("StandardErrorContent") or failure["Status"]
                )
            time.sleep(5)
        raise TimeoutError("SSM command timed out")
    except BaseException:
        aws("ssm", "cancel-command", "--command-id", command)
        raise


def setup(args):
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / "project.tgz"
        files = ["compose.yaml", "Makefile", "backend", "dashboard", "cloud"]
        subprocess.run(
            [
                "tar",
                "--sort=name",
                "--mtime=@0",
                "--owner=0",
                "--group=0",
                "--exclude=__pycache__",
                "-czf",
                str(bundle),
                "-C",
                str(ROOT),
                *files,
            ],
            check=True,
        )
        key = f"{args.stack}/bundles/{hashlib.sha256(bundle.read_bytes()).hexdigest()}.tgz"
        existing = aws("cloudformation", "list-stacks")["StackSummaries"]
        if any(
            item["StackName"] == args.stack and item["StackStatus"] != "DELETE_COMPLETE"
            for item in existing
        ):
            old = {
                x["ParameterKey"]: x["ParameterValue"]
                for x in stack(args.stack)["Parameters"]
            }
            if (old["BundleKey"], old["Bucket"], old["Subnet"], old["VpcId"]) != (
                key,
                args.bucket,
                args.subnet,
                args.vpc,
            ):
                raise ValueError(
                    "Use a new shared stack name for a changed bundle or network."
                )
            print("Shared stack already exists")
            return
        aws(
            "s3api",
            "put-object",
            "--bucket",
            args.bucket,
            "--key",
            key,
            "--body",
            str(bundle),
        )
    deploy(
        args.stack,
        "shared.yaml",
        dict(VpcId=args.vpc, Subnet=args.subnet, Bucket=args.bucket, BundleKey=key),
    )
    print(
        "Application bootstrap runs in cloud-init. The run command checks its readiness.",
        flush=True,
    )


def compare(folder):
    rows = []
    for f in sorted(folder.glob("*/trials.csv")):
        with f.open() as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        raise ValueError("No measured trials")
    rows.sort(key=lambda r: (int(r["rows"]), int(r["repetition"]), r["scenario"]))
    with (folder / "comparison.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "rows",
                "baseline",
                "candidate",
                "paired_trials",
                "geometric_speedup",
                "paired_bootstrap_low_95",
                "paired_bootstrap_high_95",
                "mean_paired_time_difference_s",
                "mean_paired_worker_cost_difference_usd",
            ]
        )
        for size, group in itertools.groupby(rows, key=lambda r: r["rows"]):
            cases = {}
            for row in group:
                case = cases.setdefault(row["scenario"], {})
                if row["repetition"] in case:
                    raise ValueError("Duplicate scenario repetition")
                case[row["repetition"]] = row
            for a, b in [
                ("A", "B"),
                ("B", "C1"),
                ("C1", "C2"),
                ("C1", "C3"),
                ("B", "C2"),
                ("B", "C3"),
                ("C1", "D"),
                ("C2", "D"),
                ("C3", "D"),
            ]:
                if a not in cases or b not in cases:
                    continue
                if cases[a].keys() != cases[b].keys():
                    raise ValueError("Unmatched repetitions")
                speed, dt, cost = [], [], []
                for rep, x in cases[a].items():
                    y = cases[b][rep]
                    for k in (
                        "checksum",
                        "model",
                        "seed",
                        "chunk",
                        "rate",
                        "waves",
                        "wave_interval_s",
                        "idle_s",
                        "usd_per_instance_hour",
                    ):
                        if x[k] != y[k]:
                            raise ValueError(
                                f"Unmatched {k} at {a}/{b}, repetition {rep}"
                            )
                    t, u = float(x["execution_s"]), float(y["execution_s"])
                    speed.append(math.log(t / u))
                    dt.append(u - t)
                    cost.append(
                        float(y["estimated_worker_usd"])
                        - float(x["estimated_worker_usd"])
                    )
                interval = ["", ""]
                if len(speed) > 1:
                    rng = random.Random(2026)
                    estimates = sorted(
                        math.exp(statistics.fmean(rng.choices(speed, k=len(speed))))
                        for _ in range(4000)
                    )
                    interval = [estimates[99], estimates[3899]]
                writer.writerow(
                    [
                        size,
                        a,
                        b,
                        len(speed),
                        math.exp(statistics.mean(speed)),
                        *interval,
                        statistics.mean(dt),
                        statistics.mean(cost),
                    ]
                )


def run(args):
    shared = stack(args.stack)
    outputs = {x["OutputKey"]: x["OutputValue"] for x in shared["Outputs"]}
    params = {x["ParameterKey"]: x["ParameterValue"] for x in shared["Parameters"]}
    server = outputs["Server"]
    # The instance must already be registered with Systems Manager.
    deadline = time.monotonic() + 900
    while not aws(
        "ssm",
        "describe-instance-information",
        "--filters",
        f"Key=InstanceIds,Values={server}",
    )["InstanceInformationList"]:
        if time.monotonic() > deadline:
            raise TimeoutError("Shared server did not register with Systems Manager")
        time.sleep(5)
    shell(
        server,
        [
            "set -eu",
            "timeout 1200 bash -c 'until test -f /opt/customs/app-ready; do sleep 5; done'",
        ],
        1250,
    )
    suite = "aws-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    folder = ROOT / "results" / suite
    folder.mkdir(parents=True)
    order = args.scenarios.copy()
    random.Random(args.seed).shuffle(order)
    (folder / "settings.json").write_text(
        json.dumps(
            dict(
                vars(args),
                order=order,
                ami=outputs["Image"],
                bundle=params["BundleKey"],
                instance_type="m7i-flex.large",
                region=os.environ["AWS_DEFAULT_REGION"],
            ),
            indent=2,
        )
    )
    for scenario in order:
        fleet = f"{args.stack}-{suite}-{scenario.lower()}"
        resources = dict(
            Subnet=params["Subnet"],
            WorkerSG=outputs["WorkerSG"],
            Ami=outputs["Image"],
            Secret=outputs["Secret"],
            Address=outputs["Address"],
            Bucket=params["Bucket"],
            BundleKey=params["BundleKey"],
            Scenario=scenario,
            QueueName=f"{args.stack}-jobs-{suite}-{scenario.lower()}",
            TargetBacklog=args.backlog,
        )
        print(f"Starting {scenario} on {fleet}", flush=True)
        try:
            deploy(fleet, "workers.yaml", resources)
            output = {x["OutputKey"]: x["OutputValue"] for x in stack(fleet)["Outputs"]}
            relative = f"results/{suite}/{scenario}"
            prefix = f"{args.stack}/{relative}"
            runner = [
                "/opt/venv/bin/python",
                "backend/cloud_run.py",
                "--scenario",
                scenario,
                "--fleet",
                fleet,
                "--group",
                output["Group"],
                "--queue",
                output["QueueUrl"],
                "--out",
                relative,
                "--sizes",
                *map(str, args.sizes),
            ]
            for name in (
                "price",
                "chunk",
                "repetitions",
                "seed",
                "rate",
                "waves",
                "wave_interval",
                "idle",
                "timeout",
                "sample",
            ):
                runner += ["--" + name.replace("_", "-"), str(getattr(args, name))]
            upload = (
                "import boto3,pathlib; p=pathlib.Path(" + repr(relative) + "); "
                "[boto3.client('s3').upload_file(str(f),"
                + repr(params["Bucket"])
                + ","
                + repr(prefix + "/")
                + "+f.name) for f in p.glob('*.csv')]"
            )
            shell(
                server,
                [
                    "set -eu",
                    "cd /opt/customs",
                    "set -a",
                    ". ./db.env",
                    "export AWS_DEFAULT_REGION="
                    + shlex.quote(os.environ["AWS_DEFAULT_REGION"]),
                    "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
                    shlex.join(
                        ["flock", "-n", "/var/lock/customs-experiment.lock", *runner]
                    ),
                    "python3 -c " + shlex.quote(upload),
                ],
                args.command_timeout,
            )
            aws(
                "s3",
                "cp",
                "--recursive",
                f"s3://{params['Bucket']}/{prefix}/",
                str(folder / scenario),
                capture=False,
            )
        finally:
            remove(fleet)
    compare(folder)
    print(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--stack", default="customs-study")
    actions = parser.add_subparsers(dest="action", required=True)
    shared = actions.add_parser("setup")
    for key in ("vpc", "subnet", "bucket"):
        shared.add_argument("--" + key, required=True)
    bench = actions.add_parser("run")
    bench.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    bench.add_argument(
        "--sizes", type=int, nargs="+", default=[10000, 50000, 100000, 500000]
    )
    for name, typ, default in [
        ("repetitions", int, 5),
        ("seed", int, 2026),
        ("rate", float, 0.04),
        ("chunk", int, 2500),
        ("waves", int, 1),
        ("wave-interval", float, 0),
        ("idle", float, 0),
        ("sample", float, 5),
        ("timeout", int, 3600),
        ("command-timeout", int, 86400),
        ("backlog", int, 4),
    ]:
        bench.add_argument("--" + name, type=typ, default=default)
    bench.add_argument(
        "--price",
        type=float,
        required=True,
        help="Regional Linux on-demand m7i-flex.large USD per instance-hour",
    )
    actions.add_parser("teardown")
    args = parser.parse_args()
    if not re.fullmatch("[a-z][a-z0-9-]{0,30}", args.stack):
        parser.error("Use a short lowercase stack name")
    if args.action == "run" and (
        len(set(args.scenarios)) != len(args.scenarios)
        or len(set(args.sizes)) != len(args.sizes)
        or min(
            *args.sizes,
            args.price,
            args.backlog,
            args.repetitions,
            args.chunk,
            args.timeout,
            args.waves,
            args.sample,
        )
        <= 0
        or not 30 <= args.command_timeout <= 172800
        or min(args.wave_interval, args.idle, args.seed) < 0
        or not 0 <= args.rate < 0.5
    ):
        parser.error("Invalid experiment parameters")
    os.environ["AWS_DEFAULT_REGION"] = args.region
    os.environ["AWS_REGION"] = args.region
    if args.action == "setup":
        setup(args)
    elif args.action == "run":
        run(args)
    else:
        remove(args.stack)


if __name__ == "__main__":
    main()
