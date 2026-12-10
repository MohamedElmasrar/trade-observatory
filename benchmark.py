"""Host-side experiment driver. Requires Python 3, curl and the Docker CLI."""

import argparse
import csv
import itertools
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

OUT = Path("results")
API = "http://127.0.0.1:8000"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def write_row(path, row):
    new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        if new:
            writer.writeheader()
        writer.writerow(row)


def environment(container):
    info = json.loads(command("docker", "info", "--format", "{{json .}}"))
    return {
        "docker_version": info["ServerVersion"],
        "host_cores": info["NCPU"],
        "host_memory_bytes": info["MemTotal"],
        "kernel": info["KernelVersion"],
        "backend_image": command(
            "docker", "inspect", "--format", "{{.Image}}", container
        ),
        "database_image": command(
            "docker",
            "inspect",
            "--format",
            "{{.Image}}",
            command("docker", "compose", "ps", "-q", "database"),
        ),
        "python": command("docker", "exec", container, "python", "--version"),
        "packages": command("docker", "exec", container, "pip", "freeze").splitlines(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs", nargs="+", default=["1:1", "2:2", "4:4"], metavar="VCPU:GIB"
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[10000, 50000, 100000, 500000]
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rate", type=float, default=0.04)
    parser.add_argument("--batch", type=int, default=25000)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--warmup-size", type=int, default=2000)
    args = parser.parse_args()
    if args.interval <= 0 or args.repetitions < 1:
        parser.error("interval and repetitions must be positive")
    container = command("docker", "compose", "ps", "-q", "backend")
    host = json.loads(command("docker", "inspect", container))[0]["HostConfig"]
    engine = command(
        "docker",
        "context",
        "inspect",
        "--format",
        '{{(index .Endpoints "docker").Host}}',
    )
    socket = os.environ.get("DOCKER_HOST", engine).removeprefix("unix://")
    database = command("docker", "compose", "ps", "-q", "database")

    def sample(service):
        url = f"http://localhost/containers/{service}/stats?stream=false&one-shot=true"
        data = json.loads(command("curl", "-fsS", "--unix-socket", socket, url))
        return (
            time.monotonic(),
            data["cpu_stats"]["cpu_usage"]["total_usage"],
            data["memory_stats"]["usage"],
        )

    def workload(size, seed):
        query = urlencode(
            {
                "size": size,
                "seed": seed,
                "rate": args.rate,
                "batch": args.batch,
                "benchmark": True,
            }
        )
        with urlopen(
            Request(f"{API}/pipeline?{query}", method="POST"), timeout=3600
        ) as response:
            return json.load(response)

    OUT.mkdir(exist_ok=True)
    suite = OUT / time.strftime("suite-%Y%m%d-%H%M%S")
    suite.mkdir()
    (suite / "parameters.json").write_text(json.dumps(vars(args), indent=2))
    (suite / "environment.json").write_text(
        json.dumps(environment(container), indent=2)
    )
    scenarios = list(
        itertools.product(range(1, args.repetitions + 1), args.sizes, args.configs)
    )
    random.Random(args.seed).shuffle(scenarios)
    try:
        for index, (rep, size, config) in enumerate(scenarios, 1):
            cpu, gib = map(int, config.split(":"))
            command(
                "docker",
                "update",
                "--cpus",
                str(cpu),
                "--memory",
                f"{gib}g",
                "--memory-swap",
                f"{2 * gib}g",
                container,
            )
            workload(min(size, args.warmup_size), args.seed)

            def sample_pair():
                return sample(container), sample(database)

            samples = [sample_pair()]
            with ThreadPoolExecutor(max_workers=1) as executor:
                request = executor.submit(workload, size, args.seed + rep)
                while not wait([request], timeout=args.interval).done:
                    samples.append(sample_pair())
                metrics = request.result()
            samples.append(sample_pair())
            resources = {}
            for prefix, series in zip(("", "db_"), zip(*samples)):
                first, last = series[0], series[-1]
                resources[prefix + "cpu_pct"] = (
                    100 * (last[1] - first[1]) / 1e9 / (last[0] - first[0])
                )
                resources[prefix + "peak_sampled_mib"] = (
                    max(s[2] for s in series) / 2**20
                )
            write_row(
                suite / "performance.csv",
                dict(
                    vcpu=cpu,
                    ram_gib=gib,
                    declarations=size,
                    repetition=rep,
                    seed=args.seed + rep,
                    **metrics,
                    **resources,
                    samples=len(samples),
                ),
            )
            print(
                f"{index}/{len(scenarios)}  {config}  {size:,} rows  {metrics['total_s']:.2f}s",
                flush=True,
            )
    finally:
        command(
            "docker",
            "update",
            "--cpus",
            str(host["NanoCpus"] / 1e9),
            "--memory",
            str(host["Memory"]),
            "--memory-swap",
            str(host["MemorySwap"]),
            container,
        )
    command(
        "docker",
        "compose",
        "exec",
        "-T",
        "-e",
        f"MPLCONFIGDIR=/tmp/chart-cache-{os.getuid()}",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "backend",
        "python",
        "charts.py",
        f"/results/{suite.name}",
    )
    (suite / "complete").touch()


if __name__ == "__main__":
    main()
