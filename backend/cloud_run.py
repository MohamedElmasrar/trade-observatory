"""Run matched trials on the shared EC2 application server."""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from uuid import uuid4

import boto3
import psycopg
from cloud_worker import DDL, DSN, prepare, table
from psycopg import sql


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=row)
        if new:
            writer.writeheader()
        writer.writerow(row)


def capacity(client, group):
    fleet = client.describe_auto_scaling_groups(AutoScalingGroupNames=[group])[
        "AutoScalingGroups"
    ][0]
    return {i["InstanceId"]: i["LifecycleState"] for i in fleet["Instances"]}


def trial(args, conn, scaling, sqs, size, rep):
    run = uuid4()
    seed = args.seed + rep
    parts = math.ceil(size / args.chunk)
    fleet_size = {"C2": 2, "C3": 4}.get(args.scenario, 1)
    deadline = time.monotonic() + args.timeout
    while True:
        instances = capacity(scaling, args.group)
        ready = dict(
            conn.execute(
                """SELECT worker,model FROM experiment_workers WHERE fleet=%s
            AND seen > now()-interval '20 seconds'""",
                (args.fleet,),
            ).fetchall()
        )
        if len(instances) == fleet_size and all(
            state == "InService" and i in ready for i, state in instances.items()
        ):
            if len({ready[i] for i in instances}) != 1:
                raise ValueError("Worker model fingerprints differ")
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Workers did not reach the initial ready capacity")
        time.sleep(5)
    with conn.transaction():
        prepare(conn, run, size, args.chunk, seed, args.rate, args.fleet)
    waves = min(parts, args.waves)
    next_part = wave = 0
    start = time.monotonic()
    last_sample = start
    next_sample = start
    peak = len(instances)
    seconds = 0.0
    finished = None
    try:
        while True:
            now = time.monotonic()
            elapsed = now - start
            if elapsed > args.timeout:
                raise TimeoutError(f"Trial {run} exceeded its timeout")
            if now >= next_sample:
                current = capacity(scaling, args.group)
                seconds += len(instances) * (now - last_sample)
                instances, last_sample, next_sample = current, now, now + args.sample
                peak = max(peak, len(instances))
                append(
                    args.out / "capacity.csv",
                    dict(
                        run=run,
                        elapsed_s=elapsed,
                        instances=len(instances),
                        in_service=sum(v == "InService" for v in instances.values()),
                        states=json.dumps(instances, sort_keys=True),
                    ),
                )
            if wave < waves and elapsed >= wave * args.wave_interval:
                end = (wave + 1) * parts // waves
                conn.execute(
                    "UPDATE experiment_chunks SET released=true WHERE run=%s AND part >= %s AND part < %s",
                    (run, next_part, end),
                )
                if args.queue != "direct":
                    for first in range(next_part, end, 10):
                        entries = [
                            dict(
                                Id=str(p),
                                MessageBody=json.dumps(dict(run=str(run), part=p)),
                            )
                            for p in range(first, min(first + 10, end))
                        ]
                        result = sqs.send_message_batch(
                            QueueUrl=args.queue, Entries=entries
                        )
                        if result.get("Failed"):
                            raise RuntimeError(
                                f"SQS rejected tasks: {result['Failed']}"
                            )
                next_part, wave = end, wave + 1
            if wave == waves and finished is None:
                pending = conn.execute(
                    "SELECT count(*) FROM experiment_chunks WHERE run=%s AND worker IS NULL",
                    (run,),
                ).fetchone()[0]
                if pending == 0:
                    finished = time.monotonic() - start
            if (
                finished is not None
                and time.monotonic() - start >= finished + args.idle
            ):
                break
            time.sleep(0.1)
        window = time.monotonic() - start
        seconds += len(instances) * (start + window - last_sample)
        count = conn.execute(
            sql.SQL("SELECT count(*) FROM {}").format(table(run))
        ).fetchone()[0]
        if count != size:
            raise ValueError(f"Expected {size} declarations, found {count}")
        rows = conn.execute(
            """SELECT worker,model,cpu_s,peak_mib,digest FROM experiment_chunks
                               WHERE run=%s ORDER BY part""",
            (run,),
        ).fetchall()
        if len({r[1] for r in rows}) != 1:
            raise ValueError("Inconsistent model across chunks")
        cpu = sum(r[2] for r in rows)
        append(
            args.out / "trials.csv",
            dict(
                scenario=args.scenario,
                run=run,
                rows=size,
                repetition=rep,
                seed=seed,
                chunk=args.chunk,
                rate=args.rate,
                waves=waves,
                wave_interval_s=args.wave_interval,
                idle_s=args.idle,
                execution_s=finished,
                throughput=size / finished,
                cpu_seconds=cpu,
                cpu_pct_one_core=100 * cpu / finished,
                max_worker_rss_mib=max(r[3] for r in rows),
                workers_used=len({r[0] for r in rows}),
                peak_group_size=peak,
                window_s=window,
                worker_instance_seconds=seconds,
                usd_per_instance_hour=args.price,
                estimated_worker_usd=seconds * args.price / 3600,
                model=rows[0][1],
                checksum=hashlib.sha256(
                    "".join(r[4] for r in rows).encode()
                ).hexdigest(),
            ),
        )
    finally:
        with conn.transaction():
            conn.execute("DELETE FROM experiment_chunks WHERE run=%s", (run,))
            conn.execute(sql.SQL("DROP TABLE {}").format(table(run)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scenario", "fleet", "group", "queue"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--sizes", type=int, nargs="+", default=[10000, 50000, 100000, 500000]
    )
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--chunk", type=int, default=2500)
    p.add_argument("--waves", type=int, default=1)
    p.add_argument("--wave-interval", type=float, default=0)
    p.add_argument("--idle", type=float, default=0)
    p.add_argument("--sample", type=float, default=5)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--price", type=float, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--rate", type=float, default=0.04)
    args = p.parse_args()
    if (
        min(
            *args.sizes,
            args.repetitions,
            args.chunk,
            args.waves,
            args.timeout,
            args.sample,
            args.price,
        )
        <= 0
        or min(args.idle, args.wave_interval, args.seed) < 0
        or not 0 <= args.rate < 0.5
    ):
        p.error("Invalid workload, timing, price or rate")
    args.out.mkdir(parents=True, exist_ok=False)
    scaling = boto3.client("autoscaling")
    sqs = boto3.client("sqs") if args.queue != "direct" else None
    cases = [(n, r) for r in range(1, args.repetitions + 1) for n in args.sizes]
    random.Random(args.seed).shuffle(cases)
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(DDL)
        for size, rep in cases:
            trial(args, conn, scaling, sqs, size, rep)


if __name__ == "__main__":
    main()
