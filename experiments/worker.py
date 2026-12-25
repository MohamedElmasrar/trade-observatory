"""Benchmark worker: claims CSV chunks from PostgreSQL and times every stage.

It calls the project's own features, detector and COPY code. Two things differ from
backend/cloud_worker.py: rows come from a CSV byte range, and chunks are claimed with
SKIP LOCKED so that several local workers do not wait for the same row.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

START = time.time()
import numpy as np  # noqa: E402
import psycopg  # noqa: E402

IMPORTED = time.perf_counter()
from ingest import read_chunk, validate  # noqa: E402
from model import features, generate  # noqa: E402
from pipeline import DSN, copy_batch, detector  # noqa: E402
from psycopg import sql  # noqa: E402

TRAINING = time.perf_counter() - IMPORTED
STAGES = ["claim", "read", "validate", "features", "iforest", "zscore", "serialize", "copy", "mark", "commit"]


def table(run):
    return sql.Identifier(f"bench_rows_{run}")


def process(conn, run, source, path, name, trace=False):
    """Handle one chunk in one transaction. Returns its measurements, or None."""
    clock = time.perf_counter
    t = [clock()]
    cursor = conn.cursor()
    cursor.execute("BEGIN")
    row = cursor.execute(
        """SELECT part,first_byte,last_byte,n,row_offset,seed,rate FROM bench_chunks
        WHERE run=%s AND worker IS NULL ORDER BY part LIMIT 1 FOR UPDATE SKIP LOCKED""",
        (run,),
    ).fetchone()
    if row is None:
        cursor.execute("ROLLBACK")
        return None
    claimed = time.time()
    part, first, last, n, offset, seed, rate = row
    if trace:  # recovery test only: shows which chunk a killed worker held
        print(json.dumps(["claim", run, part, claimed]), flush=True)
    t.append(clock())
    cpu = time.thread_time()
    if source == "csv":
        frame = read_chunk(path, first, last)
    else:
        frame = generate(n, np.random.default_rng([seed, part]), rate, offset)
    t.append(clock())
    if source == "csv":
        frame, _ = validate(frame)
    t.append(clock())
    x = features(frame)
    t.append(clock())
    risk = -detector.forest.score_samples(x)
    t.append(clock())
    baseline = np.max(abs((x - detector.center) / detector.scale), axis=1)
    frame["risk"], frame["baseline"] = risk, baseline
    frame["flagged"] = risk >= detector.thresholds[0]
    frame["baseline_flagged"] = baseline >= detector.thresholds[1]
    t.append(clock())
    payload = frame.to_csv(header=False, index=False, float_format="%.9g")
    t.append(clock())
    cpu = time.thread_time() - cpu
    copy_batch(conn, table(run), frame.columns, payload)
    t.append(clock())
    cursor.execute(
        "UPDATE bench_chunks SET worker=%s WHERE run=%s AND part=%s", (name, run, part)
    )
    t.append(clock())
    cursor.execute("COMMIT")
    t.append(clock())
    return [
        run, part, name, len(frame), len(payload), claimed, time.time(), cpu,
        *(b - a for a, b in zip(t, t[1:])),
    ]


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return np.array([r.ru_utime, r.ru_stime, r.ru_nvcsw, r.ru_nivcsw, r.ru_majflt, r.ru_minflt], float)


def work(conn, run, source, path, name, trace=False):
    before, rows, begin = usage(), [], time.perf_counter()
    while True:
        row = process(conn, run, source, path, name, trace)
        if row:
            rows.append(row)
            continue
        # A chunk held by a stopped worker becomes claimable again, so check before leaving.
        if not conn.execute(
            "SELECT 1 FROM bench_chunks WHERE run=%s AND worker IS NULL LIMIT 1", (run,)
        ).fetchone():
            break
        time.sleep(0.002)
    spent, used = time.perf_counter() - begin, usage() - before
    # Metrics are stored only after the coordinator has closed the measured window.
    while not conn.execute("SELECT collect FROM bench_runs WHERE run=%s", (run,)).fetchone()[0]:
        time.sleep(0.005)
    names = ["run", "part", "worker", "n", "payload_bytes", "claimed_at", "done_at", "compute_cpu_s"]
    names += [f"{s}_s" for s in STAGES]
    with conn.transaction():
        with conn.cursor().copy(f"COPY bench_metrics ({','.join(names)}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
        conn.execute(
            "INSERT INTO bench_usage VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (run, name, len(rows), spent, *used.tolist(),
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        )
    conn.execute("SELECT pg_stat_force_next_flush()")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", default="w")
    parser.add_argument("--procs", type=int, default=1)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.procs > 1:
        children = [
            subprocess.Popen([*COMMAND, __file__, "--env", args.env, "--source", args.source,
                              "--name", f"{args.name}{i}"])
            for i in range(args.procs)
        ]
        sys.exit(max(c.wait() for c in children))
    libpython = next(Path(sys.base_prefix, "lib").glob("libpython3.12.so*"), None)
    info = dict(
        kernel=platform.release(), libc=" ".join(platform.libc_ver()), python=sys.version,
        libpython_sha256=hashlib.sha256(libpython.read_bytes()).hexdigest() if libpython else None,
        numpy=np.__version__, affinity=sorted(os.sched_getaffinity(0)),
        training_s=TRAINING, process_start=START, thresholds=detector.thresholds.tolist(),
        simd=np.show_config(mode="dicts")["SIMD Extensions"],
    )
    deadline = time.monotonic() + 60
    while True:
        try:
            conn = psycopg.connect(DSN, autocommit=True)
            break
        except psycopg.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
    trips = []
    for _ in range(200):
        s = time.perf_counter()
        conn.execute("SELECT 1").fetchone()
        trips.append(time.perf_counter() - s)
    info["roundtrip_ms"] = [1e3 * v for v in np.percentile(trips, [50, 95, 99])]
    conn.execute(
        "INSERT INTO bench_workers VALUES (%s,%s,%s,%s,clock_timestamp())",
        (args.env, args.name, json.dumps(info), time.time()),
    )
    while True:
        row = conn.execute(
            "SELECT run,source FROM bench_runs WHERE env=%s AND released AND NOT collect ORDER BY run LIMIT 1",
            (args.env,),
        ).fetchone()
        if row:
            work(conn, *row, args.source, args.name, args.trace)
        time.sleep(0.002)


COMMAND = json.loads(os.getenv("WORKER_COMMAND", json.dumps([sys.executable])))
if __name__ == "__main__":
    main()
