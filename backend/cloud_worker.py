"""Same customs worker for Ubuntu, Docker, and SQS deliveries."""

import argparse
import hashlib
import json
import logging
import os
import resource
import time
from pathlib import Path
from threading import Event, Thread
from uuid import UUID

import boto3
import numpy as np
import psycopg
from pipeline import DSN, SCHEMA, copy_batch, detector, generate, migrate, score_batch
from psycopg import sql

FLEET = os.getenv("FLEET", "local")
WORKER = os.getenv("WORKER_ID", "local")
# Include trained trees as well as the statistical model and both decision thresholds.
digest = hashlib.sha256()
for tree in detector.forest.estimators_:
    for field in (
        "feature",
        "threshold",
        "children_left",
        "children_right",
        "n_node_samples",
    ):
        digest.update(getattr(tree.tree_, field).tobytes())
for values in (detector.thresholds, detector.center, detector.scale):
    digest.update(values.tobytes())
MODEL_ID = digest.hexdigest()

DDL = """
CREATE TABLE IF NOT EXISTS experiment_workers (
 fleet text, worker text, model text, seen timestamptz, PRIMARY KEY(fleet,worker));
CREATE TABLE IF NOT EXISTS experiment_chunks (
 run uuid, part integer, fleet text, seed bigint, row_offset integer, n integer,
 rate double precision, released boolean DEFAULT false, worker text, model text,
 cpu_s double precision, peak_mib double precision, digest text,
 PRIMARY KEY(run,part));
"""


def table(run):
    return sql.Identifier("experiment_" + UUID(str(run)).hex)


def prepare(conn, run, size, chunk, seed, rate, fleet):
    conn.execute(sql.SQL("CREATE TABLE {} ").format(table(run)) + sql.SQL(SCHEMA))
    migrate(conn, table(run))
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO experiment_chunks(run,part,fleet,seed,row_offset,n,rate) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            [
                (run, part, fleet, seed, offset, min(chunk, size - offset), rate)
                for part, offset in enumerate(range(0, size, chunk))
            ],
        )


def process(conn, run, part):
    # A single transaction owns both the delivery receipt and the scored rows.
    with conn.transaction():
        row = conn.execute(
            """SELECT seed,row_offset,n,rate FROM experiment_chunks
            WHERE run=%s AND part=%s AND fleet=%s AND released AND worker IS NULL FOR UPDATE""",
            (run, part, FLEET),
        ).fetchone()
        if row is None:
            return
        start = time.process_time()
        seed, offset, size, rate = row
        frame = generate(size, np.random.default_rng([seed, part]), rate, offset)
        score_batch(frame)
        payload = frame.to_csv(header=False, index=False, float_format="%.9g")
        copy_batch(conn, table(run), frame.columns, payload)
        conn.execute(
            """UPDATE experiment_chunks SET worker=%s, model=%s,cpu_s=%s,
                     peak_mib=%s,digest=%s WHERE run=%s AND part=%s""",
            (
                WORKER,
                MODEL_ID,
                time.process_time() - start,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                hashlib.sha256(payload.encode()).hexdigest(),
                run,
                part,
            ),
        )


def heartbeat(stop):
    while not stop.is_set():
        try:
            with psycopg.connect(DSN) as conn:
                conn.execute(
                    """INSERT INTO experiment_workers VALUES (%s,%s,%s,now())
                  ON CONFLICT(fleet,worker) DO UPDATE SET seen=now(),model=excluded.model""",
                    (FLEET, WORKER, MODEL_ID),
                )
            if ready_file := os.getenv("READY_FILE"):
                Path(ready_file).touch()
        except psycopg.Error:
            logging.exception("Worker registration failed")
        stop.wait(5)


def serve(mode):
    queue = os.environ["QUEUE_URL"] if mode == "sqs" else None
    sqs = boto3.client("sqs") if queue else None
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(DDL)
        stop = Event()
        Thread(target=heartbeat, args=(stop,), daemon=True).start()
        try:
            while True:
                if sqs:
                    response = sqs.receive_message(
                        QueueUrl=queue, WaitTimeSeconds=10, MaxNumberOfMessages=1
                    )
                    for message in response.get("Messages", []):
                        task = json.loads(message["Body"])
                        process(conn, UUID(task["run"]), task["part"])
                        sqs.delete_message(
                            QueueUrl=queue, ReceiptHandle=message["ReceiptHandle"]
                        )
                else:
                    row = conn.execute(
                        """SELECT run,part FROM experiment_chunks WHERE fleet=%s
                        AND released AND worker IS NULL ORDER BY run,part LIMIT 1""",
                        (FLEET,),
                    ).fetchone()
                    if row:
                        process(conn, *row)
                    else:
                        time.sleep(0.1)
        finally:
            stop.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["direct", "sqs"])
    serve(parser.parse_args().mode)
