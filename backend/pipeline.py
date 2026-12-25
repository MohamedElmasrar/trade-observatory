import os
from collections import Counter
from time import perf_counter

import numpy as np
import psycopg
from ingest import read_batches, validate
from model import Detector, features, generate
from psycopg import sql

DSN = os.environ["DATABASE_URL"]
detector = Detector(
    seed=int(os.getenv("TRAIN_SEED", "734")),
    train_size=int(os.getenv("TRAIN_SIZE", "12000")),
    rate=float(os.getenv("TRAIN_RATE", "0.04")),
    trees=int(os.getenv("TREES", "32")),
)


def evaluate(breakdown=False):
    return detector.evaluate(
        breakdown=breakdown,
        seed=int(os.getenv("TEST_SEED", "735")),
        size=int(os.getenv("TEST_SIZE", "10000")),
        rate=float(os.getenv("TEST_RATE", "0.04")),
    )


SCHEMA = """(id integer primary key, day integer, product integer, origin integer,
port integer, kg double precision, usd double precision, freight double precision,
injected boolean, risk double precision, baseline double precision, flagged boolean)"""


def migrate(conn, target):
    conn.execute(
        sql.SQL("""ALTER TABLE {} ADD COLUMN IF NOT EXISTS anomaly_type text,
        ADD COLUMN IF NOT EXISTS injection_factor double precision,
        ADD COLUMN IF NOT EXISTS baseline_flagged boolean""").format(target)
    )


def score_batch(frame, x=None):
    if x is None:
        x = features(frame)
    scores = detector.score(x)
    frame["risk"], frame["baseline"] = scores.T
    frame["flagged"] = scores[:, 0] >= detector.thresholds[0]
    frame["baseline_flagged"] = scores[:, 1] >= detector.thresholds[1]


def copy_batch(conn, target, names, payload):
    columns = sql.SQL(", ").join(map(sql.Identifier, names))
    with conn.cursor().copy(
        sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT CSV)").format(target, columns)
    ) as copy:
        copy.write(payload)


def run(size, seed, rate=0.04, batch=25000, benchmark=False, source=None):
    """Replace the target table with generated rows, or with the CSV file at `source`."""
    target = sql.Identifier("bench_declarations" if benchmark else "declarations")
    if source is None:
        rng = np.random.default_rng(seed)
        frames = (
            generate(min(size - offset, batch), rng, rate, offset)
            for offset in range(0, size, batch)
        )
    else:
        frames = read_batches(source, batch)
    ingest = validation = prep = infer = serialization = writes = 0.0
    stored, rejected = 0, Counter()
    start = perf_counter()
    with psycopg.connect(DSN) as conn:
        conn.execute(
            sql.SQL("CREATE TABLE IF NOT EXISTS {} ").format(target) + sql.SQL(SCHEMA)
        )
        migrate(conn, target)
        conn.execute(sql.SQL("TRUNCATE {}").format(target))
        while True:
            t = perf_counter()
            frame = next(frames, None)
            if frame is None:
                break
            ingest += perf_counter() - t
            if source is not None:
                t = perf_counter()
                frame, counts = validate(frame)
                rejected.update(counts)
                validation += perf_counter() - t
                if frame.empty:
                    continue
            stored += len(frame)
            u = perf_counter()
            x = features(frame)
            v = perf_counter()
            score_batch(frame, x)
            w = perf_counter()
            payload = frame.to_csv(header=False, index=False, float_format="%.9g")
            serialized = perf_counter()
            copy_batch(conn, target, frame.columns, payload)
            prep += v - u
            infer += w - v
            serialization += serialized - w
            writes += perf_counter() - serialized
        if source is not None and stored == 0:
            raise ValueError("The file contains no valid declaration")
        start_commit = perf_counter()
        conn.commit()
        commit = perf_counter() - start_commit
    total = perf_counter() - start
    return {
        "source": "generated" if source is None else "csv",
        "rows": stored,
        "rejected": dict(rejected),
        "ingestion_s": ingest,
        "validation_s": validation,
        "preprocessing_s": prep,
        "inference_s": infer,
        "storage_s": serialization + writes,
        "serialization_s": serialization,
        "copy_s": writes,
        "commit_s": commit,
        "total_s": total,
        "rows_per_s": stored / total,
    }
