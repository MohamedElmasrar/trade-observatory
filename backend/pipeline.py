import os
from time import perf_counter

import numpy as np
import psycopg
from model import Detector, features, generate
from psycopg import sql

DSN = os.environ["DATABASE_URL"]
detector = Detector(
    seed=int(os.getenv("TRAIN_SEED", "734")),
    train_size=int(os.getenv("TRAIN_SIZE", "12000")),
    rate=float(os.getenv("TRAIN_RATE", "0.04")),
    trees=int(os.getenv("TREES", "32")),
)


def evaluate():
    return detector.evaluate(
        seed=int(os.getenv("TEST_SEED", "735")),
        size=int(os.getenv("TEST_SIZE", "10000")),
        rate=float(os.getenv("TEST_RATE", "0.04")),
    )


SCHEMA = """(id integer primary key, day integer, product integer, origin integer,
port integer, kg double precision, usd double precision, freight double precision,
injected boolean, risk double precision, baseline double precision, flagged boolean)"""


def run(size, seed, rate=0.04, batch=25000, benchmark=False):
    target = sql.Identifier("bench_declarations" if benchmark else "declarations")
    rng = np.random.default_rng(seed)
    ingest = prep = infer = storage = 0.0
    start = perf_counter()
    with psycopg.connect(DSN) as conn:
        conn.execute(
            sql.SQL("CREATE TABLE IF NOT EXISTS {} ").format(target) + sql.SQL(SCHEMA)
        )
        conn.execute(sql.SQL("TRUNCATE {}").format(target))
        for offset in range(0, size, batch):
            t = perf_counter()
            frame = generate(min(size - offset, batch), rng, rate, offset)
            u = perf_counter()
            x = features(frame)
            v = perf_counter()
            scores = detector.score(x)
            frame["risk"], frame["baseline"] = scores.T
            frame["flagged"] = scores[:, 0] >= detector.thresholds[0]
            w = perf_counter()
            with conn.cursor().copy(
                sql.SQL("COPY {} FROM STDIN WITH (FORMAT CSV)").format(target)
            ) as copy:
                copy.write(frame.to_csv(header=False, index=False, float_format="%.9g"))
            ingest += u - t
            prep += v - u
            infer += w - v
            storage += perf_counter() - w
    total = perf_counter() - start
    return {
        "ingestion_s": ingest,
        "preprocessing_s": prep,
        "inference_s": infer,
        "storage_s": storage,
        "total_s": total,
        "rows_per_s": size / total,
    }
