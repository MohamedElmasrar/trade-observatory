import tempfile
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from time import monotonic

import psycopg
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from model import ORIGINS, PORTS, PRICES, PRODUCTS, expected_freight
from pipeline import DSN, detector, evaluate, migrate, run
from psycopg.rows import dict_row

TITLE = "Virtualized Cloud Infrastructure for AI-Driven Trade Data Analytics and Customs Decision Support"

MAX_UPLOAD = 512 * 2**20


@asynccontextmanager
async def lifespan(app):
    with psycopg.connect(DSN) as conn:
        exists = conn.execute("SELECT to_regclass('declarations')").fetchone()[0]
        if exists:
            migrate(conn, psycopg.sql.Identifier("declarations"))
    if not exists:
        run(10000, 42)
    yield


app = FastAPI(title=TITLE, lifespan=lifespan)


@app.get("/health")
def health():
    with psycopg.connect(DSN) as conn:
        conn.execute("SELECT 1")
    return {"status": "ready"}


@app.post("/pipeline")
def pipeline(
    size: int = Query(10000, ge=1, le=5000000),
    seed: int = Query(42, ge=0),
    rate: float = Query(0.04, gt=0, lt=0.5),
    batch: int = Query(25000, ge=1, le=50000),
    benchmark: bool = False,
):
    return run(size, seed, rate, batch, benchmark)


@app.post("/ingest")
async def ingest(request: Request, batch: int = Query(25000, ge=1, le=50000)):
    """Replace the declarations with the CSV sent as the request body."""
    received = 0
    with tempfile.NamedTemporaryFile(suffix=".csv") as file:
        async for part in request.stream():
            received += len(part)
            if received > MAX_UPLOAD:
                raise HTTPException(413, "The file exceeds 512 MiB")
            file.write(part)
        file.flush()
        try:
            return await run_in_threadpool(
                run, None, None, batch=batch, source=file.name
            )
        except (ValueError, psycopg.errors.UniqueViolation) as error:
            raise HTTPException(422, str(error)) from error


@app.get("/evaluation")
def evaluation():
    return evaluate()


@app.get("/evaluation/breakdown")
def evaluation_breakdown():
    return evaluate(breakdown=True)


@app.get("/overview")
def overview():
    with psycopg.connect(DSN, row_factory=dict_row) as conn:
        summary = conn.execute("""SELECT count(*) AS declarations, sum(usd) AS value,
          sum(kg) AS weight, count(*) FILTER (WHERE flagged) AS flagged FROM declarations""").fetchone()
        daily = conn.execute("""SELECT date '2025-01-01'+day AS date, sum(usd) AS usd,
          count(*) AS entries FROM declarations GROUP BY day ORDER BY day""").fetchall()
        products = conn.execute(
            "SELECT product, sum(usd) AS usd FROM declarations GROUP BY product ORDER BY 2 DESC"
        ).fetchall()
    for row in products:
        row["product"] = PRODUCTS[row["product"]]
    return {"summary": summary, "daily": daily, "products": products}


@app.get("/risk")
def risk(
    port: int | None = Query(None, ge=0, le=2),
    flagged: bool = True,
    limit: int = Query(200, ge=1, le=2000),
):
    with psycopg.connect(DSN, row_factory=dict_row) as conn:
        rows = conn.execute(
            """SELECT * FROM declarations WHERE (%s::int IS NULL OR port=%s)
          AND (NOT %s OR flagged) ORDER BY risk DESC,id LIMIT %s""",
            (port, port, flagged, limit),
        ).fetchall()
    for row in rows:
        row.update(
            unit_price=row["usd"] / row["kg"],
            reference_price=PRICES[row["product"]],
            expected_freight=expected_freight(row["kg"]),
            baseline_current_flag=bool(row["baseline"] >= detector.thresholds[1]),
            origin=ORIGINS[row["origin"]],
            port=PORTS[row["port"]],
            product=PRODUCTS[row["product"]],
            date=date(2025, 1, 1) + timedelta(days=row.pop("day")),
        )
    return rows


@app.get("/telemetry")
def telemetry():
    root = Path("/sys/fs/cgroup")
    if not (root / "cpu.stat").exists() or not (root / "memory.current").exists():
        return {"available": False}
    cpu = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
    return {
        "available": True,
        "time_s": monotonic(),
        "cpu_s": int(cpu["usage_usec"]) / 1e6,
        "memory_mib": int((root / "memory.current").read_text()) / 2**20,
    }
