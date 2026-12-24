import asyncio
import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen
from uuid import uuid4

import api
import numpy as np
import pandas as pd
import psycopg
from ingest import COLUMNS, read_batches, read_chunk, validate, write_source
from model import features, generate
from pipeline import DSN, detector, run
from psycopg.conninfo import make_conninfo


class TestCustoms(unittest.TestCase):
    def test_seed_and_injection(self):
        def sample(rate):
            return generate(1000, np.random.default_rng(12), rate)

        pd.testing.assert_frame_equal(sample(0.1), sample(0.1))
        clean, mixed = sample(0), sample(0.1)
        self.assertGreater(mixed.injected.sum(), 50)
        self.assertFalse(clean.injected.any())
        np.testing.assert_equal(
            features(clean)[~mixed.injected], features(mixed)[~mixed.injected]
        )

    def test_injection_factors_match_generated_changes(self):
        clean = generate(2000, np.random.default_rng(15), 0)
        mixed = generate(2000, np.random.default_rng(15), 0.2)
        for kind, column in [
            ("Undervaluation", "usd"),
            ("Overvaluation", "usd"),
            ("Inflated freight", "freight"),
        ]:
            affected = mixed.anomaly_type == kind
            self.assertTrue(affected.any())
            factor = mixed.loc[affected, "injection_factor"]
            original = clean.loc[affected, column]
            expected = (
                original / factor if kind == "Undervaluation" else original * factor
            )
            np.testing.assert_allclose(mixed.loc[affected, column], expected, atol=0.05)
        np.testing.assert_array_equal(mixed.injected, mixed.anomaly_type != "Routine")

    def test_breakdown_matches_held_out_totals(self):
        detail = pd.DataFrame(detector.evaluate(breakdown=True))
        for model in detector.evaluate():
            rows = detail[detail.model == model["model"]]
            totals = rows[rows.magnitude == "All factors"]
            self.assertEqual(totals.detected.sum(), model["tp"])
            self.assertEqual(totals.missed.sum(), model["fn"])
            by_factor = (
                rows[rows.magnitude != "All factors"]
                .groupby("anomaly_type")[["detected", "injected"]]
                .sum()
            )
            pd.testing.assert_frame_equal(
                by_factor,
                totals.set_index("anomaly_type")[["detected", "injected"]].sort_index(),
            )

    def test_evaluation(self):
        for row in detector.evaluate():
            self.assertEqual(
                sum(row[k] for k in ("tn", "fp", "fn", "tp")), row["test_size"]
            )
            self.assertGreater(row["roc_auc"], 0.5)

    def test_api_and_storage(self):
        def get(route):
            with urlopen("http://localhost:8000/" + route) as response:
                return json.load(response)

        k = get("overview")["summary"]
        self.assertGreater(k["declarations"], 0)
        rows = get("risk?port=0&limit=5")
        for row in rows:
            self.assertAlmostEqual(row["unit_price"], row["usd"] / row["kg"])
            self.assertGreater(row["reference_price"], 0)
            self.assertAlmostEqual(row["expected_freight"], 160 + 0.247 * row["kg"])
        self.assertTrue(all(r["port"] == "Tanger Med" and r["flagged"] for r in rows))
        self.assertEqual(
            [r["risk"] for r in rows], sorted((r["risk"] for r in rows), reverse=True)
        )

    def test_atomic_batch_replacement(self):
        schema = "test_" + uuid4().hex
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(
                psycopg.sql.SQL("CREATE SCHEMA {}").format(
                    psycopg.sql.Identifier(schema)
                )
            )
            try:
                scoped = make_conninfo(DSN, options=f"-c search_path={schema}")
                with patch("pipeline.DSN", scoped):
                    metrics = run(17, 19, batch=6)
                    self.assertGreater(metrics["rows_per_s"], 0)
                    self.assertAlmostEqual(
                        metrics["storage_s"],
                        metrics["serialization_s"] + metrics["copy_s"],
                    )
                    self.assertGreater(metrics["commit_s"], 0)
                    with (
                        patch(
                            "pipeline.features",
                            side_effect=[
                                features(generate(6, np.random.default_rng(1))),
                                ValueError("failed batch"),
                            ],
                        ),
                        self.assertRaisesRegex(ValueError, "failed batch"),
                    ):
                        run(12, 20, batch=6)
                with psycopg.connect(scoped) as conn:
                    rows = conn.execute(
                        "SELECT count(*), count(risk), count(baseline), max(id), count(anomaly_type),count(injection_factor),count(baseline_flagged) FROM declarations"
                    ).fetchone()
                self.assertEqual(rows, (17, 17, 17, 17, 17, 17, 17))
            finally:
                admin.execute(
                    psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(
                        psycopg.sql.Identifier(schema)
                    )
                )

    def test_csv_source_matches_generated_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/source.csv"
            index = write_source(path, 57, 42, 0.1, chunk=20)
            whole, rejected = validate(next(read_batches(path, 1000)))
            self.assertEqual(sum(rejected.values()), 0)
            self.assertEqual(whole.id.tolist(), list(range(1, 58)))
            parts = [
                read_chunk(path, a, b)
                for a, b in zip(index["offsets"], index["offsets"][1:])
            ]
            pd.testing.assert_frame_equal(pd.concat(parts, ignore_index=True), whole)
            direct = generate(20, np.random.default_rng([42, 1]), 0.1, 20)
            pd.testing.assert_frame_equal(parts[1], direct[COLUMNS])

    def test_validation_rejects_bad_rows(self):
        good = "1,0,0,0,0,10,50,170\n"
        text = "id,day,product,origin,port,kg,usd,freight\n" + good + (
            "1,0,0,0,0,10,50,170\n"  # duplicate identifier
            "2,0,9,0,0,10,50,170\n"  # unknown commodity
            "3,0,0,0,0,-1,50,170\n"  # negative weight
            "4,0,0,0,0,abc,50,170\n"  # not numeric
            "5,0,0,0,0,10,,170\n"  # missing value
        )
        frame, rejected = validate(pd.read_csv(StringIO(text)))
        self.assertEqual(frame.id.tolist(), [1])
        self.assertEqual(
            rejected,
            {
                "missing_or_not_numeric": 2,
                "not_positive": 1,
                "unknown_code": 1,
                "duplicate_id": 1,
            },
        )
        with self.assertRaisesRegex(ValueError, "Missing columns: freight"):
            validate(frame.drop(columns="freight"))

    def test_ingest_endpoint(self):
        class Upload:
            def __init__(self, body):
                self.body = body

            async def stream(self):
                for start in range(0, len(self.body), 500):
                    yield self.body[start : start + 500]

        def send(body):
            return asyncio.run(api.ingest(Upload(body), batch=7))

        schema = "test_" + uuid4().hex
        name = psycopg.sql.Identifier(schema)
        with psycopg.connect(DSN, autocommit=True) as admin, tempfile.TemporaryDirectory() as folder:
            admin.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(name))
            try:
                scoped = make_conninfo(DSN, options=f"-c search_path={schema}")
                write_source(folder + "/source.csv", 30, 5, chunk=10)
                body = Path(folder + "/source.csv").read_bytes()
                with patch("pipeline.DSN", scoped):
                    self.assertEqual(send(body)["rows"], 30)
                    for invalid in (b"id,day\n1,2\n", b""):
                        with self.assertRaises(api.HTTPException) as raised:
                            send(invalid)
                        self.assertEqual(raised.exception.status_code, 422)
                    with patch("api.MAX_UPLOAD", 600):
                        with self.assertRaises(api.HTTPException) as raised:
                            send(body)
                        self.assertEqual(raised.exception.status_code, 413)
                with psycopg.connect(scoped) as conn:
                    self.assertEqual(
                        conn.execute("SELECT count(*) FROM declarations").fetchone(), (30,)
                    )
            finally:
                admin.execute(psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(name))

    def test_csv_replaces_table_atomically(self):
        schema = "test_" + uuid4().hex
        name = psycopg.sql.Identifier(schema)
        with psycopg.connect(DSN, autocommit=True) as admin, tempfile.TemporaryDirectory() as folder:
            admin.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(name))
            try:
                scoped = make_conninfo(DSN, options=f"-c search_path={schema}")
                good, bad = folder + "/good.csv", folder + "/bad.csv"
                write_source(good, 30, 5, chunk=10)
                lines = Path(good).read_text().splitlines()
                # The repeated identifier arrives in a later batch, so the primary key rejects it.
                Path(bad).write_text("\n".join(lines[:12] + [lines[1]]) + "\n")
                with patch("pipeline.DSN", scoped):
                    metrics = run(None, None, batch=7, source=good)
                    self.assertEqual((metrics["rows"], metrics["source"]), (30, "csv"))
                    with self.assertRaises(psycopg.errors.UniqueViolation):
                        run(None, None, batch=7, source=bad)
                with psycopg.connect(scoped) as conn:
                    self.assertEqual(
                        conn.execute(
                            "SELECT count(*),count(risk),count(baseline_flagged) FROM declarations"
                        ).fetchone(),
                        (30, 30, 30),
                    )
            finally:
                admin.execute(psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(name))
