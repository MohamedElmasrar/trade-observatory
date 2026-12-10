import json
import unittest
from unittest.mock import patch
from urllib.request import urlopen
from uuid import uuid4

import numpy as np
import pandas as pd
import psycopg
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
                        "SELECT count(*), count(risk), count(baseline), max(id) FROM declarations"
                    ).fetchone()
                self.assertEqual(rows, (17, 17, 17, 17))
            finally:
                admin.execute(
                    psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(
                        psycopg.sql.Identifier(schema)
                    )
                )
