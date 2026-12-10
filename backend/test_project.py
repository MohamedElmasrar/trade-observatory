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
