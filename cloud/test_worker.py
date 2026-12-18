"""Run against a disposable PostgreSQL schema using the cloud worker dependencies."""

import concurrent.futures
import unittest
from uuid import uuid4

import psycopg
from cloud_worker import DDL, DSN, FLEET, MODEL_ID, prepare, process, table
from psycopg import sql
from psycopg.conninfo import make_conninfo


class ChunkDeliveryTest(unittest.TestCase):
    def test_parallel_redelivery_matches_serial_execution(self):
        schema = "worker_test_" + uuid4().hex
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            dsn = make_conninfo(DSN, options=f"-c search_path={schema}")
            try:
                with psycopg.connect(dsn, autocommit=True) as conn:
                    conn.execute(DDL)
                    checksums = []
                    for parallel in [False, True]:
                        run = uuid4()
                        with conn.transaction():
                            prepare(conn, run, 57, 20, 42, 0.05, FLEET)
                        process(conn, run, 0)
                        self.assertEqual(
                            conn.execute(
                                sql.SQL("SELECT count(*) FROM {}").format(table(run))
                            ).fetchone()[0],
                            0,
                        )
                        conn.execute(
                            "UPDATE experiment_chunks SET released=true WHERE run=%s",
                            (run,),
                        )
                        if parallel:

                            def deliver(part):
                                with psycopg.connect(dsn, autocommit=True) as worker:
                                    process(worker, run, part)

                            with concurrent.futures.ThreadPoolExecutor(4) as workers:
                                list(workers.map(deliver, [2, 1, 2, 0, 1, 0]))
                        else:
                            for part in range(3):
                                process(conn, run, part)
                        self.assertEqual(
                            conn.execute(
                                sql.SQL(
                                    "SELECT count(*),min(id),max(id) FROM {}"
                                ).format(table(run))
                            ).fetchone(),
                            (57, 1, 57),
                        )
                        checksums.append(
                            conn.execute(
                                "SELECT digest,model FROM experiment_chunks WHERE run=%s ORDER BY part",
                                (run,),
                            ).fetchall()
                        )
                    self.assertEqual(checksums[0], checksums[1])
                    self.assertTrue(all(model == MODEL_ID for _, model in checksums[0]))
            finally:
                admin.execute(
                    sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
                )


if __name__ == "__main__":
    unittest.main()
