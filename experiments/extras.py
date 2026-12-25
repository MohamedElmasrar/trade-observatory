"""API load, recovery after a stopped worker, dashboard queries and deployment timings.

Usage: extras.py {api,recovery,queries,deploy} --out DIR [--smoke]
The application runs in its own Compose project (trade-phase3).
"""

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from run import HERE, LAYOUT, ROOT, Bench, Sampler, cool, disturbance, keep_awake, make, sh, template, temperature, wait_until_undisturbed

PROJECT = "trade-phase3"
API = "http://127.0.0.1:8000"
API_CPUS = LAYOUT["workers"][:2]
LOAD_CPUS = [12, 13, 14, 15]


def log(out, name, row):
    with (out / name).open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(name, {k: row[k] for k in list(row)[:6]}, flush=True)


def compose(*args):
    return sh("docker", "compose", "-p", PROJECT, *args, cwd=ROOT)


def container(service):
    return compose("ps", "-q", service)


def cgroup(service):
    return Path("/sys/fs/cgroup/system.slice") / f"docker-{sh('docker','inspect','-f','{{.Id}}',container(service))}.scope"


def join(cpus):
    return ",".join(map(str, cpus))


def guard(out, name, smoke):
    if not smoke:
        wait_until_undisturbed(lambda row: log(out, name, row))


def log_checked(out, name, row, smoke):
    """Log a row, marked as excluded if a heavy program appeared meanwhile. Returns True if the row is usable."""
    cause = None if smoke else disturbance()
    if cause:
        row.update(status="excluded", reason=cause)
    log(out, name, row)
    return cause is None


def pin_application():
    compose("up", "-d", "--wait")
    compose("stop", "dashboard")
    sh("docker", "update", "--cpus", "2", "--cpuset-cpus", join(API_CPUS), "--memory", "2g", "--memory-swap", "2g", container("backend"))
    sh("docker", "update", "--cpuset-cpus", join(LAYOUT["database"]), container("database"))
    with urlopen(Request(f"{API}/pipeline?size=10000&seed=42", method="POST")) as r:
        r.read()


def load(users, seconds):
    result = subprocess.run(
        ["docker", "run", "--rm", "-i", "--cpuset-cpus", join(LOAD_CPUS), "--network", f"{PROJECT}_default",
         "-e", f"USERS={users}", "-e", f"DURATION={seconds}s", "-e", "TARGET=http://backend:8000",
         "grafana/k6", "run", "--quiet", "-"],
        stdin=open(HERE / "load.js"), capture_output=True, text=True,
    )
    return json.loads(result.stdout[result.stdout.index("{"):])


def api(out, smoke):
    os.sched_setaffinity(0, [14, 15])
    pin_application()
    seconds, warm, repetitions = (3, 1, 1) if smoke else (30, 5, 5)
    for rep in range(1, repetitions + 1):
        levels = [1, 10, 50, 100]
        random.Random(500 + rep).shuffle(levels)
        for users in levels:  # an excluded level is appended and measured again
            guard(out, "api.jsonl", smoke)
            row = dict(rep=rep, users=users, at=time.strftime("%F %T"), cooldown_s=cool(), temp_before_c=temperature())
            try:
                load(users, warm)
                sampler = Sampler([cgroup("backend")], cgroup("database"))
                sampler.start()
                row.update(status="ok", seconds=seconds, metrics=load(users, seconds))
                sampler.done.set()
                sampler.join()
                # Leave out the start and end of the load generator's container.
                rows = [r for r in sampler.rows if sampler.rows[0]["t"] + 2 < r["t"] < sampler.rows[-1]["t"] - 1] or sampler.rows
                a, b = rows[0], rows[-1]
                span = b["t"] - a["t"]
                row.update(backend_cpu_pct=(b["w_cpu_us"] - a["w_cpu_us"]) / span / 1e4, database_cpu_pct=(b["db_cpu_us"] - a["db_cpu_us"]) / span / 1e4,
                           backend_peak_mib=max(r["w_mem"] for r in rows) / 2**20, temp_after_c=temperature())
            except Exception as error:
                row.update(status="failed", reason=f"{type(error).__name__}: {error}")
            if not log_checked(out, "api.jsonl", row, smoke):
                levels.append(users)


def recovery(out, smoke):
    """Kill one of four workers at 40% progress, with no replacement."""
    os.sched_setaffinity(0, LAYOUT["coordinator"])
    bench = Bench(out)
    template(bench)
    rows, repetitions = (250_000, 1) if smoke else (2_000_000, 10)

    def disturb(bench, run, parts):
        import psycopg

        extra = dict(workers_stopped=1)

        def kill():
            with psycopg.connect(bench.conn.info.dsn, password="local-bench", autocommit=True) as conn:
                while conn.execute("SELECT count(worker) FROM bench_chunks WHERE run=%s", (run,)).fetchone()[0] < 0.4 * parts:
                    time.sleep(0.001)
                extra["kill_sent_at"] = time.time()
                sh("docker", "kill", "trade-bench-w1")
                extra["kill_returned_at"] = time.time()

        threading.Thread(target=kill, daemon=True).start()
        return extra

    todo = list(range(1, repetitions + 1))
    for rep in todo:
        guard(out, "recovery.jsonl", smoke)
        env = make("X3_4x1cpu_1proc")
        env.options = ["--trace"]
        bench.conn.execute("DELETE FROM bench_workers")
        row = dict(rep=rep, at=time.strftime("%F %T"))
        try:
            env.start()
            bench.ready(env)
            bench.measure(env, 25_000, "csv")
            row.update(temp_before_c=temperature(), cooldown_s=cool(), **bench.measure(env, rows, "csv", disturb))
            run = row["run"]
            sent = row["kill_sent_at"]
            # The killed worker printed each claim. The chunk it claimed but never committed is the one it held.
            claims = [json.loads(line) for line in sh("docker", "logs", "trade-bench-w1").splitlines() if line.startswith('["claim"')]
            claims = {part: at for _, r, part, at in claims if r == run}
            owner = dict(bench.conn.execute("SELECT part,worker FROM bench_chunks WHERE run=%s", (run,)).fetchall())
            held = [part for part in claims if owner[part] != "c1p"]
            untraced = [part for part, worker in owner.items() if worker == "c1p" and part not in claims]
            again = bench.conn.execute(
                "SELECT part,worker,claimed_at,done_at FROM bench_metrics WHERE run=%s AND part=ANY(%s)", (run, held)).fetchall()
            complete = row["stored"]["rows"] == rows == row["stored"]["distinct_ids"]
            consistent = len(held) <= 1 and len(again) == len(held) and not untraced and all(claims[p] < c for p, _, c, _ in again)
            row.update(
                status="ok" if complete and consistent else "failed",
                lost_rows=rows - row["stored"]["distinct_ids"], duplicate_rows=row["stored"]["rows"] - row["stored"]["distinct_ids"],
                chunks_by_stopped_worker=sum(w == "c1p" for w in owner.values()), untraced_chunks=untraced,
                held_chunks=[dict(part=p, first_claimed_at=claims[p], first_owner="c1p") for p in held],
                reclaimed_chunks=[dict(part=p, worker=w, claimed_at=c, done_at=d) for p, w, c, d in again],
                kill_command_s=row["kill_returned_at"] - sent,
                # Both intervals start when docker kill is called, so they include its latency.
                reclaim_delay_s=again[0][2] - sent if again else None, recovery_s=again[0][3] - sent if again else None,
                note=None if held else "the worker held no chunk when it was killed, so there is no recovery time",
            )
            for key in ("worker_cgroup", "worker_major_faults_cgroup"):
                row[key] = "not valid: one container was removed during the run"
        except Exception as error:
            row.update(status="failed", reason=f"{type(error).__name__}: {error}")
        finally:
            env.stop()
        if not log_checked(out, "recovery.jsonl", row, smoke):
            todo.append(rep)


def queries(out, smoke):
    """Time the API's own query functions inside the backend container."""
    pin_application()
    code = """
import json,sys,time
import api
out={}
for name,f in [('overview',api.overview),('risk_all_ports',lambda: api.risk(None,True,200)),('risk_one_port',lambda: api.risk(0,True,200))]:
    f(); t=[]
    for _ in range(int(sys.argv[1])):
        s=time.perf_counter(); f(); t.append(time.perf_counter()-s)
    out[name]=t
print(json.dumps(out))
"""
    sizes = [10_000, 100_000, 500_000]
    for size in sizes:
        guard(out, "queries.jsonl", smoke)
        with urlopen(Request(f"{API}/pipeline?size={size}&seed=42", method="POST"), timeout=300) as r:
            r.read()
        text = compose("exec", "-T", "backend", "python", "-c", code, "3" if smoke else "50")
        if not log_checked(out, "queries.jsonl", dict(rows=size, seconds=json.loads(text), status="ok"), smoke):
            sizes.append(size)
    with urlopen(Request(f"{API}/pipeline?size=10000&seed=42", method="POST")) as r:
        r.read()


def deploy(out, smoke):
    for rep in range(1, 2 if smoke else 4):
        images = [("backend", "backend"), ("dashboard", "dashboard")]
        for image, folder in images:
            guard(out, "deploy.jsonl", smoke)
            tag, start = f"trade-bench-build:{image}", time.perf_counter()
            sh("docker", "build", "--no-cache", "-q", "-t", tag, ROOT / folder)
            row = dict(kind="build", image=image, rep=rep, seconds=time.perf_counter() - start,
                                          bytes=int(sh("docker", "image", "inspect", "-f", "{{.Size}}", tag)), status="ok")
            if not log_checked(out, "deploy.jsonl", row, smoke):
                images.append((image, folder))
    pin_application()
    todo = list(range(1, 3 if smoke else 11))
    for rep in todo:
        guard(out, "deploy.jsonl", smoke)
        compose("stop", "backend")
        start = time.perf_counter()
        sh("docker", "start", container_id := sh("docker", "ps", "-aq", "-f", f"name={PROJECT}-backend"))
        while True:
            try:
                urlopen(f"{API}/health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.01)
        row = dict(kind="backend_start_to_first_healthy_response", rep=rep, seconds=time.perf_counter() - start, container=container_id, status="ok")
        if not log_checked(out, "deploy.jsonl", row, smoke):
            todo.append(rep)
    todo = list(range(1, 2 if smoke else 6))
    for rep in todo:
        guard(out, "deploy.jsonl", smoke)
        compose("down")
        start = time.perf_counter()
        compose("up", "-d", "--wait")
        row = dict(kind="stack_up_until_healthy", rep=rep, seconds=time.perf_counter() - start, status="ok")
        if not log_checked(out, "deploy.jsonl", row, smoke):
            todo.append(rep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["api", "recovery", "queries", "deploy"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    keep_awake()
    a.out.mkdir(parents=True, exist_ok=True)
    globals()[a.action](a.out, a.smoke)
