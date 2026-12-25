"""Interleaved local benchmarks: equal resources, native/Docker/KVM, weak scaling, CSV source.

Usage: run.py {setup,guest,update-guest} | run --out DIR --reps 1-10 [--smoke]
Every attempted run is appended to runs.jsonl, including warm-ups and failures.
"""

import argparse
import gzip
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = HERE / ".work"
RUNTIME = WORK / "runtime"
HOST, PORT = "192.168.77.1", 55432
GUEST = "192.168.77.2"
PASSWORD = "local-bench"
NETWORK, DB, IMAGE = "trade-bench", "trade-bench-db", "trade-bench-worker"
SOURCE = WORK / "source.csv"
CHUNK = 2500

# One hardware thread per physical core for workers. CPUs 2k and 2k+1 share core k on this host.
LAYOUT = dict(
    workers=[0, 2, 4, 6], worker_siblings_left_free=[1, 3, 5, 7],
    database=[8, 9, 10, 11], coordinator=[12, 13],
    # Only KVM uses these: the QEMU main loop and vhost-net do disk and network I/O outside the two vCPUs.
    qemu_emulator_threads=[14, 15],
)
HEAVY = {"brave", "chrome", "firefox", "firefox-bin", "chromium"}
VOLUMES = [10_000, 50_000, 100_000, 500_000]
CONFIGS = {
    # name: (kind, containers, processes per container, cpus per container, GiB per container)
    "X1_1x4cpu_1proc": ("docker", 1, 1, 4, 4),
    "X2_1x4cpu_4proc": ("docker", 1, 4, 4, 4),
    "X3_4x1cpu_1proc": ("docker", 4, 1, 1, 1),
    "native_2cpu": ("native", 1, 1, 2, 4),
    "docker_2cpu": ("docker", 1, 1, 2, 4),
    "kvm_2cpu": ("kvm", 1, 1, 2, 4),
    "W1": ("docker", 1, 1, 1, 1),
    "W2": ("docker", 2, 1, 1, 1),
    "W4": ("docker", 4, 1, 1, 1),
}
BLOCKS = (
    [("E1", c, [(v, "csv") for v in [*VOLUMES, 2_000_000]]) for c in list(CONFIGS)[:3]]
    + [("E2", c, [(v, "csv") for v in VOLUMES]) for c in list(CONFIGS)[3:6]]
    + [("E3", f"W{n}", [(500_000 * n, "csv")]) for n in (1, 2, 4)]
    + [("E4", "W1", [(v, s) for v in VOLUMES for s in ("csv", "generate")])]
)
DDL = """
CREATE UNLOGGED TABLE IF NOT EXISTS bench_workers(env text, name text, info jsonb, worker_clock float8, db_clock timestamptz);
CREATE TABLE IF NOT EXISTS bench_runs(run int PRIMARY KEY, env text, source text, released bool DEFAULT false, collect bool DEFAULT false);
CREATE TABLE IF NOT EXISTS bench_chunks(run int, part int, first_byte bigint, last_byte bigint, n int, row_offset int, seed int, rate float8, worker text, PRIMARY KEY(run,part));
CREATE TABLE IF NOT EXISTS bench_metrics(run int, part int, worker text, n int, payload_bytes int, claimed_at float8, done_at float8, compute_cpu_s float8,
 claim_s float8, read_s float8, validate_s float8, features_s float8, iforest_s float8, zscore_s float8, serialize_s float8, copy_s float8, mark_s float8, commit_s float8);
CREATE TABLE IF NOT EXISTS bench_usage(run int, worker text, chunks int, active_s float8, user_s float8, system_s float8, voluntary_cs float8, involuntary_cs float8, major_faults float8, minor_faults float8, max_rss_mib float8);
"""


def sh(*args, **kw):
    return subprocess.run([str(a) for a in args], check=True, text=True, capture_output=True, **kw).stdout.strip()


def quiet(*args):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True)


def read(path, default=None):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def on_mains():
    return read("/sys/class/power_supply/ACAD/online") == "1"


def disturbance():
    """Reason why a measurement would not be valid now, or None."""
    if not on_mains():
        return "laptop on battery"
    if any(read(p) in HEAVY for p in Path("/proc").glob("[0-9]*/comm")):
        return "a browser was running"
    if sh("powerprofilesctl", "get") != "performance":
        return "power profile is not performance"


RESETS = []


def wait_until_undisturbed(log, limit=1800):
    """Stop on battery. Wait for a browser to be closed, for at most `limit` seconds. Restore a changed power profile."""
    begun = time.monotonic()
    while cause := disturbance():
        profile = cause.startswith("power profile")
        if profile and len(RESETS) < 3:
            RESETS.append(time.strftime("%F %T"))
            log(dict(status="note", reason=f"{cause}; set again", at=RESETS[-1]))
            sh("powerprofilesctl", "set", "performance")
        elif profile or cause == "laptop on battery" or time.monotonic() - begun > limit:
            log(dict(status="stopped", reason=cause, at=time.strftime("%F %T")))
            sys.exit(f"Stopped: {cause}")
        time.sleep(3)
    if time.monotonic() - begun >= 3:
        time.sleep(15)  # let the system settle


def temperature():
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        if read(h / "name") == "k10temp":
            return int(read(h / "temp1_input")) / 1000


def frequencies(cpus):
    return [int(read(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq", 0)) / 1000 for c in cpus]


def ssh(*command, check=True):
    args = ["ssh", "-i", WORK / "key", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=2", f"bench@{GUEST}", *command]
    result = quiet(*args)
    if check and result.returncode:
        raise RuntimeError(f"ssh {command}: {result.stderr}")
    return result.stdout.strip() if result.returncode == 0 else None


def cgroup_of(pid):
    return Path("/sys/fs/cgroup") / read(f"/proc/{pid}/cgroup").split("::")[1].lstrip("/")


# ---------------------------------------------------------------- environments


class Docker:
    def __init__(self, name, containers, procs, cpus, gib):
        self.name, self.expected = name, containers * procs
        self.shape = (containers, procs, cpus, gib)
        self.ids, self.options = [], []

    def start(self):
        containers, procs, cpus, gib = self.shape
        for i in range(containers):
            cpuset = LAYOUT["workers"][i * cpus : (i + 1) * cpus]
            self.ids.append(sh(
                "docker", "run", "-d", "--name", f"trade-bench-w{i}", "--network", NETWORK,
                "--cpuset-cpus", ",".join(map(str, cpuset)), "--cpus", cpus,
                "--memory", f"{gib}g", "--memory-swap", f"{gib}g",
                "-e", f"DATABASE_URL=postgresql://postgres:{PASSWORD}@{DB}/customs",
                "-v", f"{SOURCE}:/data/source.csv:ro", IMAGE,
                "--env", self.name, "--source", "/data/source.csv", "--name", f"c{i}p", "--procs", procs, *self.options,
            ))
        self.cgroups = [Path(f"/sys/fs/cgroup/system.slice/docker-{i}.scope") for i in self.ids]

    def stop(self):
        for i in self.ids:
            quiet("docker", "rm", "-f", i)
        self.ids = []

    def describe(self):
        return dict(db_path=f"Docker bridge {NETWORK}: veth to container port 5432, no address translation")


class Native:
    def __init__(self, name, *_, cpus, gib):
        self.name, self.expected, self.cpus, self.gib = name, 1, cpus, gib

    def start(self):
        lib = WORK / "rootfs"
        python = RUNTIME / "python/bin/python3.12"
        env = dict(
            os.environ, PYTHONHOME=str(RUNTIME / "python"), PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=f"{RUNTIME/'site'}:{RUNTIME/'backend'}", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
            DATABASE_URL=f"postgresql://postgres:{PASSWORD}@{HOST}:{PORT}/customs",
        )
        # The Ubuntu 24.04 C library is loaded explicitly, so all three environments share one userland.
        self.log = open(WORK / "native.log", "a")
        self.process = subprocess.Popen(
            ["systemd-run", "--user", "--scope", "--quiet", "--collect",
             "-p", f"CPUQuota={self.cpus*100}%", "-p", f"MemoryMax={self.gib}G", "-p", "MemorySwapMax=0",
             "taskset", "-c", ",".join(map(str, LAYOUT["workers"][: self.cpus])),
             str(lib / "ld-linux-x86-64.so.2"), "--library-path", str(lib), "--argv0", str(python), str(python),
             str(RUNTIME / "experiments/worker.py"), "--env", self.name, "--source", str(SOURCE), "--name", "n0"],
            env=env, stdout=self.log, stderr=self.log,
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            group = cgroup_of(self.process.pid)
            if group.name.startswith("run-"):
                break
            time.sleep(0.02)
        self.cgroups = [group]

    def stop(self):
        self.process.terminate()
        self.process.wait(20)
        self.log.close()

    def describe(self):
        return dict(db_path=f"host process to {HOST}:{PORT}, kernel DNAT to the database container through the bridge")


class Kvm:
    def __init__(self, name, *_, cpus, gib):
        self.name, self.expected, self.cpus, self.gib = name, 1, cpus, gib
        self.vhost = os.access("/dev/vhost-net", os.R_OK | os.W_OK)

    def qmp(self, command):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(5)
            s.connect(str(WORK / "qmp.sock"))
            f = s.makefile("rw")
            f.readline()
            for c in ("qmp_capabilities", command):
                f.write(json.dumps({"execute": c}) + "\n")
                f.flush()
                while "return" not in (reply := json.loads(f.readline())):
                    pass
        return reply["return"]

    def start(self, seed=False):
        (WORK / "qmp.sock").unlink(missing_ok=True)
        emulator = ",".join(map(str, LAYOUT["qemu_emulator_threads"]))
        self.log = open(WORK / "qemu.log", "a")
        self.process = subprocess.Popen(
            ["systemd-run", "--user", "--scope", "--quiet", "--collect", "taskset", "-c", emulator,
             "qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host",
             "-smp", f"{self.cpus},sockets=1,cores={self.cpus},threads=1", "-m", f"{self.gib}G",
             "-drive", f"file={WORK/'guest.qcow2'},if=virtio,cache=none,aio=native",
             *(["-drive", f"file={WORK/'seed.iso'},if=virtio,format=raw,readonly=on"] if seed else []),
             "-netdev", f"tap,id=n0,ifname=tap0,script=no,downscript=no,vhost={'on' if self.vhost else 'off'}",
             "-device", "virtio-net-pci,netdev=n0,mac=52:54:00:77:00:02",
             "-qmp", f"unix:{WORK/'qmp.sock'},server=on,wait=off",
             "-display", "none", "-serial", f"file:{WORK/'console.log'}"],
            stdout=self.log, stderr=self.log,
        )
        deadline = time.monotonic() + 15
        while True:
            try:
                threads = self.qmp("query-cpus-fast")
                break
            except (OSError, ValueError):
                if time.monotonic() > deadline or self.process.poll() is not None:
                    raise RuntimeError("QEMU did not start, see qemu.log")
                time.sleep(0.05)
        self.pinning = {}
        for cpu in threads:
            target = LAYOUT["workers"][cpu["cpu-index"]]
            os.sched_setaffinity(cpu["thread-id"], {target})
            self.pinning[f"vcpu{cpu['cpu-index']}"] = target
        self.vcpus = {c["thread-id"] for c in threads}
        self.cgroups = [cgroup_of(self.process.pid)]

    def check_pinning(self):
        pid = self.process.pid
        out = {}
        for tid in map(int, os.listdir(f"/proc/{pid}/task")):
            name = read(f"/proc/{pid}/task/{tid}/comm")
            out[f"{name}/{tid}"] = sorted(os.sched_getaffinity(tid))
        return out

    def thread_cpu(self):
        """CPU seconds used by vCPU threads and by the other QEMU threads."""
        tick, pid, split = os.sysconf("SC_CLK_TCK"), self.process.pid, [0.0, 0.0]
        for tid in map(int, os.listdir(f"/proc/{pid}/task")):
            stat = read(f"/proc/{pid}/task/{tid}/stat")
            if stat:
                fields = stat.rsplit(")", 1)[1].split()
                split[tid not in self.vcpus] += (int(fields[11]) + int(fields[12])) / tick
        return split

    def stop(self):
        try:
            self.qmp("system_powerdown")
            self.process.wait(40)
        except (OSError, subprocess.TimeoutExpired):
            self.process.terminate()
            self.process.wait(20)
        self.log.close()

    def describe(self):
        return dict(
            db_path=f"guest virtio-net to tap0 ({'vhost-net' if self.vhost else 'QEMU userspace networking'}), "
            f"then {HOST}:{PORT}, kernel DNAT to the database container through the bridge",
            extra_io_cpus=LAYOUT["qemu_emulator_threads"], pinning=self.pinning, threads=self.check_pinning(),
        )


def make(name):
    kind, containers, procs, cpus, gib = CONFIGS[name]
    if kind == "docker":
        return Docker(name, containers, procs, cpus, gib)
    return (Native if kind == "native" else Kvm)(name, cpus=cpus, gib=gib)


# ------------------------------------------------------------------- telemetry


def cpu_stat(group):
    return {k: int(v) for k, v in (line.split() for line in read(group / "cpu.stat", "").splitlines())}


def memory_stat(group):
    wanted = {"anon", "file", "pgmajfault"}
    pairs = (line.split() for line in read(group / "memory.stat", "").splitlines())
    return {k: int(v) for k, v in pairs if k in wanted}


def disk():
    """Whole-host counters of the NVMe drive."""
    for line in read("/proc/diskstats").splitlines():
        f = line.split()
        if re.fullmatch(r"nvme\d+n\d+", f[2]):
            keys = ["reads", "_", "read_sectors", "read_ms", "writes", "_", "write_sectors", "write_ms"]
            return {k: int(v) for k, v in zip(keys, f[3:11]) if k != "_"}


def container_io(container):
    data = json.loads(sh("curl", "-fsS", "--unix-socket", "/var/run/docker.sock",
                         f"http://localhost/containers/{container}/stats?stream=false&one-shot=true"))
    io = {"read": 0, "write": 0}
    for entry in data["blkio_stats"]["io_service_bytes_recursive"] or []:
        io[entry["op"].lower()] = io.get(entry["op"].lower(), 0) + entry["value"]
    net = data.get("networks", {}).values()
    return dict(block_read=io["read"], block_write=io["write"],
                net_received=sum(n["rx_bytes"] for n in net), net_sent=sum(n["tx_bytes"] for n in net))


class Sampler(threading.Thread):
    """Samples worker and database cgroups every 100 ms, frequency and temperature every 500 ms."""

    def __init__(self, groups, database):
        super().__init__(daemon=True)
        self.groups, self.database, self.rows, self.done = groups, database, [], threading.Event()

    def run(self):
        tick = 0
        while True:
            row = dict(t=time.perf_counter())
            for prefix, groups in (("w", self.groups), ("db", [self.database])):
                stats = [cpu_stat(g) for g in groups]
                row[f"{prefix}_cpu_us"] = sum(s.get("usage_usec", 0) for s in stats)
                row[f"{prefix}_mem"] = sum(int(read(g / "memory.current", 0)) for g in groups)
                row[f"{prefix}_anon"] = sum(memory_stat(g).get("anon", 0) for g in groups)
            if tick % 5 == 0:
                row["mhz"] = frequencies(LAYOUT["workers"])
                row["temp_c"] = temperature()
            self.rows.append(row)
            tick += 1
            if self.done.wait(0.1):
                return


# ----------------------------------------------------------------------- setup


def build_runtime():
    """Copy one Python build, its packages and the code. All environments use these files."""
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME)
    python = Path(sh("uv", "python", "find", "3.12.13")).resolve().parents[1]
    shutil.copytree(python, RUNTIME / "python", symlinks=True)
    sh("uv", "pip", "install", "--quiet", "--python", RUNTIME / "python/bin/python3.12",
       "--target", RUNTIME / "site", "-r", ROOT / "cloud/requirements.lock")
    shutil.copytree(ROOT / "backend", RUNTIME / "backend", ignore=shutil.ignore_patterns("__pycache__"))
    (RUNTIME / "experiments").mkdir()
    shutil.copy(HERE / "worker.py", RUNTIME / "experiments")
    lib = WORK / "rootfs"
    if not lib.exists():
        cid = sh("docker", "create", "ubuntu:24.04")
        sh("docker", "cp", "-L", f"{cid}:/usr/lib/x86_64-linux-gnu", lib)
        quiet("docker", "rm", cid)


def build_guest():
    """Provision the official Ubuntu 24.04 cloud image over tap0. The guest never needs the internet."""
    key = WORK / "key"
    if not key.exists():
        sh("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "bench", "-f", key)
    (WORK / "user-data").write_text(f"""#cloud-config
hostname: trade-bench
users:
  - name: bench
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys: ["{read(str(key) + '.pub')}"]
package_update: false
""")
    (WORK / "meta-data").write_text("instance-id: trade-bench\nlocal-hostname: trade-bench\n")
    (WORK / "network").write_text(f"""version: 2
ethernets:
  n0:
    match: {{macaddress: "52:54:00:77:00:02"}}
    addresses: [{GUEST}/24]
    routes: [{{to: default, via: {HOST}}}]
""")
    sh("cloud-localds", "-N", WORK / "network", WORK / "seed.iso", WORK / "user-data", WORK / "meta-data")
    (WORK / "guest.qcow2").unlink(missing_ok=True)
    sh("qemu-img", "create", "-q", "-f", "qcow2", "-b", WORK / "noble.img", "-F", "qcow2", WORK / "guest.qcow2", "12G")
    vm = make("kvm_2cpu")
    vm.start(seed=True)
    try:
        deadline = time.monotonic() + 120
        while ssh("cloud-init status --wait >/dev/null 2>&1; echo up", check=False) != "up":
            if time.monotonic() > deadline:
                raise TimeoutError("The guest did not accept SSH")
            time.sleep(1)
        update_guest(first=True)
    finally:
        vm.stop()


def refresh_guest():
    """Copy the current runtime into the existing guest."""
    vm = make("kvm_2cpu")
    vm.start()
    try:
        deadline = time.monotonic() + 60
        while ssh("echo up", check=False) != "up":
            if time.monotonic() > deadline:
                raise TimeoutError("The guest did not accept SSH")
            time.sleep(0.5)
        ssh("sudo systemctl stop worker", check=False)
        update_guest()
    finally:
        vm.stop()


def keep_awake():
    """Restart this command under systemd-inhibit so the laptop cannot sleep during a run."""
    if not os.environ.get("BENCH_AWAKE"):
        os.environ["BENCH_AWAKE"] = "1"
        os.execvp("systemd-inhibit", ["systemd-inhibit", "--what=sleep:idle:handle-lid-switch", "--why=benchmark", sys.executable, *sys.argv])


def update_guest(first=False):
    files = WORK / "guest-files.tar"
    sh("tar", "cf", files, "-C", RUNTIME.parent, "--transform", "s,^runtime,tb,", "runtime")
    unit = f"""[Unit]
After=network-online.target
Wants=network-online.target
[Service]
Environment=PYTHONPATH=/opt/tb/site:/opt/tb/backend OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
Environment=DATABASE_URL=postgresql://postgres:{PASSWORD}@{HOST}:{PORT}/customs
ExecStartPre=/bin/sh -c 'cat /opt/source.csv > /dev/null'
ExecStart=/opt/tb/python/bin/python3.12 /opt/tb/experiments/worker.py --env kvm_2cpu --source /opt/source.csv --name v0
Restart=no
[Install]
WantedBy=multi-user.target
"""
    (WORK / "worker.service").write_text(unit)
    options = ["-i", WORK / "key", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]
    # The guest only needs the rows of its largest volume.
    index = json.loads(Path(f"{SOURCE}.index.json").read_text())
    with open(SOURCE, "rb") as full, open(WORK / "guest-source.csv", "wb") as part:
        part.write(full.read(index["offsets"][max(VOLUMES) // CHUNK]))
    sh("scp", *options, files, WORK / "guest-source.csv", WORK / "worker.service", f"bench@{GUEST}:/tmp/")
    ssh("sudo sh -c 'rm -rf /opt/tb; tar xf /tmp/guest-files.tar -C /opt; mv /tmp/guest-source.csv /opt/source.csv;"
        " mv /tmp/worker.service /etc/systemd/system/; chown root: /etc/systemd/system/worker.service; rm /tmp/guest-files.tar;"
        " systemctl daemon-reload; systemctl enable worker'")
    if first:
        ssh("sudo systemctl mask --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades snapd.service snapd.socket"
            " snapd.seeded.service motd-news.timer fwupd-refresh.timer man-db.timer; sudo touch /etc/cloud/cloud-init.disabled")
    ssh("sync")


def start_database():
    if quiet("docker", "network", "inspect", NETWORK).returncode:
        quiet("docker", "network", "create", NETWORK)
    if quiet("docker", "inspect", DB).returncode:
        sh("docker", "run", "-d", "--name", DB, "--network", NETWORK,
           "--cpuset-cpus", ",".join(map(str, LAYOUT["database"])), "--shm-size", "256m",
           "-p", f"{HOST}:{PORT}:5432", "-e", "POSTGRES_DB=customs", "-e", f"POSTGRES_PASSWORD={PASSWORD}",
           "-v", "trade-bench-data:/var/lib/postgresql/data", "postgres:17-alpine")
    else:
        sh("docker", "start", DB)
    deadline = time.monotonic() + 40
    while quiet("docker", "exec", DB, "pg_isready", "-h", "127.0.0.1", "-U", "postgres", "-d", "customs").returncode:
        if time.monotonic() > deadline:
            raise TimeoutError("PostgreSQL did not start")
        time.sleep(0.3)


def setup():
    WORK.mkdir(exist_ok=True)
    build_runtime()
    environ = dict(os.environ, PYTHONPATH=f"{RUNTIME/'site'}:{RUNTIME/'backend'}")
    if not SOURCE.exists():
        subprocess.run([RUNTIME / "python/bin/python3.12", "-c",
                        f"from ingest import write_source; write_source({str(SOURCE)!r}, 2_000_000, 2026, 0.04, {CHUNK})"],
                       env=environ, check=True)
    (WORK / "Dockerfile.dockerignore").write_text("**\n!runtime\n")
    shutil.copy(HERE / "Dockerfile", WORK / "Dockerfile")
    sh("docker", "build", "-q", "-t", IMAGE, "-f", WORK / "Dockerfile", WORK)
    start_database()


# ------------------------------------------------------------------- one run


class Bench:
    def __init__(self, out):
        import psycopg

        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.conn = psycopg.connect(f"postgresql://postgres:{PASSWORD}@{HOST}:{PORT}/customs", autocommit=True)
        self.conn.execute(DDL)
        self.database = Path("/sys/fs/cgroup/system.slice") / f"docker-{sh('docker','inspect','-f','{{.Id}}',DB)}.scope"
        self.index = json.loads(Path(f"{SOURCE}.index.json").read_text())
        self.next = self.conn.execute("SELECT coalesce(max(run),0)+1 FROM bench_runs").fetchone()[0]

    def log(self, name, row):
        with (self.out / name).open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def table(self, name, header, rows):
        path = self.out / f"{name}.csv.gz"
        new = not path.exists()
        with gzip.open(path, "at") as f:
            if new:
                f.write(",".join(header) + "\n")
            for row in rows:
                f.write(",".join("" if v is None else str(v) for v in row) + "\n")

    def ready(self, env, timeout=90):
        deadline = time.monotonic() + timeout
        while True:
            rows = self.conn.execute(
                "SELECT name,info,worker_clock-extract(epoch FROM db_clock)::float8 FROM bench_workers WHERE env=%s", (env.name,)
            ).fetchall()
            if len(rows) == env.expected:
                self.offsets = {n: o for n, _, o in rows}
                return [dict(name=n, clock_offset_s=o, **i) for n, i, o in rows]
            if time.monotonic() > deadline:
                raise TimeoutError(f"{env.name}: {len(rows)}/{env.expected} workers ready")
            time.sleep(0.02)

    def db_counters(self):
        c = self.conn
        keys = "xact_commit tup_inserted blks_hit blks_read deadlocks temp_bytes".split()
        out = dict(zip(keys, c.execute(f"SELECT {','.join(keys)} FROM pg_stat_database WHERE datname='customs'").fetchone()))
        out["checkpoints"] = c.execute("SELECT num_timed+num_requested FROM pg_stat_checkpointer").fetchone()[0]
        return out

    def measure(self, env, rows, source, disturb=None):
        """Execute one workload and return its measurements."""
        c, run = self.conn, self.next
        self.next += 1
        parts, off = -(-rows // CHUNK), self.index["offsets"]
        c.execute(f"CREATE TABLE bench_rows_{run} (LIKE bench_template INCLUDING ALL)")
        c.execute("INSERT INTO bench_runs(run,env,source) VALUES (%s,%s,%s)", (run, env.name, source))
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO bench_chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL)",
                [(run, p, off[p], off[p + 1], min(CHUNK, rows - p * CHUNK), p * CHUNK, self.index["seed"], self.index["rate"])
                 for p in range(parts)],
            )
        c.execute("ANALYZE bench_chunks")
        c.execute("CHECKPOINT")
        c.execute("SELECT pg_stat_force_next_flush()")
        load = os.getloadavg()[0]
        counters = self.db_counters()
        io, drive = container_io(DB), disk()
        before = [cpu_stat(g) for g in env.cgroups]
        faults = [memory_stat(g).get("pgmajfault", 0) for g in env.cgroups]
        threads = env.thread_cpu() if isinstance(env, Kvm) else None
        lsn = c.execute("SELECT pg_current_wal_lsn()").fetchone()[0]
        sampler = Sampler(env.cgroups, self.database)
        sampler.start()
        time.sleep(0.15)
        extra = {}
        if disturb:
            extra = disturb(self, run, parts)
        released = time.time()
        start = time.perf_counter()
        c.execute("UPDATE bench_runs SET released=true WHERE run=%s", (run,))
        timeout = start + max(60, rows / 5000)
        while c.execute("SELECT 1 FROM bench_chunks WHERE run=%s AND worker IS NULL LIMIT 1", (run,)).fetchone():
            if time.perf_counter() > timeout:
                raise TimeoutError(f"Run {run} exceeded its limit")
            time.sleep(0.005)
        end = time.perf_counter()
        after = [cpu_stat(g) for g in env.cgroups]
        lsn2, wal = c.execute("SELECT pg_current_wal_lsn(), pg_wal_lsn_diff(pg_current_wal_lsn(), %s)", (lsn,)).fetchone()
        threads2 = env.thread_cpu() if threads else None
        sampler.done.set()
        sampler.join()
        io2, drive2 = container_io(DB), disk()
        active = c.execute("SELECT count(*) FROM pg_stat_activity WHERE datname='customs'").fetchone()[0]
        c.execute("UPDATE bench_runs SET collect=true WHERE run=%s", (run,))
        expected = env.expected - extra.get("workers_stopped", 0)
        deadline = time.monotonic() + 30
        while c.execute("SELECT count(*) FROM bench_usage WHERE run=%s", (run,)).fetchone()[0] < expected:
            if time.monotonic() > deadline:
                raise TimeoutError("Workers did not report their measurements")
            time.sleep(0.01)
        time.sleep(0.05)
        counters2 = self.db_counters()
        stored = c.execute(
            f"SELECT count(*), count(DISTINCT id), sum(hashfloat8(risk)::bigint), sum(hashfloat8(usd)::bigint),"
            f" pg_table_size('bench_rows_{run}'), pg_indexes_size('bench_rows_{run}') FROM bench_rows_{run}"
        ).fetchone()
        chunk_rows = c.execute("SELECT * FROM bench_metrics WHERE run=%s ORDER BY part", (run,)).fetchall()
        header = [d.name for d in c.execute("SELECT * FROM bench_metrics LIMIT 0").description]
        self.table("chunks", header, chunk_rows)
        usage = c.execute("SELECT * FROM bench_usage WHERE run=%s ORDER BY worker", (run,))
        usage_rows = [dict(zip([d.name for d in usage.description], r)) for r in usage.fetchall()]
        diff = lambda a, b: {k: b[k] - a[k] for k in a}  # noqa: E731
        cgroup = {}
        for a, b in zip(before, after):
            for k in ("usage_usec", "user_usec", "system_usec", "nr_periods", "nr_throttled", "throttled_usec"):
                cgroup[k] = cgroup.get(k, 0) + b.get(k, 0) - a.get(k, 0)
        self.table("samples", ["run", "t_s", "w_cpu_us", "w_mem", "w_anon", "db_cpu_us", "db_mem", "db_anon", *(f"mhz_cpu{c}" for c in LAYOUT["workers"]), "temp_c"],
                   [[run, r["t"] - start, r["w_cpu_us"], r["w_mem"], r["w_anon"], r["db_cpu_us"], r["db_mem"], r["db_anon"],
                     *r.get("mhz", [None] * len(LAYOUT["workers"])), r.get("temp_c")] for r in sampler.rows])
        # Guest clocks drift, so chunk times are shifted by the offset measured against PostgreSQL's host clock.
        first = min((r[6] - self.offsets.get(r[2], 0) - released for r in chunk_rows), default=None)
        result = dict(
            run=run, rows=rows, source=source, chunks=parts, total_s=end - start, released_at=released, time_to_first_chunk_s=first,
            wal_bytes=int(wal), db=diff(counters, counters2), db_io=diff(io, io2), host_disk=diff(drive, drive2),
            connections=active, load_before=load, clock_offsets=self.offsets, worker_cgroup=cgroup, worker_usage=usage_rows,
            worker_major_faults_cgroup=sum(memory_stat(g).get("pgmajfault", 0) for g in env.cgroups) - sum(faults),
            oom_kills=sum(int((re.search(r"oom_kill (\d+)", read(g / "memory.events", "")) or [0, 0])[1]) for g in env.cgroups),
            swap_bytes=sum(int(read(g / "memory.swap.current", 0)) for g in env.cgroups),
            qemu_cpu_s=dict(zip(("vcpu_threads", "other_threads"), (b - a for a, b in zip(threads, threads2)))) if threads else None,
            stored=dict(zip(("rows", "distinct_ids", "risk_hash", "usd_hash", "table_bytes", "index_bytes"), map(int, stored))),
            source_bytes=off[parts] - off[0], **extra,
        )
        c.execute(f"DROP TABLE bench_rows_{run}")
        problems = []
        if result["stored"]["rows"] != rows or result["stored"]["distinct_ids"] != rows:
            problems.append(f"stored {result['stored']['rows']} rows, expected {rows}")
        result["problems"] = problems
        return result


def template(bench):
    from psycopg import sql

    sys.path.insert(0, str(ROOT / "backend"))
    text = (ROOT / "backend/pipeline.py").read_text()
    schema = re.search(r'SCHEMA = """(.*?)"""', text, re.S).group(1)
    bench.conn.execute("DROP TABLE IF EXISTS bench_template")
    bench.conn.execute(sql.SQL("CREATE TABLE bench_template " + schema))
    bench.conn.execute("ALTER TABLE bench_template ADD anomaly_type text, ADD injection_factor float8, ADD baseline_flagged boolean")


def cool(limit=65, patience=20):
    start = time.monotonic()
    time.sleep(0.5)
    while temperature() > limit and time.monotonic() - start < patience:
        time.sleep(0.5)
    return time.monotonic() - start


def environment():
    return dict(
        cpu=next(l.split(":")[1].strip() for l in read("/proc/cpuinfo").splitlines() if l.startswith("model name")),
        host_kernel=os.uname().release, os=re.search('PRETTY_NAME="(.*)"', read("/etc/os-release"))[1],
        memory_kib=int(re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo"))[1]), layout=LAYOUT,
        siblings={c: read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") for c in range(os.cpu_count())},
        docker=sh("docker", "version", "-f", "{{.Server.Version}}"), qemu=sh("qemu-system-x86_64", "--version").splitlines()[0],
        postgres=sh("docker", "exec", DB, "postgres", "--version"), worker_image=sh("docker", "inspect", "-f", "{{.Id}}", IMAGE),
        power_profile=sh("powerprofilesctl", "get"), platform_profile=read("/sys/firmware/acpi/platform_profile"),
        governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        epp=read("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
        transparent_hugepage=read("/sys/kernel/mm/transparent_hugepage/enabled"),
        git=sh("git", "-C", ROOT, "rev-parse", "HEAD"), dirty=bool(sh("git", "-C", ROOT, "status", "--porcelain")),
        configs=CONFIGS, chunk=CHUNK, started=time.strftime("%F %T"),
    )


def previous(out):
    """Blocks finished by an earlier call with the same folder, and the number of attempts at every block."""
    attempts, results = {}, {}
    for line in (read(out / "runs.jsonl") or "").splitlines():
        r = json.loads(line)
        key = (r["rep"], r["experiment"], r["config"])
        if r["status"] not in ("stopped", "note"):
            attempts[key] = max(attempts.get(key, 0), r["attempt"])
            results.setdefault((key, r["attempt"]), []).append(r["status"])
    size = {(e, c): len(w) + 1 for e, c, w in BLOCKS}
    done = {k for (k, _), statuses in results.items() if "excluded" not in statuses and len(statuses) == size[k[1:]]}
    return done, attempts


def run_block(bench, smoke, base, work):
    """Run one configuration. Returns True if a heavy program disturbed it, so that it must be repeated."""
    if not smoke:
        wait_until_undisturbed(lambda row: bench.log("runs.jsonl", dict(base, **row)))
    base["at"] = time.strftime("%F %T")
    env, disturbed = make(base["config"]), False
    bench.conn.execute("DELETE FROM bench_workers")
    try:
        begun = time.perf_counter()
        env.start()
        info = bench.ready(env)
        startup = time.perf_counter() - begun
        bench.log("starts.jsonl", dict(base, startup_s=startup, workers=info, environment=env.describe()))
        for number, (rows, source) in enumerate([(25_000, "csv"), *work]):
            waited = cool()
            row = dict(base, status="warmup" if number == 0 else "ok", temp_before_c=temperature(), cooldown_s=waited)
            try:
                row.update(bench.measure(env, rows, source))
                if row["problems"]:
                    row["status"], row["reason"] = "failed", "; ".join(row["problems"])
            except Exception as error:
                row.update(status="failed", rows=rows, source=source, reason=f"{type(error).__name__}: {error}")
            if not smoke and (cause := disturbance()):
                disturbed = True
                row["status"], row["reason"] = "excluded", f"{cause}; the whole block is repeated"
            row["temp_after_c"] = temperature()
            bench.log("runs.jsonl", row)
            print(base["rep"], base["experiment"], base["config"], rows, source, row["status"], round(row.get("total_s", -1), 3), row.get("reason", ""), flush=True)
            if disturbed or (row["status"] == "failed" and "TimeoutError" in row.get("reason", "")):
                break
    except Exception as error:
        bench.log("runs.jsonl", dict(base, status="failed", reason=f"start: {type(error).__name__}: {error}"))
        print(base["rep"], base["experiment"], base["config"], "START FAILED", error, flush=True)
    finally:
        env.stop()
    return disturbed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "guest", "update-guest", "run"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reps", default="1-10")
    parser.add_argument("--smoke", action="store_true", help="tiny functional check, allowed on battery")
    parser.add_argument("--configs", nargs="*")
    args = parser.parse_args()
    if args.action == "setup":
        return setup()
    if args.action == "guest":
        return build_guest()
    if args.action == "update-guest":
        return refresh_guest()
    keep_awake()
    os.sched_setaffinity(0, LAYOUT["coordinator"])
    bench = Bench(args.out)
    template(bench)
    first, last = map(int, args.reps.split("-"))
    done, attempts = previous(args.out)
    bench.log("environments.jsonl", environment())
    for rep in range(first, last + 1):
        order = random.Random(20261224 + rep)
        blocks = [(e, c, list(w)) for e, c, w in BLOCKS if not args.configs or c in args.configs]
        order.shuffle(blocks)
        for experiment, config, work in blocks:
            if args.smoke:
                work = work[:1]
            order.shuffle(work)  # drawn before skipping, so a resumed repetition keeps its order
            attempt = attempts.get((rep, experiment, config), 0) + 1
            if (rep, experiment, config) in done:
                continue
            while run_block(bench, args.smoke, dict(rep=rep, experiment=experiment, config=config, attempt=attempt), work):
                attempt += 1


if __name__ == "__main__":
    main()
