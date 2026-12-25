"""Write values.csv and every results table in tables/ from one specification.

Nothing here reads a result file. Each V(...) call registers one number of the report
(key, description, unit, source file, field, filter) and returns the LaTeX \\val{key}.
fill_values.py computes the numbers later.
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL, MODELS, TESTS = "results/local-20261225/", "results/local-20261224/models/", "results/local-20261224/tests/"
AWS, SUSTAINED = "results/aws-20261221-stockholm/", "results/aws-20261221-sustained/"
RUNS, CHUNKS, SAMPLES = LOCAL + "runs.jsonl", LOCAL + "chunks.csv.gz", LOCAL + "samples.csv.gz"
values = {}


def V(key, description, unit, source, field, where=""):
    row = (description, unit, source, field, where)
    assert values.setdefault(key, row) == row, f"{key} has two definitions"
    return f"\\val{{{key}}}"


def pm(a, b):
    return f"{a}\\,$\\pm$\\,{b}"


def table(name, caption, spec, head, rows, note="", size="footnotesize", long=False):
    """rows: list of cell lists, or a string for a raw line such as \\midrule or a group heading."""
    body = "\n".join(r if isinstance(r, str) else " & ".join(map(str, r)) + r" \\" for r in rows)
    head = " & ".join(head) + r" \\"
    note = f"\\\\[3pt]\\parbox{{\\linewidth}}{{\\footnotesize\\textit{{Note.}} {note}}}" if note and not long else note
    if long:
        n = spec.count("l") + spec.count("r") + spec.count("c")
        text = (f"{{\\{size}\n\\begin{{longtable}}{{{spec}}}\n\\caption{{{caption}}}\\label{{tab:{name}}}\\\\\n\\toprule\n{head}\n\\midrule\n\\endfirsthead\n"
                f"\\multicolumn{{{n}}}{{l}}{{\\textit{{Table \\thetable, continued}}}}\\\\\n\\toprule\n{head}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n{body}\n\\end{{longtable}}\n"
                + (f"\\noindent\\textit{{Note.}} {note}\\par" if note else "") + "}\n")
    else:
        text = (f"\\begin{{table}}[htbp]\n\\centering\\{size}\n\\caption{{{caption}}}\\label{{tab:{name}}}\n\\begin{{adjustbox}}{{max width=\\textwidth}}\n"
                f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{adjustbox}}{note}\n\\end{{table}}\n")
    (HERE / "tables" / f"{name}.tex").write_text(text)


def group(text, columns):
    return f"\\multicolumn{{{columns}}}{{l}}{{\\textit{{{text}}}}} \\\\"


# ------------------------------------------------------------ local infrastructure

CONF = dict(x1=("X1", "E1", "X1_1x4cpu_1proc"), x2=("X2", "E1", "X2_1x4cpu_4proc"), x3=("X3", "E1", "X3_4x1cpu_1proc"),
            native=("Native", "E2", "native_2cpu"), docker=("Docker", "E2", "docker_2cpu"), kvm=("KVM", "E2", "kvm_2cpu"),
            w1=("W1", "E3", "W1"), w2=("W2", "E3", "W2"), w4=("W4", "E3", "W4"))
VOL = {"10k": 10_000, "50k": 50_000, "100k": 100_000, "500k": 500_000, "2m": 2_000_000}
VTEX = {"10k": "10\\,000", "50k": "50\\,000", "100k": "100\\,000", "500k": "500\\,000", "1m": "1\\,000\\,000", "2m": "2\\,000\\,000", "8m": "8\\,000\\,000"}
WROWS = dict(w1="500k", w2="1m", w4="2m")


def at(c, volume, source="csv"):
    rows = {"1m": 1_000_000}.get(volume) or VOL[volume]
    return f"status=ok; experiment={CONF[c][1]}; config={CONF[c][2]}; rows={rows}; source={source}"


def local(c, volume, name, unit, field, stat, text, src=RUNS):
    return V(f"{c}.{volume}.{name}.{stat.replace('_', '-')}", f"{CONF[c][0]}, {VTEX[volume].replace(chr(92) + ',', ' ')} rows: {text} ({stat})", unit, src, f"{stat}({field})", at(c, volume))


def total(c, v):
    return pm(*(local(c, v, "total", "s", "total_s", s, "completion time") for s in ("mean", "sd")))


def rate(c, v):
    return local(c, v, "throughput", "rows/s", "throughput", "mean", "throughput")


def versus(key, text, unit, stat, field, a, b, src=RUNS):
    return V(f"{key}.{stat.replace('_', '-')}", f"{text} ({stat})", unit, src, f"{stat}({field})", f"{a} vs {b}")


rows = []
for v in VOL:
    rows.append([VTEX[v], *(total(c, v) for c in ("x1", "x2", "x3")), *(rate(c, v) for c in ("x1", "x2", "x3"))])
table("e1-time", "E1. Completion time and throughput by data volume, with the same 4 vCPU and 4 GiB in total (10 repetitions)", "r rrr rrr",
      ["Rows", "X1 time (s)", "X2 time (s)", "X3 time (s)", "X1 (rows/s)", "X2 (rows/s)", "X3 (rows/s)"], rows,
      "Times are mean $\\pm$ sample standard deviation. Throughput is the mean over repetitions of rows divided by completion time.")

rows = []
for v in list(VOL)[:4]:
    rows.append([VTEX[v], *(total(c, v) for c in ("native", "docker", "kvm")), *(rate(c, v) for c in ("native", "docker", "kvm"))])
table("e2-time", "E2. Completion time and throughput by data volume for the three deployment types, with 2 vCPU and 4 GiB each (10 repetitions)", "r rrr rrr",
      ["Rows", "Native time (s)", "Docker time (s)", "KVM time (s)", "Native (rows/s)", "Docker (rows/s)", "KVM (rows/s)"], rows)

PHASES = [("ingestion", "ingestion"), ("processing", "processing"), ("inference", "inference"), ("database", "database")]


def phase(c, v, p, stat="mean"):
    return local(c, v, p, "s", f"{p}_s", stat, f"{p} time summed over chunks", CHUNKS)


rows = []
for family, volumes in ((("x1", "x2", "x3"), VOL), (("native", "docker", "kvm"), list(VOL)[:4])):
    for c in family:
        rows += [[CONF[c][0] if i == 0 else "", VTEX[v], *(pm(phase(c, v, p), phase(c, v, p, "sd")) for p, _ in PHASES)] for i, v in enumerate(volumes)]
        rows.append("\\addlinespace")
table("phases", "Ingestion, processing, inference and database time by volume and configuration (worker-seconds, mean $\\pm$ standard deviation of 10 repetitions)", "l r rrrr",
      ["Config.", "Rows", "Ingestion (s)", "Processing (s)", "Inference (s)", "Database (s)"], rows[:-1],
      "Each value sums the stage over all chunks of a run. With several workers the sum is worker-seconds, not elapsed time. "
      "Ingestion = read + validate; processing = features + serialize; inference = Isolation Forest + z-score; database = claim + copy + mark + commit.")

STAGES = [("claim", "Claim a chunk"), ("read", "Read and parse CSV"), ("validate", "Validate"), ("features", "Compute features"), ("iforest", "Isolation Forest"),
          ("zscore", "Robust z-score"), ("serialize", "Serialize"), ("copy", "COPY to PostgreSQL"), ("mark", "Mark chunk done"), ("commit", "Commit")]
rows = []
for key, label in STAGES:
    cells = []
    for c in ("native", "docker", "kvm"):
        cells += [local(c, "500k", "stage-" + key, "ms", f"{key}_ms_per_chunk", "mean", f"{label}, mean per chunk", CHUNKS),
                  local(c, "500k", "share-" + key, "%", f"{key}_share_pct", "mean", f"{label}, share of the ten stages", CHUNKS)]
    rows.append([label, *cells])
for key, label in (("features", "Compute features"), ("serialize", "Serialize")):  # used in the text of E1
    local("x1", "500k", "stage-" + key, "ms", f"{key}_ms_per_chunk", "mean", f"{label}, mean per chunk", CHUNKS)
table("stages", "E2. Duration of the ten stages per 2\\,500-row chunk at 500\\,000 rows", "l rr rr rr",
      ["Stage", "Native (ms)", "(\\%)", "Docker (ms)", "(\\%)", "KVM (ms)", "(\\%)"], rows)

rows = []
for c in CONF:
    v = WROWS.get(c, "500k")
    if c in ("native", "w1"):
        rows.append("\\addlinespace")
    rows.append([CONF[c][0], VTEX[v], rate(c, v),
                 local(c, v, "thr-vcpu", "rows/s", "throughput_per_vcpu", "mean", "throughput per vCPU"),
                 local(c, v, "thr-worker", "rows/s", "throughput_per_worker", "mean", "throughput per worker process"),
                 local(c, v, "thr-gib", "rows/s", "throughput_per_gib", "mean", "throughput per GiB of memory limit"),
                 *(local(c, v, f"chunk-{q}", "ms", f"chunk_ms_{q}", "mean", f"chunk latency {q}", CHUNKS) for q in ("p50", "p95", "p99")),
                 local(c, v, "first-chunk", "ms", "first_chunk_ms", "mean", "time to first finished chunk")])
table("throughput", "Throughput and chunk latency percentiles by configuration", "l r rrrr rrr r",
      ["Config.", "Rows", "\\makecell[r]{Throughput\\\\(rows/s)}", "\\makecell[r]{per vCPU\\\\(rows/s)}", "\\makecell[r]{per worker\\\\(rows/s)}", "\\makecell[r]{per GiB\\\\(rows/s)}",
       "p50 (ms)", "p95 (ms)", "p99 (ms)", "\\makecell[r]{First chunk\\\\(ms)}"], rows,
      "Chunk latency runs from the claim of a chunk to its commit. Percentiles are computed within each run and then averaged over 10 repetitions. "
      "W1, W2 and W4 process 500\\,000 rows per worker.")

# ---- scaling
SC = {}
rows = [group("Fixed volume, 4 vCPU: 1 process (X1) against 4 worker processes", 7)]
for c in ("x2", "x3"):
    for v in ("10k", "500k", "2m"):
        k, a, b = f"scale.{c}.{v}", at(c, v), at("x1", v)
        t = f"{CONF[c][0]} against X1 at {VOL[v]} rows"
        rows.append([f"{CONF[c][0]} / X1", VTEX[v], 4, versus(k, t, "x", "speedup", "total_s", a, b), versus(k, t, "%", "efficiency_pct", "total_s", a, b),
                     versus(k, t, "score", "karp_flatt", "total_s", a, b), "4"])
rows.append(group("Growing volume, 500\\,000 rows per worker (E3)", 7))
for c, v, n in (("w2", "1m", 2), ("w4", "2m", 4)):
    k, a, b = f"scale.{c}", at(c, v), at("w1", "500k")
    t = f"{CONF[c][0]} against W1, volume grows with the workers"
    rows.append([f"{CONF[c][0]} / W1", VTEX[v], n, versus(k, t, "x", "scaled_speedup", "total_s", a, b), versus(k, t, "%", "scaled_efficiency_pct", "total_s", a, b),
                 versus(k, t, "score", "scaled_karp_flatt", "total_s", a, b), f"{n}"])
rows.append(group("AWS, fixed volume, 1 to 4 instances", 7))


def aws(s, volume, rep=""):
    return f"rows={volume}" + rep


def awsfile(s):
    return f"{AWS}{s}/trials.csv"


AV = {"10k": 10_000, "50k": 50_000, "100k": 100_000, "500k": 500_000}
ALLTRIALS = AWS + "*/trials.csv"
for c, n in (("C2", 2), ("C3", 4)):
    for v in ("10k", "50k", "100k", "500k"):
        k, a, b = f"scale.aws.{c.lower()}.{v}", f"scenario={c}; rows={AV[v]}", f"scenario=C1; rows={AV[v]}"
        t = f"AWS {c} against C1 at {AV[v]} rows"
        rows.append([f"{c} / C1", VTEX[v], n, versus(k, t, "x", "speedup", "execution_s", a, b, ALLTRIALS), versus(k, t, "%", "efficiency_pct", "execution_s", a, b, ALLTRIALS),
                     versus(k, t, "score", "karp_flatt", "execution_s", a, b, ALLTRIALS), f"{n}"])
table("scaling", "Speedup, parallel efficiency and Karp--Flatt serial fraction", "l r c rrr r",
      ["Comparison", "Rows", "$p$", "Speedup", "Efficiency (\\%)", "Serial fraction", "Ideal speedup"], rows,
      "Speedup uses mean times. For E3 the speedup is scaled: $p\\,T_1/T_p$. X1 already runs its single process inside a 4-vCPU limit, so X2/X1 and X3/X1 measure the gain from using "
      "the allocated CPUs, not from adding CPUs. The AWS scenarios were run one after the other, not in random order.")
for v in AV:
    V(f"aws.amdahl.{v}", f"Serial fraction of the Amdahl fit over C1, C2 and C3 at {AV[v]} rows", "score", ALLTRIALS, "amdahl(execution_s)", f"scenario=C1|C2|C3; rows={AV[v]}")

# ---- resources
rows = []
for c in CONF:
    v = WROWS.get(c, "500k")
    if c in ("native", "w1"):
        rows.append("\\addlinespace")
    mem = "n/a" if c == "kvm" else local(c, v, "anon", "MiB", "worker_anon_peak_mib", "mean", "peak anonymous memory of the worker control groups", SAMPLES)
    rows.append([CONF[c][0], local(c, v, "cpu-mrow", "s", "cpu_s_per_mrow", "mean", "worker CPU-seconds per million rows"),
                 local(c, v, "cpu-util", "%", "cpu_util_pct", "mean", "worker CPU use as a share of the CPU limit"),
                 local(c, v, "db-cpu-mrow", "s", "db_cpu_s_per_mrow", "mean", "database CPU-seconds per million rows", SAMPLES),
                 local(c, v, "rss", "MiB", "max_rss_mib", "mean", "largest resident set of one worker process"), mem,
                 local(c, v, "vcs", "count", "voluntary_cs", "mean", "voluntary context switches"), local(c, v, "ics", "count", "involuntary_cs", "mean", "involuntary context switches")])
table("resources", "CPU and memory by configuration (means of 10 repetitions, volumes as in \\cref{tab:throughput})", "l rrr rr rr",
      ["Config.", "\\makecell[r]{Worker CPU\\\\(s/M rows)}", "\\makecell[r]{CPU use\\\\(\\% of limit)}", "\\makecell[r]{Database CPU\\\\(s/M rows)}", "\\makecell[r]{Peak RSS per\\\\process (MiB)}",
       "\\makecell[r]{Peak anon.\\\\memory (MiB)}", "\\makecell[r]{Vol. ctx\\\\switches}", "\\makecell[r]{Invol. ctx\\\\switches}"], rows,
      "KVM worker CPU is the CPU time of the control group of the QEMU process, so it includes the guest kernel and the I/O threads. Its control-group memory holds the complete guest and is not comparable; "
      "resident set size (RSS) is read inside the worker process and is comparable. Anon.: anonymous memory.")

rows = []
for label, name, unit, field, src in [
    ("Write-ahead log (MiB)", "wal", "MiB", "wal_mib", RUNS), ("Table size (MiB)", "table", "MiB", "table_mib", RUNS), ("Index size (MiB)", "index", "MiB", "index_mib", RUNS),
    ("Database network, received (MiB)", "net", "MiB", "db_net_received_mib", RUNS), ("Database block writes (MiB)", "blk", "MiB", "db_block_write_mib", RUNS),
    ("Host drive writes (MiB)", "hostw", "MiB", "host_write_mib", RUNS), ("Database round trip p50 (ms)", "rtt50", "ms", "roundtrip_p50_ms", LOCAL + "starts.jsonl"),
    ("Database round trip p99 (ms)", "rtt99", "ms", "roundtrip_p99_ms", LOCAL + "starts.jsonl"), ("Start until worker ready (s)", "start", "s", "startup_s", LOCAL + "starts.jsonl"),
    ("Loading of libraries and detector (s)", "load", "s", "training_s", LOCAL + "starts.jsonl")]:
    cells = []
    for c in ("native", "docker", "kvm"):
        if src.endswith("starts.jsonl"):
            cells.append(V(f"{c}.{name}", f"{CONF[c][0]}: {label}", unit, src, f"mean({field})", f"experiment=E2; config={CONF[c][2]}"))
        else:
            cells.append(local(c, "500k", name, unit, field, "mean", label, src))
    rows.append([label, *cells])
table("io", "E2. Storage, network and start-up measurements at 500\\,000 rows (means)", "l rrr", ["Measurement", "Native", "Docker", "KVM"], rows,
      "Host drive writes are counters of the whole drive, so they contain other processes. The round trip is the time of 200 \\texttt{SELECT 1} statements measured by each worker at start. \\emph{Start until worker ready} runs from the command that starts the environment to the moment when the coordinator, which checks every 20\\,ms, finds the worker registered in the database. \\emph{Loading of libraries and detector} is the part of it between the import of the project modules and the trained detector. Both are doubtful as a comparison with native execution: the native copy held compiled Python files of the packages and the Docker image did not, which probably lengthened the loading in Docker. The size of this effect was not recorded, and the files of the guest were not inspected.")

# ---- overhead
rows = []
for c in ("docker", "kvm"):
    for v in list(VOL)[:4]:
        k, a, b, t = f"over.{c}.{v}", at(c, v), at("native", v), f"{CONF[c][0]} against native at {VOL[v]} rows, completion time"
        rows.append([CONF[c][0], VTEX[v], *(versus(k, t, u, s, "total_s", a, b) for s, u in (("diff", "ds"), ("paired_pct", "%"), ("paired_pct_low", "%"), ("paired_pct_high", "%"), ("mwu_p", "p"), ("cliff", "score")))])
    rows.append("\\addlinespace")
table("overhead", "Overhead of Docker and KVM relative to native execution (completion time)", "l r rrrrrr",
      ["Config.", "Rows", "Difference (s)", "Overhead (\\%)", "95\\% CI low", "95\\% CI high", "$p$ (Mann--Whitney)", "Cliff's $\\delta$"], rows[:-1],
      "Overhead is the geometric mean of the ten ratios formed within each repetition, minus one. The confidence interval (CI) uses the $t$ distribution on the logarithms of these ratios.")

rows = []
for label, name, field, src in [("Completion time", "total", "total_s", RUNS), ("Computation (read to serialize)", "compute", "compute_s", CHUNKS), ("Database stages", "database", "database_s", CHUNKS),
                                ("Isolation Forest", "iforest", "iforest_s", CHUNKS), ("COPY", "copy", "copy_s", CHUNKS), ("Worker CPU", "cpu", "cpu_s", RUNS), ("Database CPU", "dbcpu", "db_cpu_s", SAMPLES)]:
    cells = []
    for c in ("docker", "kvm"):
        k, a, b = f"overpart.{c}.{name}", at(c, "500k"), at("native", "500k")
        t = f"{CONF[c][0]} against native at 500000 rows, {label.lower()}"
        cells += [versus(k, t, "%", "paired_pct", field, a, b, src), f"[{versus(k, t, '%', 'paired_pct_low', field, a, b, src)}, {versus(k, t, '%', 'paired_pct_high', field, a, b, src)}]"]
    rows.append([label, *cells])
table("overhead-parts", "Where the overhead arises: computation and database path at 500\\,000 rows", "l rr rr", ["Quantity", "Docker (\\%)", "95\\% CI", "KVM (\\%)", "95\\% CI"], rows,
      "The three deployments reach the database through different network paths (\\cref{tab:deployments}), so computation and database time are compared separately.")


def comparison(name, caption, pairs, field, src, unit_b="s", note="", test=True):
    rows = []
    for item in pairs:
        if isinstance(item, str):
            rows.append(group(item, 9))
            continue
        label, key, a, b, na, nb = item
        t = f"{na} against {nb}"
        cells = [versus(f"cmp.{key}", t, u, s, field, a, b, src) for s, u in (("mean_a", "s"), ("mean_b", "s"), ("diff", "ds"), ("pct", "%"), ("ratio", "x"))]
        lower = V(f"cmp.{key}.lower", f"{t}: which mean is lower", "text", src, f"lower({field}|{na}|{nb})", f"{a} vs {b}")
        tests = [versus(f"cmp.{key}", t, u, s, field, a, b, src) for s, u in (("mwu_p", "p"), ("cliff", "score"))] if test else ["n/a", "n/a"]
        rows.append([label, *cells, lower, *tests])
    table(name, caption, "l rr rrr l rr", ["Comparison (A / B)", "A (s)", "B (s)", "A$-$B (s)", "A$-$B (\\%)", "A/B", "Lower", "$p$", "$\\delta$"], rows, note)


comparison("pairs-local", "Pairwise comparison of the local configurations (completion time)", [
    "Same resources, 2\\,000\\,000 rows (E1)",
    *[(f"{x} / {y}", f"{x}-{y}-2m".lower(), at(x.lower(), "2m"), at(y.lower(), "2m"), x, y) for x, y in (("X2", "X1"), ("X3", "X1"), ("X3", "X2"))],
    "Deployment type, 500\\,000 rows (E2)",
    *[(f"{x} / {y}", f"{x}-{y}-500k".lower(), at(x.lower(), "500k"), at(y.lower(), "500k"), x, y) for x, y in (("Docker", "Native"), ("KVM", "Native"), ("KVM", "Docker"))],
], "total_s", RUNS, note="$n=10$ per configuration. $\\delta$: Cliff's delta, from $-1$ (every A below every B) to $+1$. The $p$-values are two-sided and not corrected for multiple comparisons.")

rows = []
for v in AV:
    a, b = at("w1", v).replace("E3", "E4"), at("w1", v, "generate").replace("E3", "E4")
    cells = []
    for s, f, n in ((a, "csv", "CSV file"), (b, "generate", "generation in memory")):
        cells.append(pm(*(V(f"e4.{f}.{v}.{st}", f"E4, W1, {AV[v]} rows from {n}: completion time ({st})", "s", RUNS, f"{st}(total_s)", s) for st in ("mean", "sd"))))
    k, t = f"e4.cmp.{v}", f"E4 at {AV[v]} rows, CSV against generation"
    rows.append([VTEX[v], *cells, *(versus(k, t, u, s, "total_s", a, b) for s, u in (("diff", "ds"), ("paired_pct", "%"), ("mwu_p", "p"), ("cliff", "score")))])
table("source", "E4. Reading declarations from a CSV file against generating them in memory (one worker, 1 vCPU)", "r rr rrrr",
      ["Rows", "CSV (s)", "Generated (s)", "Difference (s)", "Difference (\\%)", "$p$", "$\\delta$"], rows,
      "The AWS workers generate their rows in memory, so this experiment shows how much of a file-based run they do not contain.")

rows = []
STATS = ["mean", "median", "sd", "min", "max", "iqr", "cv", "ci_low", "ci_high"]
for c in CONF:
    vols = [WROWS[c]] if c in WROWS else (VOL if c[0] == "x" else list(VOL)[:4])
    for v in vols:
        rows.append([CONF[c][0], VTEX[v], *(local(c, v, "total", "%" if s == "cv" else "s", "total_s", s, "completion time") for s in STATS)])
table("distributions", "Distribution of the completion time for every local configuration and volume (seconds, $n=10$)", "l r rrrrrrrrr",
      ["Config.", "Rows", "Mean", "Median", "SD", "Min", "Max", "IQR", "CV (\\%)", "CI low", "CI high"], rows, "SD: sample standard deviation. IQR: interquartile range. CV: coefficient of variation. CI: 95\\% confidence interval of the mean ($t$ distribution).", long=True, size="scriptsize")

# ---- recovery, API, queries, deployment
REC = LOCAL + "recovery.jsonl"
F = [("total_s", "s", "Completion time (s)"), ("kill_command_s", "s", "Kill command duration (s)"), ("reclaim_delay_s", "s", "Reclaim delay (s)"), ("recovery_s", "s", "Recovery time (s)"),
     ("held", "count", "Chunks held"), ("chunks_by_stopped_worker", "count", "Chunks by stopped worker"), ("lost_rows", "count", "Lost rows"), ("duplicate_rows", "count", "Duplicate rows")]
rows = [[f"Run {i}", *(V(f"rec.{i}.{f.replace('_', '-')}", f"Recovery run {i}: {h}", u, REC, f"first({f})", f"status=ok; rep={i}") for f, u, h in F)] for i in range(1, 6)]
rows.append("\\midrule")
rows.append(["Mean", *(V(f"rec.mean.{f.replace('_', '-')}", f"Recovery, mean of 5 runs: {h}", u, REC, f"mean({f})", "status=ok") for f, u, h in F)])
rows.append(["Maximum", *(V(f"rec.max.{f.replace('_', '-')}", f"Recovery, maximum of 5 runs: {h}", u, REC, f"max({f})", "status=ok") for f, u, h in F)])
table("recovery", "E6. Recovery after one of four workers is killed at 40\\% progress (configuration X3, 2\\,000\\,000 rows, no replacement worker)", "l rrrr rrrr",
      ["Run", *("\\makecell[r]{" + h.replace(" (s)", "\\\\(s)").replace("Chunks by stopped worker", "Chunks by\\\\stopped worker").replace("Chunks held", "Chunks\\\\held").replace("Lost rows", "Lost\\\\rows").replace("Duplicate rows", "Duplicate\\\\rows") + "}" for _, _, h in F)],
      rows, "Reclaim delay and recovery time both start when \\texttt{docker kill} is called. They end when another worker claims the held chunk and when it commits that chunk. The kill command returns later than that. The kill was sent when 40\\% of all 800 chunks were done; the table counts only the chunks completed by the stopped worker.")

API = LOCAL + "api.jsonl"
rows = []
for n in (1, 10, 50, 100):
    w = f"status=ok; users={n}"
    f = lambda name, unit, field, text, stat="mean": V(f"api.{n}.{name}", f"API with {n} virtual users: {text}", unit, API, f"{stat}({field})", w)  # noqa: E731
    rows.append([n, pm(f("rps", "rps", "requests_per_s", "requests per second"), f("rps-sd", "rps", "requests_per_s", "requests per second, SD", "sd")),
                 *(f(q, "ms", f"all.{q}", f"latency {q}") for q in ("p50", "p90", "p95", "p99")), f("max", "ms", "all.max", "largest latency", "max"),
                 f("err", "%", "error_pct", "failed requests"), f("cpu", "%", "backend_cpu_pct", "backend CPU, 100 = one core"), f("dbcpu", "%", "database_cpu_pct", "database CPU, 100 = one core"),
                 f("mem", "MiB", "backend_peak_mib", "backend peak memory")])
table("api", "E5. API throughput and latency under closed-loop load (30\\,s per level, 5 repetitions, 10\\,000 stored declarations)", "r r rrrrr r rrr",
      ["Users", "Requests/s", "p50 (ms)", "p90 (ms)", "p95 (ms)", "p99 (ms)", "Max (ms)", "Errors (\\%)", "\\makecell[r]{Backend\\\\CPU (\\%)}", "\\makecell[r]{Database\\\\CPU (\\%)}", "\\makecell[r]{Backend\\\\memory (MiB)}"], rows,
      "Percentiles are computed by k6 within each run and averaged over runs; Max is the largest value of all runs. CPU: 100\\% is one full core.")
rows = []
for n in (1, 10, 50, 100):
    rows.append([n, *(V(f"api.{n}.{r}.{q}", f"API with {n} virtual users, route /{r}: latency {q}", "ms", API, f"mean({r}.{q})", f"status=ok; users={n}") for r in ("health", "overview", "risk") for q in ("p50", "p95", "p99"))])
table("api-routes", "E5. Latency by route (milliseconds)", "r rrr rrr rrr", ["Users", "\\makecell[r]{health\\\\p50}", "p95", "p99", "\\makecell[r]{overview\\\\p50}", "p95", "p99", "\\makecell[r]{risk\\\\p50}", "p95", "p99"], rows)

rows = []
for q, label in (("overview", "Overview (3 aggregations)"), ("risk_all_ports", "Review queue, all ports"), ("risk_one_port", "Review queue, one port")):
    rows.append([label, *(V(f"query.{q.replace('_', '-')}.{v}.{s}", f"{label} with {n} stored rows: {s} of 50 calls", "ms", LOCAL + "queries.jsonl", f"{s}(ms)", f"status=ok; query={q}; rows={n}")
                          for v, n in (("10k", 10_000), ("100k", 100_000), ("500k", 500_000)) for s in ("median", "p95"))])
table("queries", "Duration of the dashboard queries by table size (milliseconds, 50 calls each)", "l rr rr rr",
      ["Query", "\\makecell[r]{10\\,000\\\\median}", "p95", "\\makecell[r]{100\\,000\\\\median}", "p95", "\\makecell[r]{500\\,000\\\\median}", "p95"], rows)

DEP = LOCAL + "deploy.jsonl"
rows = []
for label, key, w, n in (("Build backend image, no cache", "build-backend", "kind=build; image=backend", 3), ("Build dashboard image, no cache", "build-dashboard", "kind=build; image=dashboard", 3),
                         ("Backend start to first healthy response", "backend-start", "kind=backend_start_to_first_healthy_response", 10), ("Complete stack until healthy", "stack-up", "kind=stack_up_until_healthy", 5)):
    f = lambda s, w=w, key=key, label=label: V(f"deploy.{key}.{s}", f"{label} ({s})", "s", DEP, f"{s}(seconds)", "status=ok; " + w)  # noqa: E731
    size = V(f"deploy.{key}.size", f"{label}: image size", "MiB", DEP, "mean(size_mib)", "status=ok; " + w) if "build" in key else "n/a"
    rows.append([label, n, pm(f("mean"), f("sd")), f("min"), f("max"), size])
table("deploy", "Local deployment times of the application", "l r rrr r", ["Operation", "$n$", "Time (s)", "Min (s)", "Max (s)", "Image (MiB)"], rows)

# ------------------------------------------------------------ AWS
SCEN = ["A", "B", "C1", "C2", "C3", "D"]


def awsv(s, v, name, unit, field, stat, text):
    return V(f"aws.{s.lower()}.{v}.{name}", f"AWS scenario {s}, {AV[v]} rows: {text}", unit, ALLTRIALS, f"{stat}({field})", f"scenario={s}; rows={AV[v]}")


rows = [[s, *(pm(awsv(s, v, "time", "s", "execution_s", "mean", "execution time, mean"), awsv(s, v, "time-sd", "s", "execution_s", "sd", "execution time, SD")) for v in AV),
         awsv(s, "500k", "thr", "rows/s", "throughput", "mean", "throughput"), awsv(s, "500k", "thr-inst", "rows/s", "throughput_per_instance", "mean", "throughput per instance")] for s in SCEN]
table("aws-time", "AWS execution time by data volume and scenario (seconds, 5 repetitions) and throughput at 500\\,000 rows", "l rrrr rr",
      ["Scenario", "10\\,000", "50\\,000", "100\\,000", "500\\,000", "\\makecell[r]{Throughput\\\\(rows/s)}", "\\makecell[r]{per instance\\\\(rows/s)}"], rows)

rows = [[s, awsv(s, "500k", "cpu-mrow", "s", "cpu_s_per_mrow", "mean", "worker CPU-seconds per million rows"), awsv(s, "500k", "cpu-pct", "%", "cpu_pct_one_core", "mean", "worker CPU, 100 = one core"),
         awsv(s, "500k", "rss", "MiB", "max_worker_rss_mib", "mean", "largest worker resident set"), awsv(s, "500k", "inst-s", "s", "worker_instance_seconds", "mean", "worker instance-seconds"),
         awsv(s, "500k", "usd", "USD", "estimated_worker_usd", "mean", "estimated worker cost per run"), awsv(s, "500k", "usd-mrow", "USD", "usd_per_mrow", "mean", "estimated worker cost per million rows"),
         awsv(s, "500k", "rows-usd", "count", "rows_per_usd", "mean", "rows per USD")] for s in SCEN]
table("aws-resources", "AWS CPU, memory and estimated worker cost at 500\\,000 rows (means of 5 repetitions)", "l rrrr rrr",
      ["Scenario", "\\makecell[r]{CPU\\\\(s/M rows)}", "\\makecell[r]{CPU\\\\(\\% of one core)}", "\\makecell[r]{Peak RSS\\\\(MiB)}", "\\makecell[r]{Instance-\\\\seconds}", "\\makecell[r]{Cost per run\\\\(USD)}",
       "\\makecell[r]{Cost per\\\\M rows (USD)}", "Rows per USD"], rows,
      "Cost = worker instance-seconds $\\times$ 0.10175 USD per hour $/$ 3600. It leaves out the database host, the coordinator, storage, queue requests, network traffic and start-up time.")

A = lambda s, v="500k": f"scenario={s}; rows={AV[v]}"  # noqa: E731
comparison("pairs-aws", "Pairwise comparison of the AWS scenarios at 500\\,000 rows (execution time)", [
    "Docker inside a virtual machine against native in the same machine type", ("B / A", "b-a", A("B"), A("A"), "B", "A"),
    "Queue against database polling", ("C1 / B", "c1-b", A("C1"), A("B"), "C1", "B"),
    "Number of workers", ("C2 / C1", "c2-c1", A("C2"), A("C1"), "C2", "C1"), ("C3 / C1", "c3-c1", A("C3"), A("C1"), "C3", "C1"), ("C3 / C2", "c3-c2", A("C3"), A("C2"), "C3", "C2"),
    "Automatic scaling against a fixed fleet", ("D / C1", "d-c1", A("D"), A("C1"), "D", "C1"), ("D / C3", "d-c3", A("D"), A("C3"), "D", "C3"),
], "execution_s", ALLTRIALS, note="$n=5$ per scenario, so the smallest possible two-sided $p$ is 0.0079. The scenarios ran one after the other and not in random order: differences can include changes of the cloud environment over time.")

SUS = SUSTAINED + "*/trials.csv"
SF = [("execution_s", "s", "Execution time (s)"), ("throughput", "rows/s", "Throughput (rows/s)"), ("cpu_s_per_mrow", "s", "Worker CPU (s/M rows)"), ("max_worker_rss_mib", "MiB", "Peak worker RSS (MiB)"),
      ("workers_used", "count", "Workers that processed chunks"), ("peak_group_size", "count", "Largest group size"), ("window_s", "s", "Time charged (s)"), ("idle_s", "s", "of which idle after the last commit (s)"), ("worker_instance_seconds", "s", "Worker instance-seconds"),
      ("estimated_worker_usd", "USD", "Estimated worker cost (USD)"), ("usd_per_mrow", "USD", "Cost per million rows (USD)")]
rows = [[h, *(V(f"sus.{s.lower()}.{f.replace('_', '-')}", f"Sustained run, scenario {s}: {h}", u, SUS, f"first({f})", f"scenario={s}") for s in ("C3", "D"))] for f, u, h in SF]
CAP = SUSTAINED + "*/capacity.csv"
rows += [["First sample with more than one instance (s)", "n/a", V("sus.d.first-extra", "Sustained run, D: first sample with a second instance launched", "s", CAP, "min(elapsed_s)", "scenario=D; instances>1")],
         ["Largest number of instances launched", *(V(f"sus.{s.lower()}.max-inst", f"Sustained run, {s}: most instances launched", "count", CAP, "max(instances)", f"scenario={s}") for s in ("C3", "D"))],
         ["Largest number of instances in service", *(V(f"sus.{s.lower()}.max-service", f"Sustained run, {s}: most instances in service", "count", CAP, "max(in_service)", f"scenario={s}") for s in ("C3", "D"))]]
table("aws-sustained", "AWS sustained run: 8\\,000\\,000 rows in 500-row chunks, one run per scenario", "l rr", ["Measurement", "C3 (4 fixed)", "D (1 to 4)"], rows,
      "One run per scenario gives no information on variability, so no test or interval is reported. Instances that are launched but not yet in service process no chunk. The cost includes 30\\,s of idle time after the last commit, during which all launched instances are charged; the main AWS run has no such time.")

# ------------------------------------------------------------ model quality
TEST, VALID, POST = MODELS + "test.json", MODELS + "validation.json", MODELS + "posthoc.json"
REPEATS = MODELS + "posthoc_test_repeats.json"
IF, Z, GB, FREE, ALL = "Isolation Forest", "Robust z-score", "Gradient boosting", "Gradient boosting without trader identities", "Flag everything"
SHORT = {IF: "if", Z: "z", GB: "gb", FREE: "free", ALL: "all"}
HEAD = {IF: "Isolation Forest", Z: "Robust z-score", GB: "Boosting", FREE: "\\makecell[r]{Boosting without\\\\identities (post hoc)}", ALL: "\\makecell[r]{Flag\\\\everything}"}


def q(data, model, field, unit, text):
    return V(f"{'syn' if data == 'synthetic' else 'jeong'}.{SHORT[model]}.{field.replace('/', '-').replace('_', '-').replace('%', '')}", f"{'Project data' if data == 'synthetic' else 'Jeong data'}, test, {model}: {text}",
             unit, TEST, f"{data}/metrics/{model}/{field}")


METRICS = [("n", "count", "Test rows"), ("positives", "count", "Positive rows"), ("tp", "count", "True positives (TP)"), ("fp", "count", "False positives (FP)"), ("fn", "count", "False negatives (FN)"),
           ("tn", "count", "True negatives (TN)"), ("threshold", "score", "Decision threshold"), None,
           ("precision", "score", "Precision"), ("recall", "score", "Recall (sensitivity)"), ("specificity", "score", "Specificity"), ("npv", "score", "Negative predictive value"),
           ("fpr", "score", "False positive rate"), ("fnr", "score", "False negative rate"), ("fdr", "score", "False discovery rate"), None,
           ("f1", "score", "F1"), ("f05", "score", "F0.5"), ("f2", "score", "F2"), ("accuracy", "score", "Accuracy"), ("majority_class_accuracy", "score", "Accuracy of the majority class"),
           ("balanced_accuracy", "score", "Balanced accuracy"), ("g_mean", "score", "Geometric mean"), ("mcc", "score", "Matthews correlation (MCC)"), ("kappa", "score", "Cohen's $\\kappa$"), None,
           ("roc_auc", "score", "ROC-AUC"), ("partial_auc_fpr10_standardized", "score", "Partial AUC, FPR $\\le$ 0.10"), ("pr_auc", "score", "PR-AUC (average precision)"),
           ("pr_auc_of_random_ranking", "score", "PR-AUC of a random ranking"), ("ndcg", "score", "NDCG"), ("inspections_per_detected_anomaly", "score", "Inspections per detected case")]
KNOWN = {"n", "positives", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"}


def quality(name, caption, data, models, note):
    rows = []
    for m in METRICS:
        if m is None:
            rows.append("\\addlinespace")
            continue
        rows.append([m[2], *("--" if model == ALL and m[0] not in KNOWN else q(data, model, m[0], m[1], m[2]) for model in models)])
    table(name, caption, "l" + "r" * len(models), ["Metric", *(HEAD[m] for m in models)], rows, note)


quality("syn-metrics", "Project data: confusion matrix and classification metrics on the test sample", "synthetic", [IF, Z],
        "Thresholds are the 96th percentile of the training scores. ROC: receiver operating characteristic; AUC: area under the curve; PR: precision--recall; FPR: false positive rate; NDCG: normalized discounted cumulative gain.")
quality("jeong-metrics", "Jeong data: confusion matrix and all classification metrics on the test months (secondary metrics)", "jeong", [GB, FREE, IF, Z, ALL],
        "Thresholds maximize F1 on the validation months. --: undefined for a rule that flags every row, or not recorded by the harness.")

SHORT_LIST = [("precision", "Precision"), ("recall", "Recall (sensitivity)"), ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC (average precision)")]
rows = []
for data, name, models in (("synthetic", "Project data", (IF, Z)), ("jeong", "Jeong data", (GB, FREE, IF, Z, ALL))):
    if rows:
        rows.append("\\midrule")
    for i, m in enumerate(models):
        label = HEAD[m].replace("\\makecell[r]{", "").replace("\\\\", " ").rstrip("}")
        rows.append([name if i == 0 else "", label, *(q(data, m, f, "score", t) for f, t in SHORT_LIST)])
table("quality", "Model quality on the held-out test data of both data sets", "ll rrrrr", ["Data", "Model", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"], rows,
      "Precision, recall and F1 depend on the threshold: the 96th percentile of the training scores (project data) or the best F1 on the validation months (Jeong data).")

TOPS = [("precision", "Precision"), ("recall", "Recall"), ("lift", "Lift")]


def tops(name, caption, data, models, note):
    rows = []
    for m in models:
        label = HEAD[m].replace("\\makecell[r]{", "").replace("\\\\", " ").rstrip("}")
        rows.append([label, *(q(data, m, f"top/{k}/{f}", "score", f"{t} at {k} inspection") for k in ("5%", "10%") for f, t in TOPS)])
    table(name, caption, "l rrr rrr", ["Model", "\\makecell[r]{5\\%\\\\Precision}", "\\makecell[r]{5\\%\\\\Recall}", "\\makecell[r]{5\\%\\\\Lift}", "\\makecell[r]{10\\%\\\\Precision}", "\\makecell[r]{10\\%\\\\Recall}", "\\makecell[r]{10\\%\\\\Lift}"], rows, note)


tops("jeong-top", "Jeong data, main metrics: precision, recall and lift when 5\\% and 10\\% of the test declarations are inspected", "jeong", [GB, FREE, IF, Z, ALL],
     "\\emph{Flag everything} has no ranking. Its row gives the expected value of a random draw of the same size.")
tops("syn-top", "Project data: precision, recall and lift when 5\\% and 10\\% of the test declarations are inspected", "synthetic", [IF, Z],
     "The simulator injects anomalies with probability 4\\%, so even a perfect ranking cannot reach a precision of 1 at these inspection rates.")

rows = []
for m in (IF, Z):
    for kind in ("Undervaluation", "Overvaluation", "Inflated freight"):
        p = f"synthetic/recall_by_type/[model={m}|type={kind}]"
        rows.append([m, kind, *(V(f"syn.type.{SHORT[m]}.{kind.split()[0].lower()}.{f}", f"Project data, test, {m}, {kind}: {f}", u, TEST, f"{p}/{f}") for f, u in (("injected", "count"), ("detected", "count"), ("recall", "score")))])
for m in (GB, FREE, IF, Z):
    for kind in ("Fraud, not critical", "Critical fraud"):
        p = f"jeong/recall_by_type/[model={m}|type={kind}]"
        rows.append([m, kind, *(V(f"jeong.type.{SHORT[m]}.{kind.split()[0].lower().strip(',')}.{f}", f"Jeong data, test, {m}, {kind}: {f}", u, TEST, f"{p}/{f}") for f, u in (("cases", "count"), ("detected", "count"), ("recall", "score")))])
rows.insert(6, "\\midrule")
table("types", "Recall by anomaly type (project data, upper part) and by fraud label (Jeong data, lower part)", "ll rrr", ["Model", "Type", "Cases", "Detected", "Recall"], rows)

BOOT = [("precision_top5", "Precision at 5\\%"), ("recall_top5", "Recall at 5\\%"), ("precision_top10", "Precision at 10\\%"), ("recall_top10", "Recall at 10\\%"), ("precision", "Precision"), ("recall", "Recall"),
        ("f1", "F1"), ("mcc", "MCC"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]


def ci(data, part, m, f, label):
    if data == "jeong" and f == "mcc" and (m == Z or part == "difference_from_reference"):
        return "--"  # the z-score flags every row at its threshold, so its MCC is undefined; the saved bootstrap holds 0 instead
    s = "syn" if data == "synthetic" else "jeong"
    return "[" + ", ".join(V(f"{s}.{'ci' if part == 'intervals' else 'dz'}.{SHORT[m]}.{f.replace('_', '-')}.{e}", f"{data} test, {m}: {'95% interval' if part == 'intervals' else '95% interval of the difference from the z-score'} of {label.replace(chr(92), '')}, {e}", "score", TEST,
                             f"{data}/bootstrap/{part}/{m}/{f}/{i}") for i, e in enumerate(("low", "high"))) + "]"


rows = [[t, ci("synthetic", "intervals", IF, f, t), ci("synthetic", "intervals", Z, f, t), ci("synthetic", "difference_from_reference", IF, f, t)] for f, t in BOOT]
table("syn-ci", "Project data: 95\\% bootstrap intervals and paired differences", "l rrr", ["Metric", "Isolation Forest", "Robust z-score", "\\makecell[r]{Isolation Forest\\\\minus z-score}"], rows,
      "Percentile intervals from 2\\,000 resamples of the test rows. The same resample is used for all models, so the differences are paired. An interval that contains 0 gives no evidence of a difference.")
rows = [[t, *(ci("jeong", "intervals", m, f, t) for m in (GB, FREE, IF, Z))] for f, t in BOOT]
table("jeong-ci", "Jeong data: 95\\% bootstrap intervals", "l rrrr", ["Metric", *(HEAD[m] for m in (GB, FREE, IF, Z))], rows, "2\\,000 resamples of the test rows. The intervals describe sampling error of the test months only, not the variation between training runs. --: undefined, because the z-score flags every row at its threshold.")
rows = []
for f, t in BOOT:
    post = "--"
    if f in ("precision_top5", "recall_top5", "precision_top10", "recall_top10", "roc_auc", "pr_auc"):
        e = [V(f"post.id.{f.replace('_', '-')}.{x}", f"Post hoc: identity-free minus full boosting on saved test scores, {t.replace(chr(92), '')}, {x}", "dscore", POST, f"identity_free_against_full_on_test/difference/{f}/{x}") for x in ("value", "low", "high")]
        post = f"{e[0]} [{e[1]}, {e[2]}]"
    rows.append([t, *(ci("jeong", "difference_from_reference", m, f, t) for m in (GB, FREE, IF)), post])
table("jeong-diff", "Jeong data: paired differences on the test months (95\\% bootstrap intervals)", "l rrr r",
      ["Metric", "\\makecell[r]{Boosting\\\\minus z-score}", "\\makecell[r]{Identity-free\\\\minus z-score}", "\\makecell[r]{Isolation Forest\\\\minus z-score}", "\\makecell[r]{Identity-free minus full\\\\boosting (post hoc)}"], rows,
      "--: not computed, or undefined. The MCC of the z-score is undefined, so no difference from it exists. The last column was computed after the test scores were known, from the saved scores.")

rows = []
for d, n in (("synthetic", "Project data"), ("jeong", "Jeong data")):
    rows.append([n, *(V(f"{'syn' if d == 'synthetic' else 'jeong'}.agree.{f.replace('_', '-')}", f"{n}, test: agreement of Isolation Forest and z-score, {t}", u, TEST, f"{d}/agreement/{f}")
                      for f, u, t in (("both", "count", "flagged by both"), ("only_first", "count", "only Isolation Forest"), ("only_second", "count", "only z-score"), ("neither", "count", "flagged by neither"), ("kappa", "score", "Cohen kappa"), ("jaccard", "score", "Jaccard index")))])
table("agreement", "Agreement of the two unsupervised detectors on the test rows", "l rrrr rr", ["Data", "Both", "Only forest", "Only z-score", "Neither", "Cohen's $\\kappa$", "Jaccard"], rows)

# ---- validation studies
ABL = MODELS + "jeong_ablation_and_seeds.csv"
SUM = [("precision_top5", "P@5\\%"), ("recall_top5", "R@5\\%"), ("precision_top10", "P@10\\%"), ("recall_top10", "R@10\\%"), ("f1", "Best F1"), ("mcc", "MCC"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
rows = []
for s, label in (("chosen model", "All inputs (chosen model)"), ("without trader identities", "Without trader identities"), ("without product code", "Without product code"), ("without reference price", "Without price ratio"),
                 ("without price and mass", "Without price and mass"), ("without countries", "Without countries"), ("without tax", "Without tax"), ("without customs procedure", "Without customs procedure")):
    rows.append([label, *(V(f"abl.{s.replace(' ', '-')}.{f.replace('_', '-')}", f"Jeong validation, boosting, {s}: {f}", "score", ABL, f"first({f})", f"study={s}; model={GB}") for f, _ in SUM)])
table("ablation", "Jeong data: ablation of the boosting model on the validation months", "l rrrr rrrr", ["Inputs", *(t for _, t in SUM)], rows, "One fit per row, seed 0. P@$k$ and R@$k$: precision and recall when a share $k$ is inspected.")

SWEEP = MODELS + "synthetic_sweeps.csv"
rows = []
for data, m, src, w in (("Project", IF, SWEEP, "sweep=seed"), ("Project", Z, SWEEP, "sweep=seed"), ("Jeong", GB, ABL, "study~seed"), ("Jeong", IF, ABL, "study~seed")):
    # The project sweeps record the 4% inspection rate, not 5% and 10%.
    shares = [("precision_top4", "P@4\\%")] if data == "Project" else [("precision_top5", "P@5\\%"), ("precision_top10", "P@10\\%")]
    for f, t in [("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), *shares]:
        rows.append([data, m, t, *(V(f"seeds.{data.lower()}.{SHORT[m]}.{f.replace('_', '-')}.{s}", f"{data} validation, {m}, ten seeds: {f} ({s})", "score", src, f"{s}({f})", f"{w}; model={m}") for s in ("mean", "sd", "min", "max"))])
    rows.append("\\addlinespace")
table("seeds", "Variation over ten random seeds (validation data)", "lll rrrr", ["Data", "Model", "Metric", "Mean", "SD", "Min", "Max"], rows[:-1],
      "Project data: each seed changes both the training and the evaluation sample; the harness recorded precision at 4\\% inspection there. Jeong data: the data are fixed and only the model seed changes. F1 on the Jeong data uses the best threshold of each fit.")

rows = []
for sweep, label, vals in (("trees", "Trees", [8, 16, 32, 64, 128, 256]), ("training_rows", "Training rows", [500, 2000, 6000, 12000, 50000]), ("subsample", "Rows per tree", [64, 128, 256, 512, 1024]),
                           ("training_contamination", "Anomaly rate in training", ["0.0", "0.01", "0.04", "0.08", "0.15"]), ("review_rate", "Review rate", ["0.01", "0.02", "0.04", "0.08", "0.15"]),
                           ("features", "Inputs", ["all three", "no unit price", "no freight", "no weight"])):
    for i, v in enumerate(vals):
        cells = []
        for m in (IF, Z):
            for f in ("precision", "recall", "f1", "pr_auc"):
                if m == Z and sweep in ("trees", "subsample"):
                    cells.append("--")
                else:
                    cells.append(V(f"sweep.{sweep.replace('_', '-')}.{str(v).replace(' ', '-')}.{SHORT[m]}.{f.replace('_', '-')}", f"Project validation, {label} = {v}, {m}: {f}", "score", SWEEP, f"first({f})", f"sweep={sweep}; value={v}; model={m}"))
        rows.append([label if i == 0 else "", f"{v:,}".replace(",", "\\,") if isinstance(v, int) else v, *cells])
    rows.append("\\addlinespace")
table("sweeps", "Project data: sensitivity sweeps on the validation sample", "l r rrrr rrrr",
      ["Setting", "Value", "\\makecell[r]{Forest\\\\P}", "R", "F1", "PR-AUC", "\\makecell[r]{z-score\\\\P}", "R", "F1", "PR-AUC"], rows[:-1], "P: precision. R: recall. --: the setting does not exist for the z-score. The deployed values are 32 trees, 12\\,000 training rows, 256 rows per tree, 4\\% and all three inputs.", size="scriptsize")

GRID = MODELS + "jeong_boosting_grid.csv"
rows = []
for r in (0, 1, 2):
    w = f"round={r}"
    rows.append([r, V(f"grid.{r}.fits", f"Boosting grid, round {r}: combinations", "count", GRID, "count(pr_auc)", w), V(f"grid.{r}.best", f"Boosting grid, round {r}: best validation PR-AUC", "score", GRID, "max(pr_auc)", w),
                 V(f"grid.{r}.worst", f"Boosting grid, round {r}: lowest validation PR-AUC", "score", GRID, "min(pr_auc)", w), V(f"grid.{r}.roc", f"Boosting grid, round {r}: best validation ROC-AUC", "score", GRID, "max(roc_auc)", w),
                 "--" if r == 0 else V(f"grid.{r}.gain", f"Boosting grid, round {r}: gain in best PR-AUC", "score4", VALID, f"jeong_grid_extension/steps/{r - 1}/gain")])
table("grid", "Jeong data: search of the boosting settings on the validation months", "r rrrr r", ["Round", "Combinations", "Best PR-AUC", "Lowest PR-AUC", "Best ROC-AUC", "Gain"], rows,
      "Round 0 is the initial grid. Later rounds extend each setting whose best value was the largest tried. The search stops when a round gains less than 0.005.")
CH = MODELS + "choices.json"
for f, u in (("learning_rate", "score1"), ("max_leaf_nodes", "count"), ("max_iter", "count"), ("l2_regularization", "score1")):
    V(f"choice.{f.replace('_', '-')}", f"Chosen boosting setting: {f}", u, CH, f"boosting/{f}")

rows = [["Mean PR-AUC with shuffled training labels", V("shuffle.pr", "Shuffled labels: mean PR-AUC of five fits", "score", VALID, "jeong_shuffled_labels/mean_pr_auc")],
        ["Fraud rate of the validation months (PR-AUC of a random ranking)", V("shuffle.rate", "Fraud rate of the validation months", "score", VALID, "jeong_shuffled_labels/validation_fraud_rate")],
        ["Mean ROC-AUC with shuffled training labels", V("shuffle.roc", "Shuffled labels: mean ROC-AUC of five fits", "score", VALID, "jeong_shuffled_labels/mean_roc_auc")],
        ["Limits fixed before the run", "$|\\Delta|<0.02$ (PR-AUC), $<0.03$ (ROC-AUC)"], ["Within the limits", V("shuffle.passed", "Shuffled labels: check passed", "text", VALID, "jeong_shuffled_labels/passed")]]
table("shuffle", "Jeong data: shuffled-label check (five fits, validation months)", "l r", ["Quantity", "Value"], rows)

rows = []
for name, key, label in (("HS6 code, net mass and item price", "price", "Product code, net mass and item price"), ("same, zero prices left out", "nonzero", "The same, zero prices left out"),
                         ("all columns except identifiers and date", "nodate", "All columns except identifiers and date"), ("all columns except identifiers", "full", "All columns except identifiers")):
    rows.append([label, *(V(f"dup.{key}.{f.replace('_', '-')}", f"Post hoc, Jeong validation rows that repeat a training row on {name}: {f}", u, POST, f"duplicate_validation_rows/{name}/{f}")
                          for f, u in (("rows", "count"), ("share", "share%"), ("fraud_rate", "score"), ("label_agreement_with_training", "share%"), ("pr_auc_without_them", "score")))])
table("duplicates", "Post hoc check: validation rows of the Jeong data whose content already appears in the training months", "l rrrr r",
      ["Columns compared", "Rows", "Share (\\%)", "Fraud rate", "\\makecell[r]{Same label as in\\\\training (\\%)}", "\\makecell[r]{PR-AUC without\\\\these rows}"], rows,
      "PR-AUC is that of the chosen boosting model on the remaining validation rows. An empty value (--) means that no row matched. The check was run after the test set had been scored. \\Cref{tab:duplicates-test} repeats it for the test months.")

rows = []
for name, key, label in (("HS6 code, net mass and item price", "price", "Product code, net mass and item price"), ("same, zero prices left out", "nonzero", "The same, zero prices left out"),
                         ("all columns except identifiers and date", "nodate", "All columns except identifiers and date"), ("all columns except identifiers", "full", "All columns except identifiers")):
    rows.append([label, *(V(f"dupt.{key}.{f.replace('_', '-')}", f"Post hoc, Jeong test rows that repeat a training row on {name}: {f}", u, REPEATS, f"duplicate_test_rows/{name}/{f}")
                          for f, u in (("rows", "count"), ("share", "share%"), ("fraud_rate", "score"), ("label_agreement_with_training", "share%"), ("remaining_rows", "count"), ("remaining_fraud_rate", "score"),
                                       ("pr_auc_without_them", "score"), ("remaining_precision_top5", "score"), ("remaining_precision_top10", "score")))])
table("duplicates-test", "Post hoc check: test rows of the Jeong data whose content already appears in the training months, and the scores of boosting on the remaining rows", "l rrrr rrrrr",
      ["Columns compared", "\\makecell[r]{Repeated\\\\rows}", "\\makecell[r]{Share\\\\(\\%)}", "\\makecell[r]{Fraud\\\\rate}", "\\makecell[r]{Same\\\\label (\\%)}", "\\makecell[r]{Remaining\\\\rows}", "\\makecell[r]{Fraud\\\\rate}", "PR-AUC", "P@5\\%", "P@10\\%"], rows,
      "The last five columns describe the remaining rows. The check reads the saved test scores of the chosen model; nothing was trained or scored again. P@$k$: precision when a share $k$ of the remaining rows is inspected. An empty value (--) means that no row matched.")

rows = []
for name, key, label in (("main model", "main", "All 20 inputs (chosen model)"), ("raw price and mass, no derived price features", "raw", "Raw price and mass, no derived price inputs (18)"),
                         ("price and mass features only", "pm", "Price and mass inputs only (4)"), ("raw price and mass only", "rawonly", "Raw price and mass only (2)")):
    rows.append([label, *(V(f"post.fit.{key}.{f.replace('_', '-')}", f"Post hoc validation fit, {name}: {f}", "score", POST, f"validation_fits/{name}/{f}") for f, _ in SUM)])
table("posthoc-fits", "Post hoc check: contribution of the price inputs (Jeong data, validation months)", "l rrrr rrrr", ["Inputs (number)", *(t for _, t in SUM)], rows)
V("post.ind.settings", "Post hoc: matching settings with and without missing-value indicators", "count", POST, "indicators_at_matching_settings/settings")
V("post.ind.gap", "Post hoc: largest absolute PR-AUC difference between them", "score", POST, "indicators_at_matching_settings/largest_absolute_difference")

SPEED = MODELS + "model_speed.csv"
rows = []
for d, m in (("synthetic", IF), ("synthetic", Z), ("jeong", IF), ("jeong", Z), ("jeong", GB)):
    w = f"warmup=False; dataset={d}; model={m}"
    k = f"speed.{'syn' if d == 'synthetic' else 'jeong'}.{SHORT[m]}"
    f = lambda n, u, c, t, s="mean", k=k, w=w, d=d, m=m: V(f"{k}.{n}", f"Model speed, {d}, {m}: {t}", u, SPEED, f"{s}({c})", w)  # noqa: E731
    rows.append(["Project" if d == "synthetic" else "Jeong", m, f("rows", "count", "training_rows", "training rows"), pm(f("train", "s", "training_s", "training time"), f("train-sd", "s", "training_s", "training time, SD", "sd")),
                 f("b1000", "ms", "ms_per_1000_rows_batch_1000", "scoring time per 1000 rows, batches of 1000"), f("full", "ms", "ms_per_1000_rows_batch_full", "scoring time per 1000 rows, one batch"), f("size", "KiB", "size_kib", "serialized size")])
table("speed", "Training time, scoring time and size of the models (one CPU core, 10 repetitions after one warm-up)", "ll r r rr r",
      ["Data", "Model", "\\makecell[r]{Training\\\\rows}", "Training (s)", "\\makecell[r]{Scoring, batch 1\\,000\\\\(ms/1\\,000 rows)}", "\\makecell[r]{Scoring, full batch\\\\(ms/1\\,000 rows)}", "Size (KiB)"], rows)

rows = [["Logistic Regression", ".2759", ".2606", "\\cite{jeong2022}, their Table 3"], ["Random Forest", ".3608", ".3420", "\\cite{jeong2022}, their Table 3"], ["CatBoost", ".6698", ".5342", "\\cite{jeong2022}, their Table 3"],
        ["XGBoost", ".6745", ".6132", "\\cite{jeong2022}, their Table 3"], ["LightGBM", ".7783", ".6462", "\\cite{jeong2022}, their Table 3"], "\\midrule",
        ["Histogram gradient boosting", q("jeong", GB, "top/5%/precision", "score", "Precision at 5% inspection"), q("jeong", GB, "top/10%/precision", "score", "Precision at 10% inspection"), "This work"],
        ["Without trader identities (post hoc)", q("jeong", FREE, "top/5%/precision", "score", "Precision at 5% inspection"), q("jeong", FREE, "top/10%/precision", "score", "Precision at 10% inspection"), "This work"]]
table("published", "Precision on the synthetic Jeong data set: published values and this work, side by side", "l rr l", ["Model", "Precision at 5\\%", "Precision at 10\\%", "Source"], rows,
      "The rows are not a ranking. Inputs, encoding, tuning effort and possibly the exact rows differ between the two studies, and \\cref{tab:duplicates-test} limits what our values mean.")

# ------------------------------------------------------------ data and tests
for s, src, p in (("train", VALID, "jeong_missing/train"), ("valid", VALID, "jeong_missing/valid"), ("test", TEST, "jeong_missing/test")):
    for f in ("rows", "zero_mass", "zero_price", "either"):
        V(f"data.jeong.{s}.{f.replace('_', '-')}", f"Jeong {s} split: {f}", "count", src, f"{p}/{f}")
V("data.jeong.test.rate", "Fraud rate of the Jeong test months", "score", TEST, f"jeong/metrics/{GB}/pr_auc_of_random_ranking")
V("data.jeong.valid.rate", "Fraud rate of the Jeong validation months", "score", VALID, "jeong_shuffled_labels/validation_fraud_rate")
rows = [[s, *(f"\\val{{data.jeong.{k}.{f}}}" for f in ("rows", "zero-mass", "zero-price", "either")), r] for s, k, r in
        (("Training (12 months)", "train", "--"), ("Validation (3 months)", "valid", "\\val{data.jeong.valid.rate}"), ("Test (3 months)", "test", "\\val{data.jeong.test.rate}"))]
table("jeong-splits", "Jeong data: size of the splits and rows with a zero mass or price", "l rrrr r", ["Split", "Rows", "Zero mass", "Zero price", "Either", "Fraud rate"], rows, "--: not recorded by the harness.")
for k, s, t in (("ok", "ok", "accepted"), ("warmup", "warmup", "warm-up"), ("excluded", "excluded", "excluded")):
    V(f"runs.{k}", f"Local benchmark: {t} runs", "count", RUNS, "count(status)", f"status={s}")
V("runs.hashes", "Local benchmark: distinct score checksums per volume, largest value (1 = identical results)", "count", RUNS, "checksums_per_volume()", "status=ok; source=csv")
V("runs.throttled", "Local benchmark: CPU-throttled time over all accepted runs", "s", RUNS, "sum(throttled_s)", "status=ok")
V("runs.oom", "Local benchmark: out-of-memory kills over all accepted runs", "count", RUNS, "sum(oom_kills)", "status=ok")
V("aws.trials", "AWS: number of trials in the main run", "count", ALLTRIALS, "count(execution_s)", "")
V("tests.app", "Application tests run", "count", TESTS + "app.txt", r"regex(Ran (\d+) test)")
V("tests.cloud", "Cloud worker tests run", "count", TESTS + "cloud.txt", r"regex(Ran (\d+) test)")
V("tests.app.result", "Result line of the application tests", "text", TESTS + "app.txt", r"regex(^(OK|FAILED.*)$)")
V("tests.cloud.result", "Result line of the cloud worker test", "text", TESTS + "cloud.txt", r"regex(^(OK|FAILED.*)$)")
rows = []
for f, label in (("api.py", "API service"), ("ingest.py", "CSV reading and validation"), ("model.py", "Simulator and detectors"), ("pipeline.py", "Pipeline and storage"), ("cloud_worker.py", "Cloud worker"),
                 ("cloud_run.py", "Cloud trial runner"), ("charts.py", "Result charts"), ("TOTAL", "Total")):
    k = f.split(".")[0].replace("_", "-").lower()
    pat = "^" + f.replace(".", r"\.")
    cells = [V(f"cov.{k}.{n}", f"Coverage report, {f}: {t}", u, TESTS + "coverage.txt", f"regex({pat}{r})") for n, t, u, r in
             (("stmts", "statements", "count", r"\s+(\d+))".rstrip(")") + ")"), ("miss", "statements not executed", "count", r"\s+\d+\s+(\d+)"), ("branch", "branches", "count", r"\s+\d+\s+\d+\s+(\d+)"), ("pct", "combined coverage", "%", r".*?([\d.]+)%"))]
    if f == "TOTAL":
        rows.append("\\midrule")
    rows.append([label, f"\\texttt{{{f}}}".replace("_", "\\_") if f != "TOTAL" else "", *cells])
table("coverage", "Statement and branch coverage of the backend code, without the test file", "ll rrrr", ["Part", "File", "Statements", "Missed", "Branches", "Coverage (\\%)"], rows,
      "The benchmark harness, the dashboard and the CloudFormation templates have no automated tests and are not included in this coverage figure.")

with (HERE / "values.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key", "description", "unit", "source file", "column or field", "filter", "value"])
    for key, row in values.items():
        w.writerow([key, *row, ""])
print(len(values), "values,", len(list((HERE / "tables").glob("*.tex"))), "tables")
