"""Compute the numbers of the report from the result files.

    python fill_values.py --results REPOSITORY_ROOT --out generated

Reads values.csv and writes OUT/values.tex (loaded by main.tex) and OUT/values_filled.csv.
values.csv itself is never changed. Needs numpy, pandas and scipy.

A field is `statistic(column)` on a table, a `/` path in a JSON file, or `regex(...)` on a text file.
A filter is `column=value; ...`, with `|` between alternatives, `~` for "starts with" and `>`.
Fields that compare two groups take `filter A vs filter B`.
"""

import argparse
import csv
import json
import re
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

STAGES = ["claim", "read", "validate", "features", "iforest", "zscore", "serialize", "copy", "mark", "commit"]
PHASES = dict(ingestion=["read", "validate"], processing=["features", "serialize"], inference=["iforest", "zscore"],
              database=["claim", "copy", "mark", "commit"], compute=STAGES[1:7])
# configuration: (worker processes, vCPUs in total, GiB in total)
SHAPE = {"X1_1x4cpu_1proc": (1, 4, 4), "X2_1x4cpu_4proc": (4, 4, 4), "X3_4x1cpu_1proc": (4, 4, 4), "native_2cpu": (1, 2, 4), "docker_2cpu": (1, 2, 4),
         "kvm_2cpu": (1, 2, 4), "W1": (1, 1, 1), "W2": (2, 2, 2), "W4": (4, 4, 4)}
MIB = 2**20
ROOT = None

# ------------------------------------------------------------------- loading


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def runs(path):
    t = pd.json_normalize(lines(path))
    shape = t["config"].map(SHAPE)
    t["workers"], vcpu, gib = (shape.str[i] for i in range(3))
    t["throughput"] = t["rows"] / t["total_s"]
    t["throughput_per_vcpu"], t["throughput_per_worker"], t["throughput_per_gib"] = (t["throughput"] / x for x in (vcpu, t["workers"], gib))
    t["first_chunk_ms"] = 1e3 * t["time_to_first_chunk_s"]
    t["cpu_s"] = t["worker_cgroup.usage_usec"] / 1e6
    t["cpu_s_per_mrow"] = 1e6 * t["cpu_s"] / t["rows"]
    t["cpu_util_pct"] = 100 * t["cpu_s"] / (t["total_s"] * vcpu)
    t["throttled_s"] = t["worker_cgroup.throttled_usec"] / 1e6
    for name, pick in (("max_rss_mib", max), ("voluntary_cs", sum), ("involuntary_cs", sum)):
        t[name] = [pick(w[name] for w in u) if isinstance(u, list) and u else np.nan for u in t["worker_usage"]]
    for name, column in dict(wal_mib="wal_bytes", table_mib="stored.table_bytes", index_mib="stored.index_bytes", db_net_received_mib="db_io.net_received", db_block_write_mib="db_io.block_write").items():
        t[name] = t[column] / MIB
    t["host_write_mib"] = t["host_disk.write_sectors"] * 512 / MIB
    return t


def accepted(path):
    t = table(path.parent / "runs.jsonl")
    t = t[t["status"] == "ok"].set_index("run")
    assert t.index.is_unique, "run numbers repeat"
    return t


def chunks(path):
    c, meta = pd.read_csv(path), accepted(path)
    c = c[c["run"].isin(meta.index)].copy()
    c["latency"] = 1e3 * (c["done_at"] - c["claimed_at"])
    g = c.groupby("run")
    out = pd.DataFrame({f"{s}_s": g[f"{s}_s"].sum() for s in STAGES})
    ten = out.sum(axis=1)
    for s in STAGES:
        out[f"{s}_share_pct"] = 100 * out[f"{s}_s"] / ten
        out[f"{s}_ms_per_chunk"] = 1e3 * g[f"{s}_s"].mean()
    for p, parts in PHASES.items():
        out[f"{p}_s"] = sum(out[f"{s}_s"] for s in parts)
    for p in (50, 95, 99):
        out[f"chunk_ms_p{p}"] = g["latency"].quantile(p / 100)
    return out.join(meta[["status", "rep", "experiment", "config", "rows", "source", "workers"]])


def samples(path):
    s, meta = pd.read_csv(path), accepted(path)
    rows = {}
    for run, g in s[s["run"].isin(meta.index)].groupby("run"):
        end = meta.at[run, "total_s"]
        cpu = np.interp([0, end], g["t_s"], g["db_cpu_us"])
        inside = g[(g["t_s"] >= 0) & (g["t_s"] <= end)]
        rows[run] = dict(worker_anon_peak_mib=inside["w_anon"].max() / MIB, db_cpu_s=(cpu[1] - cpu[0]) / 1e6, db_cpu_s_per_mrow=(cpu[1] - cpu[0]) / meta.at[run, "rows"],
                         mean_mhz=inside[["mhz_cpu0", "mhz_cpu2"]].mean().mean(), max_temp_c=inside["temp_c"].max())
    return pd.DataFrame.from_dict(rows, orient="index").join(meta[["status", "rep", "experiment", "config", "rows", "source", "workers"]])


def starts(path):
    t = pd.json_normalize(lines(path))
    mean = lambda f: [np.mean([f(w) for w in ws]) for ws in t["workers"]]  # noqa: E731
    t["training_s"], t["roundtrip_p50_ms"], t["roundtrip_p99_ms"] = mean(lambda w: w["training_s"]), mean(lambda w: w["roundtrip_ms"][0]), mean(lambda w: w["roundtrip_ms"][2])
    return t


def api(path):
    t = []
    for r in lines(path):
        m = r.pop("metrics")
        r |= dict(requests_per_s=m["http_reqs"]["values"]["rate"], error_pct=100 * m["http_req_failed"]["values"]["rate"])
        for name, key in dict(all="http_req_duration", overview="http_req_duration{name:overview}", risk="http_req_duration{name:risk}", health="http_req_duration{name:health}").items():
            v = m[key]["values"]
            r |= {f"{name}.p50": v["med"], f"{name}.max": v["max"]} | {f"{name}.p{p}": v[f"p({p})"] for p in (90, 95, 99)}
        t.append(r)
    return pd.DataFrame(t)


def queries(path):
    return pd.DataFrame([dict(status=r["status"], rows=r["rows"], query=q, ms=1e3 * s) for r in lines(path) for q, all_s in r["seconds"].items() for s in all_s])


def deploy(path):
    t = pd.DataFrame(lines(path))
    t["size_mib"] = t["bytes"] / MIB
    return t


def recovery(path):
    t = pd.DataFrame(lines(path))
    t["held"] = t["held_chunks"].str.len()
    return t


def trials(paths):
    t = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    t["rep"] = t["repetition"]
    t["workers"] = t["scenario"].map(dict(A=1, B=1, C1=1, C2=2, C3=4))
    t["throughput_per_instance"] = t["throughput"] / t["peak_group_size"]
    t["cpu_s_per_mrow"] = 1e6 * t["cpu_seconds"] / t["rows"]
    t["usd_per_mrow"] = 1e6 * t["estimated_worker_usd"] / t["rows"]
    t["rows_per_usd"] = t["rows"] / t["estimated_worker_usd"]
    return t


def model_speed(path):
    t = pd.read_csv(path)
    t["size_kib"] = t["size_bytes"] / 1024
    return t


LOADERS = {"runs.jsonl": runs, "chunks.csv.gz": chunks, "samples.csv.gz": samples, "starts.jsonl": starts, "api.jsonl": api, "queries.jsonl": queries,
           "deploy.jsonl": deploy, "recovery.jsonl": recovery, "model_speed.csv": model_speed}


@cache
def table(path):
    if "*" in str(path):
        files = sorted(ROOT.glob(str(path.relative_to(ROOT))))
        assert files, f"no file matches {path}"
        if path.name == "trials.csv":
            return trials(files)
        return pd.concat([pd.read_csv(f).assign(scenario=f.parent.name) for f in files], ignore_index=True)
    # Sweep values mix numbers and words, so they are kept as text.
    return LOADERS.get(path.name, lambda p: pd.read_csv(p, dtype={"value": str}))(path)


@cache
def document(path):
    return json.loads(path.read_text())


# ---------------------------------------------------------------- evaluation


def select(t, where):
    for part in filter(None, map(str.strip, where.split(";"))):
        column, sign, wanted = re.fullmatch(r"([\w.]+)([=~>])(.*)", part).groups()
        if column not in t:
            raise KeyError(f"no column {column}")
        if sign == ">":
            keep = t[column] > float(wanted)
        elif sign == "~":
            keep = t[column].astype(str).str.startswith(wanted)
        else:
            options = wanted.split("|")
            if pd.api.types.is_numeric_dtype(t[column]) and t[column].dtype != bool:
                keep = t[column].isin([float(o) for o in options])
            else:
                keep = t[column].astype(str).isin(options)
        t = t[keep]
    if t.empty:
        raise LookupError(f"no row matches {where!r}")
    return t


def interval(x):
    half = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return np.mean(x) - half, np.mean(x) + half


ONE = dict(
    mean=np.mean, median=np.median, sd=lambda x: np.std(x, ddof=1), min=np.min, max=np.max, sum=np.sum, count=len, p95=lambda x: np.percentile(x, 95),
    iqr=lambda x: np.subtract(*np.percentile(x, [75, 25])), cv=lambda x: 100 * np.std(x, ddof=1) / np.mean(x),
    ci_low=lambda x: interval(x)[0], ci_high=lambda x: interval(x)[1],
)


def ratios(a, b, column):
    """log(A/B) within each repetition."""
    pair = a.set_index("rep")[column].to_frame("a").join(b.set_index("rep")[column].rename("b"), how="inner", validate="1:1")
    assert len(pair) == len(a) == len(b), "repetitions do not pair up"
    return np.log(pair["a"] / pair["b"]).to_numpy(float)


def cliff(x, y):
    d = np.sign(np.subtract.outer(x, y))
    return d.mean()


def serial(s, p):
    return (1 / s - 1 / p) / (1 - 1 / p)


def two(stat, column, a, b):
    x, y = a[column].to_numpy(float), b[column].to_numpy(float)
    mx, my = x.mean(), y.mean()
    p = a["workers"].iloc[0] / b["workers"].iloc[0] if "workers" in a else None
    percent = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731
    return dict(
        mean_a=lambda: mx, mean_b=lambda: my, diff=lambda: mx - my, pct=lambda: 100 * (mx / my - 1), ratio=lambda: mx / my,
        paired_pct=lambda: percent(ratios(a, b, column).mean()), paired_pct_low=lambda: percent(interval(ratios(a, b, column))[0]),
        paired_pct_high=lambda: percent(interval(ratios(a, b, column))[1]),
        mwu_p=lambda: stats.mannwhitneyu(x, y, alternative="two-sided", method="auto").pvalue, cliff=lambda: cliff(x, y),
        speedup=lambda: my / mx, efficiency_pct=lambda: 100 * my / mx / p, karp_flatt=lambda: serial(my / mx, p),
        scaled_speedup=lambda: p * my / mx, scaled_efficiency_pct=lambda: 100 * my / mx, scaled_karp_flatt=lambda: serial(p * my / mx, p),
    )[stat]()


def follow(node, path):
    for step in path.split("/"):
        if step.startswith("["):
            wanted = dict(p.split("=", 1) for p in step[1:-1].split("|"))
            node, = [n for n in node if all(str(n[k]) == v for k, v in wanted.items())]
        else:
            node = node[int(step) if isinstance(node, list) else step]
    return node


def compute(source, field, where):
    path = ROOT / source
    if path.suffix == ".json":
        return follow(document(path), field)
    stat, column = re.fullmatch(r"(\w+)\((.*)\)", field, re.S).groups()
    if path.suffix == ".txt":
        return re.search(column, path.read_text(), re.M).group(1)
    t = table(path)
    if stat == "checksums_per_volume":
        t = select(t, where)
        return t.groupby("rows")[["stored.risk_hash", "stored.usd_hash"]].nunique().to_numpy().max()
    if " vs " in where:
        a, b = (select(t, w) for w in where.split(" vs "))
        if stat == "lower":
            column, name_a, name_b = column.split("|")
            return name_a if a[column].mean() < b[column].mean() else name_b
        return two(stat, column, a, b)
    t = select(t, where)
    if column not in t:
        raise KeyError(f"no column {column}")
    if stat == "amdahl":  # least squares of T(p) = c + d/p, serial fraction c/(c+d)
        d, c = np.polyfit(1 / t["workers"].to_numpy(float), t[column].to_numpy(float), 1)
        return c / (c + d)
    x = t[column]
    if stat == "first":
        if len(x) != 1:
            raise LookupError(f"{len(x)} rows match, expected 1")
        return x.iloc[0]
    if stat == "count":
        return len(x)
    x = x.to_numpy(float)
    if np.isnan(x).any():
        raise ValueError("missing measurements")
    return ONE[stat](x)


# ---------------------------------------------------------------- formatting


def number(v, digits, sign=False):
    text = f"{v:{'+' if sign else ''},.{digits}f}".replace(",", "\\,")
    if float(re.sub(r"[^\d.]", "", text.replace("\\,", "")) or 0) == 0:
        text = text.lstrip("+-")
    return text.replace("-", "$-$").replace("+", "$+$")


def show(v, unit):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if unit == "text":
        return {"True": "yes", "False": "no"}.get(str(v), str(v))
    v = float(v)
    if unit == "p":
        return "$<$0.0001" if v < 1e-4 else f"{v:.4f}"
    if unit == "share%":
        return number(100 * v, 1)
    if unit in ("s", "ms", "KiB", "MiB"):
        return number(v, 3 if abs(v) < 10 else 2 if abs(v) < 100 else 1)
    if unit == "score1":
        return f"{v:g}"
    return number(v, {"count": 0, "rows/s": 0, "MHz": 0, "%": 1, "rps": 1, "x": 2, "score": 3, "score4": 4, "dscore": 3, "ds": 3, "USD": 5}[unit], unit in ("ds", "dscore"))


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="folder that contains results/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.results.resolve()
    with (Path(__file__).resolve().parent / "values.csv").open() as f:
        rows = list(csv.DictReader(f))
    errors, tex = [], ["% Generated by fill_values.py. Do not edit."]
    for r in rows:
        try:
            r["value"] = show(compute(r["source file"], r["column or field"], r["filter"]), r["unit"])
            tex.append(f"\\setval{{{r['key']}}}{{{r['value']}}}")
        except Exception as error:
            errors.append(f"{r['key']}: {type(error).__name__}: {error}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "values.tex").write_text("\n".join(tex) + "\n")
    with (args.out / "values_filled.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows) - len(errors)} of {len(rows)} values written to {args.out}")
    print("\n".join(errors[:40]))
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
