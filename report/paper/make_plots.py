"""Draw the result plots of the report from the result files.

    python make_plots.py --results REPOSITORY_ROOT --out generated/plots

Until this is run, the report shows a labelled empty frame for each plot.
"""

import argparse
from pathlib import Path

import fill_values as fv
import matplotlib
import numpy as np
from matplotlib import pyplot as plt

matplotlib.use("pdf")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, GREY, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.edgecolor": BASE, "axes.labelcolor": GREY, "text.color": INK, "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5,
    "legend.frameon": False, "figure.constrained_layout.use": True, "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titlelocation": "left",
})
LOCAL, MODELS = "results/local-20261225/", "results/local-20261224/models/"
NAMES = {"native_2cpu": "Native", "docker_2cpu": "Docker", "kvm_2cpu": "KVM", "X1_1x4cpu_1proc": "X1", "X2_1x4cpu_4proc": "X2", "X3_4x1cpu_1proc": "X3"}
MARK = dict(zip((BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN), "osD^vP"))


def get(name, where=""):
    return fv.select(fv.table(fv.ROOT / name), where)


def line(ax, x, y, color, label, error=None):
    ax.errorbar(x, y, yerr=error, color=color, marker=MARK[color], markeredgecolor="white", markeredgewidth=0.7, elinewidth=1, capsize=2, label=label)


def rows_axis(ax, ticks):
    ticks = [int(t) for t in ticks]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t // 1000}k" if t < 10**6 else f"{t // 10**6}M" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Declarations (log scale)")


def by_volume(ax, table, configs, column="total_s"):
    for color, c in zip((BLUE, ORANGE, AQUA), configs):
        g = table[table["config"] == c].groupby("rows")[column]
        line(ax, g.mean().index, g.mean(), color, NAMES[c], g.std())
    rows_axis(ax, sorted(table["rows"].unique()))


def volumes():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for ax, e, title in zip(axes, ("E1", "E2"), ("(a) E1: same 4 vCPU, 4 GiB", "(b) E2: 2 vCPU, 4 GiB")):
        t = get(LOCAL + "runs.jsonl", f"status=ok; experiment={e}")
        by_volume(ax, t, [c for c in NAMES if c in set(t["config"])])
        ax.set_yscale("log")
        ax.set(title=title, ylabel="Completion time (s, log scale)")
        ax.legend()
    return fig


def stages():
    t = get(LOCAL + "chunks.csv.gz", "experiment=E2; rows=500000").groupby("config").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    left = np.zeros(3)
    order = ["kvm_2cpu", "docker_2cpu", "native_2cpu"]
    for color, p in zip((BLUE, ORANGE, AQUA, YELLOW), ("ingestion", "processing", "inference", "database")):
        width = t.loc[order, f"{p}_s"].to_numpy()
        ax.barh([NAMES[c] for c in order], width, left=left, color=color, height=0.55, edgecolor="white", linewidth=1.5, label=p.capitalize())
        left += width
    ax.set_xlabel("Time summed over chunks (s)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1))
    return fig


def overhead():
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.7), sharey=True)
    for ax, file, column, title in zip(axes, ("runs.jsonl", "chunks.csv.gz", "chunks.csv.gz"), ("total_s", "compute_s", "database_s"), ("(a) Completion time", "(b) Computation", "(c) Database stages")):
        for shift, color, c in ((0.94, ORANGE, "docker_2cpu"), (1.06, AQUA, "kvm_2cpu")):
            x, mid, low, high = [], [], [], []
            for n in (10_000, 50_000, 100_000, 500_000):
                a, b = (get(LOCAL + file, f"status=ok; experiment=E2; config={k}; rows={n}") for k in (c, "native_2cpu"))
                p, lo, hi = (fv.two(s, column, a, b) for s in ("paired_pct", "paired_pct_low", "paired_pct_high"))
                x.append(n * shift), mid.append(p), low.append(p - lo), high.append(hi - p)
            ax.errorbar(x, mid, yerr=[low, high], fmt=MARK[color], color=color, capsize=2, elinewidth=1, label=NAMES[c])
        ax.axhline(0, color=INK, linewidth=0.8)
        rows_axis(ax, [10_000, 50_000, 100_000, 500_000])
        ax.set_title(title)
    axes[0].set_ylabel("Overhead against native (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="outside upper left")
    return fig


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    w = get(LOCAL + "runs.jsonl", "status=ok; experiment=E3").groupby("workers")["total_s"].mean()
    line(axes[0], w.index, w[1] / w * w.index, BLUE, "E3, scaled speedup")
    a = get("results/aws-20261221-stockholm/*/trials.csv", "scenario=C1|C2|C3")
    for color, n in zip((ORANGE, AQUA), (100_000, 500_000)):
        t = a[a["rows"] == n].groupby("workers")["execution_s"].mean()
        line(axes[1], t.index, t[1] / t, color, f"AWS C1-C3, {n // 1000}k rows")
    for ax, title in zip(axes, ("(a) Local, 500k rows per worker", "(b) AWS, fixed volume")):
        ax.plot([1, 4], [1, 4], color=GREY, linewidth=1, linestyle=(0, (4, 3)), label="Ideal")
        ax.set(title=title, xlabel="Workers", ylabel="Speedup", xticks=[1, 2, 3, 4], ylim=(0, None))
        ax.legend()
    return fig


def api():
    t = get(LOCAL + "api.jsonl", "status=ok").groupby("users").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    x = np.arange(len(t))
    line(axes[0], x, t["requests_per_s"], BLUE, "Requests/s")
    axes[0].set(title="(a) Throughput", ylabel="Requests per second", ylim=(0, None))
    for color, q in zip((BLUE, ORANGE, AQUA), ("p50", "p95", "p99")):
        line(axes[1], x, t[f"all.{q}"], color, q)
    axes[1].set(title="(b) Latency", ylabel="Latency (ms, log scale)", yscale="log")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x, t.index)
        ax.set_xlabel("Virtual users (closed loop)")
    return fig


def aws():
    t = get("results/aws-20261221-stockholm/*/trials.csv")
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for color, s in zip(MARK, ("A", "B", "C1", "C2", "C3", "D")):
        g = t[t["scenario"] == s].groupby("rows")["execution_s"]
        line(ax, g.mean().index, g.mean(), color, s, g.std())
    rows_axis(ax, sorted(t["rows"].unique()))
    ax.set_yscale("log")
    ax.set_ylabel("Execution time (s, log scale)")
    ax.legend(ncols=6, loc="lower left", bbox_to_anchor=(0, 1))
    return fig


def capacity():
    t = get("results/aws-20261221-sustained/*/capacity.csv", "scenario=D")
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.step(t["elapsed_s"], t["instances"], where="post", color=BLUE, label="Launched")
    ax.step(t["elapsed_s"], t["in_service"], where="post", color=ORANGE, label="In service")
    ax.set(xlabel="Time since the start of the run (s)", ylabel="Instances", yticks=range(5), ylim=(0, 4.3))
    ax.legend()
    return fig


def inspection():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    sets = [("synthetic", "(a) Project data", [(BLUE, "Isolation_Forest", "Isolation Forest"), (ORANGE, "Robust_z-score", "Robust z-score")]),
            ("jeong", "(b) Jeong data", [(BLUE, "Isolation_Forest", "Isolation Forest"), (ORANGE, "Robust_z-score", "Robust z-score"), (AQUA, "Gradient_boosting", "Gradient boosting"),
                                          (YELLOW, "Gradient_boosting_without_trader_identities", "Without identities (post hoc)")])]
    for ax, (name, title, models) in zip(axes, sets):
        saved = np.load(fv.ROOT / MODELS / f"{name}_test_scores.npz")
        truth = saved["truth"].astype(bool)
        k = np.arange(1, len(truth) + 1)
        part = k >= 0.005 * len(truth)
        for color, key, label in models:
            hits = np.cumsum(truth[np.argsort(-saved[key], kind="stable")])
            ax.plot(100 * k[part] / len(truth), (hits / k)[part], color=color, label=label, linewidth=1.4)
        ax.axhline(truth.mean(), color=GREY, linewidth=1, linestyle=(0, (4, 3)), label="Random")
        for share in (5, 10):
            ax.axvline(share, color=BASE, linewidth=0.8)
        ax.set(title=title, xlabel="Declarations inspected (%, log scale)", ylabel="Precision", ylim=(0, 1.02), xscale="log")
        ax.set_xticks([1, 5, 10, 100], ["1", "5", "10", "100"])
        ax.minorticks_off()
        ax.legend(fontsize=7)
    return fig


def sweeps():
    t = get(MODELS + "synthetic_sweeps.csv")
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.4), sharey=True)
    for ax, s, label in zip(axes, ("trees", "training_rows", "training_contamination", "review_rate"), ("Trees", "Training rows", "Training anomaly rate", "Review rate")):
        for color, m in ((BLUE, "Isolation Forest"), (ORANGE, "Robust z-score")):
            g = t[(t["sweep"] == s) & (t["model"] == m)]
            line(ax, range(len(g)), g["f1"], color, m)
        ax.set_xticks(range(len(g)), g["value"], rotation=45)
        ax.set_xlabel(label)
    axes[0].set(ylabel="F1 (validation)", ylim=(0, 1))
    axes[0].legend(fontsize=7)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fv.ROOT = args.results.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    for draw in (volumes, stages, overhead, scaling, api, aws, capacity, inspection, sweeps):
        draw().savefig(args.out / f"{draw.__name__}.pdf")
        plt.close("all")
        print(draw.__name__)


if __name__ == "__main__":
    main()
