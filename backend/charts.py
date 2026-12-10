import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pipeline import evaluate

path = Path(sys.argv[1])
runs = pd.read_csv(path / "performance.csv")
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "font.size": 9,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for ax, (metric, label) in zip(
    axes.flat,
    [
        ("total_s", "End-to-end time (s)"),
        ("rows_per_s", "Throughput (rows/s)"),
        ("cpu_pct", "Backend CPU (% of one core)"),
        ("peak_sampled_mib", "Peak sampled memory (MiB)"),
    ],
):
    for (cpu, ram), group in runs.groupby(["vcpu", "ram_gib"]):
        agg = group.groupby("declarations")[metric].agg(["mean", "std"]).fillna(0)
        ax.errorbar(
            agg.index / 1000,
            agg["mean"],
            yerr=agg["std"],
            marker="o",
            capsize=3,
            label=f"{cpu} vCPU / {ram} GiB",
        )
    ax.set(xlabel="Declarations (thousands)", ylabel=label)
axes[0, 0].legend(frameon=False)
fig.suptitle("Customs pipeline performance · mean ± one standard deviation")
fig.savefig(path / "infrastructure.png", dpi=300)
scores = pd.DataFrame(evaluate())
scores.to_csv(path / "evaluation.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
scores.set_index("model")[["precision", "recall", "f1", "roc_auc"]].T.plot.bar(
    ax=ax, rot=0, color=["#116d70", "#df8353"]
)
ax.set(
    ylim=(0, 1.05),
    ylabel="Held-out score",
    title="Detection quality on independent synthetic declarations",
)
ax.legend(frameon=False)
fig.savefig(path / "model-quality.png", dpi=300)
