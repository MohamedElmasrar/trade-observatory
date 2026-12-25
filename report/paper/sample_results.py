"""Make a fake results/ folder for testing fill_values.py and make_plots.py.

    python sample_results.py --shape REPOSITORY_ROOT --out FOLDER

Copies the structure of the result files (columns, identifiers, configuration fields) and replaces every
measured number with a random one. No measured value is printed or kept.
"""

import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
KEEP = {"rep", "run", "rows", "experiment", "config", "status", "source", "users", "kind", "image", "query", "chunk", "seconds_per_level", "part", "worker", "n", "scenario", "repetition", "seed", "rate",
        "waves", "wave_interval_s", "idle_s", "dataset", "model", "warmup", "sweep", "value", "study", "round", "learning_rate", "max_leaf_nodes", "max_iter", "l2_regularization", "indicators", "training_rows",
        "full_batch_rows", "type", "drop", "peak_group_size", "usd_per_instance_hour"}


def fake(x, key=None):
    # "rate" and "value" are settings in the CSV files but measurements in the JSON files.
    if (key in KEEP and key not in ("rate", "value")) or isinstance(x, (str, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {k: fake(v, k) for k, v in x.items()}
    if isinstance(x, list):
        return [fake(v) for v in x]
    if isinstance(x, int):
        return int(rng.integers(1, 5000))
    return float(rng.uniform(0.05, 0.95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for folder in ("local-20261225", "local-20261224/models", "local-20261224/tests", "aws-20261221-stockholm", "aws-20261221-sustained"):
        for path in (args.shape / "results" / folder).rglob("*"):
            target = args.out / "results" / path.relative_to(args.shape / "results")
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".jsonl":
                target.write_text("".join(json.dumps(fake(json.loads(line))) + "\n" for line in path.read_text().splitlines()))
            elif path.suffix == ".json":
                target.write_text(json.dumps(fake(json.loads(path.read_text()))))
            elif path.suffix in (".csv", ".gz"):
                t = pd.read_csv(path, dtype={"value": str})
                for c in t.columns.difference(list(KEEP)):
                    if c in ("t_s", "elapsed_s", "claimed_at"):
                        t[c] = np.arange(len(t)) * 0.1 if c != "t_s" else t.groupby("run").cumcount() * 0.1
                    elif c == "done_at":
                        t[c] = np.arange(len(t)) * 0.1 + rng.uniform(0.01, 0.09, len(t))
                    elif pd.api.types.is_integer_dtype(t[c]):
                        t[c] = rng.integers(1, 5, len(t)) if c in ("instances", "in_service", "workers_used") else np.sort(rng.integers(1, 10**9, len(t)))
                    elif pd.api.types.is_float_dtype(t[c]):
                        t[c] = rng.uniform(0.05, 0.95, len(t))
                text = t.to_csv(index=False)
                if path.suffix == ".gz":
                    with gzip.open(target, "wt") as f:
                        f.write(text)
                else:
                    target.write_text(text)
            elif path.suffix == ".npz":
                a = np.load(path)
                np.savez_compressed(target, **{k: rng.random(len(a[k])) < 0.2 if k == "truth" else rng.random(len(a[k])) for k in a.files})
            elif path.name == "coverage.txt":
                out = io.StringIO()
                for line in path.read_text().splitlines():
                    cells = line.split()
                    if len(cells) > 5 and cells[1].isdigit():
                        a, b, c, d = rng.integers(1, 200, 4)
                        line = f"{cells[0]:<18}{a:>6} {b:>6} {c:>6} {d:>6} {rng.uniform(1, 99):6.1f}%   1-2"
                    out.write(line + "\n")
                target.write_text(out.getvalue())
            elif path.suffix == ".txt":
                target.write_text("Ran 3 tests in 0.1s\n\nOK\n")


if __name__ == "__main__":
    main()
