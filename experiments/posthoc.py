"""Post hoc checks requested after the test set had been scored. No model or threshold changes.

Usage: posthoc.py --out DIR                  fits on training and validation data, repeated validation rows
       posthoc.py --out DIR --test-repeats   repeated test rows; writes posthoc_test_repeats.json only
Fits use training and validation data only. The bootstrap reads the saved test scores; nothing is scored again.
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from models import DATA, HIGH, IDENTITY_FREE, LOW, NUMBERS, best_f1, jeong_data, load, metrics, summary, top_k, validation_scores
from sklearn.metrics import average_precision_score, roc_auc_score

DERIVED = ["log_unit_price", "log_price_ratio"]


def duplicates(scores, truth, split="valid"):
    """Rows of a later split whose content already appears in the training months."""
    train, valid = (pd.read_csv(DATA / f"{s}.csv", dtype={"HS6 Code": str}) for s in ("train", split))
    labels, ids = ["Fraud", "Critical Fraud"], ["Declaration ID", *HIGH[:4]]
    content = [c for c in train.columns if c not in [*ids, *labels, "Date"]]
    out = {}
    for name, columns in {
        "all columns except identifiers": [*content, "Date"],
        "all columns except identifiers and date": content,
        "HS6 code, net mass and item price": ["HS6 Code", "Net Mass", "Item Price"],
        "same, zero prices left out": ["HS6 Code", "Net Mass", "Item Price"],
    }.items():
        a, b = (f[columns].astype(str).agg("|".join, axis=1) for f in (train, valid))
        hit = b.isin(set(a)).to_numpy()
        if name.startswith("same"):
            hit &= (valid["Item Price"] > 0).to_numpy()
        share = train.assign(key=a).groupby("key")["Fraud"].mean()
        agree = (b[hit].map(share).round().to_numpy() == truth[hit]).mean() if hit.any() else None
        out[name] = dict(rows=int(hit.sum()), share=float(hit.mean()), fraud_rate=float(truth[hit].mean()) if hit.any() else None,
                         label_agreement_with_training=None if agree is None else float(agree),
                         pr_auc_without_them=average_precision_score(truth[~hit], scores[~hit]))
        if split == "test":
            out[name].update(remaining_rows=int((~hit).sum()), remaining_fraud_rate=float(truth[~hit].mean()),
                             **{f"remaining_precision_top{100 * s:.0f}": top_k(truth[~hit], scores[~hit], s)["precision"] for s in (0.05, 0.10)})
    return out


def test_repeats(out):
    """Same check on the test months. Reads the saved test scores; no model is fitted and nothing is scored."""
    saved, (_, truth) = np.load(out / "jeong_test_scores.npz"), load("test")
    assert np.array_equal(saved["truth"], truth), "the saved scores are not in the order of the test file"
    result = dict(label="post hoc: run after the test set had been scored, on the saved test scores; no model or threshold changed",
                  model="Gradient boosting (chosen model)", reference="training months (1-12)",
                  duplicate_test_rows=duplicates(saved["Gradient_boosting"], truth, "test"))
    (out / "posthoc_test_repeats.json").write_text(json.dumps(result, indent=1))


def paired_bootstrap(out, n=2000):
    saved = np.load(out / "jeong_test_scores.npz")
    truth = saved["truth"].astype(bool)
    pair = {"full": saved["Gradient_boosting"], "identity_free": saved[IDENTITY_FREE.replace(" ", "_")]}
    names = ["precision_top5", "recall_top5", "precision_top10", "recall_top10", "roc_auc", "pr_auc"]

    def measure(y, s):
        down = y[np.argsort(-s, kind="stable")]
        k5, k10 = round(0.05 * len(y)), round(0.10 * len(y))
        return [down[:k5].mean(), down[:k5].sum() / y.sum(), down[:k10].mean(), down[:k10].sum() / y.sum(),
                roc_auc_score(y, s), average_precision_score(y, s)]

    rng, draws = np.random.default_rng(0), np.empty((n, len(names)))
    for i in range(n):
        pick = rng.integers(0, len(truth), len(truth))
        draws[i] = np.subtract(measure(truth[pick], pair["identity_free"][pick]), measure(truth[pick], pair["full"][pick]))
    point = np.subtract(measure(truth, pair["identity_free"]), measure(truth, pair["full"]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return dict(direction="identity-free minus full", resamples=n,
                difference={k: dict(value=p, low=a, high=b) for k, p, a, b in zip(names, point, low, high)})


def main(out):
    _, _, _, v = jeong_data()
    choices = json.loads((out / "choices.json").read_text())["boosting"]
    drop = choices.pop("drop")
    inputs = [c for c in NUMBERS + HIGH + LOW if c not in drop]
    price_mass = ["Net Mass", "Item Price", *DERIVED]
    studies = {
        "main model": inputs,
        "raw price and mass, no derived price features": [c for c in inputs if c not in DERIVED],
        "price and mass features only": price_mass,
        "raw price and mass only": price_mass[:2],
    }
    jobs = [(choices, [c for c in NUMBERS + HIGH + LOW if c not in keep], 0, None) for keep in studies.values()]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        scores = dict(zip(studies, pool.map(validation_scores, jobs)))
    fits = {n: dict(inputs=studies[n], **summary(metrics(v, s, best_f1(v, s)))) for n, s in scores.items()}

    grid = pd.read_csv(out / "jeong_boosting_grid.csv").query("round == 0")
    keys = ["learning_rate", "max_leaf_nodes", "max_iter", "l2_regularization"]
    pairs = grid.pivot(index=keys, columns="indicators", values="pr_auc")
    gap = pairs[True] - pairs[False]
    path = out / "jeong_ablation_and_seeds.csv"
    ablation = pd.read_csv(path)
    ablation[ablation["study"] != "without missing-value indicators"].to_csv(path, index=False)

    result = dict(
        label="post hoc: run after the test set had been scored; the main model is unchanged",
        input_columns=inputs, declaration_id_is_input="Declaration ID" in inputs, date_is_input="Date" in inputs,
        validation_fits=fits, duplicate_validation_rows=duplicates(scores["main model"], v),
        indicators_at_matching_settings=dict(settings=len(gap), mean_pr_auc_with=pairs[True].mean(), mean_pr_auc_without=pairs[False].mean(),
                                             largest_absolute_difference=gap.abs().max()),
        identity_free_against_full_on_test=paired_bootstrap(out),
    )
    (out / "posthoc.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-repeats", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, range(0, 16, 2))
    (test_repeats if args.test_repeats else main)(args.out)
