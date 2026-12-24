"""Model quality on the project's synthetic data and on the Jeong et al. dataset.

Usage: models.py {tune,refine,test,speed} --out DIR
`tune` and `refine` use training and validation data only and write choices.json.
`refine` extends the boosting grid, then runs the ablation, seed and shuffled-label checks.
`test` scores each test set once, and refuses to run again.
"""

import argparse
import functools
import hashlib
import json
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from model import Detector, features, generate
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score, cohen_kappa_score, confusion_matrix, ndcg_score, precision_recall_curve, roc_auc_score,
)
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

DATA = Path(__file__).resolve().parent / ".work/jeong"
SHA256 = dict(
    train="ecec832d94f9f01e49a76884102c8d346945b61cf26b36ca75fea1a703a3cec5",
    valid="ad012c2da5ec025e6676466f10535309028ec0963b6a135215fbb07de79ac7de",
    test="618b81fca639119e40dfdb55dfa7f07822b7bd5abdcdb66fc8d02d71ebbba98e",
)
TRAIN, TEST, VALID = (734, 12000), (735, 10000), (736, 10000)
LABELS = ["Fraud", "Critical Fraud"]
HIGH = ["Declarant ID", "Importer ID", "Seller ID", "Courier ID", "HS6 Code"]
LOW = ["Office ID", "Process Type", "Import Type", "Import Use", "Payment Type", "Mode of Transport", "Country of Departure",
       "Country of Origin", "Tax Type", "Country of Origin Indicator"]
MISSING = ["mass_missing", "price_missing"]
NUMBERS = ["Tax Rate", "Net Mass", "Item Price", "log_unit_price", "log_price_ratio", *MISSING]
GROUPS = {"trader identities": HIGH[:4], "product code": ["HS6 Code"], "reference price": ["log_price_ratio"],
          "price and mass": NUMBERS[1:], "missing-value indicators": MISSING, "countries": ["Country of Departure", "Country of Origin"],
          "tax": ["Tax Rate", "Tax Type"], "customs procedure": LOW[:6] + ["Country of Origin Indicator"]}


# --------------------------------------------------------------------- metrics


def top_k(truth, score, share):
    k = max(1, round(len(truth) * share))
    hits = truth[np.argsort(-score, kind="stable")[:k]].sum()
    return dict(inspected=k, found=int(hits), precision=hits / k, recall=hits / truth.sum(), lift=hits / k / truth.mean(),
                inspections_per_anomaly=k / hits if hits else None)


def metrics(truth, score, threshold):
    truth = np.asarray(truth, bool)
    tn, fp, fn, tp = map(float, confusion_matrix(truth, score >= threshold, labels=[False, True]).ravel())
    ratio = lambda a, b: a / b if b else None  # noqa: E731
    p, r, s, npv = ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(tn, tn + fp), ratio(tn, tn + fn)
    f = lambda b: ratio((1 + b * b) * tp, (1 + b * b) * tp + b * b * fn + fp)  # noqa: E731
    mcc = ratio(tp * tn - fp * fn, ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5)
    return dict(
        n=len(truth), positives=int(truth.sum()), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold),
        accuracy=(tp + tn) / len(truth), majority_class_accuracy=1 - truth.mean(), balanced_accuracy=(r + s) / 2,
        precision=p, recall=r, specificity=s, npv=npv, fpr=1 - s, fnr=1 - r, fdr=None if p is None else 1 - p,
        f05=f(0.5), f1=f(1), f2=f(2), g_mean=(r * s) ** 0.5, mcc=mcc, kappa=cohen_kappa_score(truth, score >= threshold),
        roc_auc=roc_auc_score(truth, score), partial_auc_fpr10_standardized=roc_auc_score(truth, score, max_fpr=0.1),
        pr_auc=average_precision_score(truth, score), pr_auc_of_random_ranking=truth.mean(),
        ndcg=ndcg_score([truth.astype(int)], [score]), inspections_per_detected_anomaly=ratio(tp + fp, tp),
        top={f"{round(100 * k)}%": top_k(truth, score, k) for k in (0.05, 0.10, 0.01, 0.04)},
    )


SHORT = ["precision", "recall", "f1", "f2", "specificity", "balanced_accuracy", "mcc", "roc_auc", "pr_auc"]


TOP = ["precision_top5", "recall_top5", "precision_top10", "recall_top10"]


def flag_everything(truth):
    """Reference that inspects every declaration. It has no ranking, so a 5% or 10% inspection is a random draw."""
    p = float(np.mean(truth))
    top = {name: dict(precision=p, recall=share, lift=1.0) for name, share in (("5%", 0.05), ("10%", 0.10))}
    return dict(n=len(truth), positives=int(np.sum(truth)), precision=p, recall=1.0, specificity=0.0, f1=2 * p / (1 + p), mcc=None,
                roc_auc=0.5, pr_auc=p, top=top, top_is_expected_value_of_random_selection=True)


def fast(truth, score, threshold):
    """The subset of metrics used inside the bootstrap."""
    flag = score >= threshold
    tp, fp = float((flag & truth).sum()), float((flag & ~truth).sum())
    fn, tn = truth.sum() - tp, (~truth).sum() - fp
    r, s = tp / (tp + fn), tn / (tn + fp)
    order = np.argsort(score, kind="stable")
    ranked = truth[order]
    below = np.cumsum(~ranked)
    auc = below[ranked].sum() / (truth.sum() * (~truth).sum())
    down = ranked[::-1]
    ap = (np.cumsum(down)[down] / (np.flatnonzero(down) + 1)).mean()
    top = []
    for share in (0.05, 0.10):
        k = round(len(truth) * share)
        top += [down[:k].mean(), down[:k].sum() / truth.sum()]
    return [tp / max(tp + fp, 1), r, tp / (tp + (fp + fn) / 2), 5 * tp / (5 * tp + 4 * fn + fp), s, (r + s) / 2,
            (tp * tn - fp * fn) / max(((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5, 1e-9), auc, ap, *top]


def bootstrap(truth, scores, thresholds, reference, n=2000):
    """Percentile intervals, plus paired differences of every model against `reference`."""
    rng, truth = np.random.default_rng(0), np.asarray(truth, bool)
    draws = {name: np.empty((n, len(SHORT + TOP))) for name in scores}
    for i in range(n):
        pick = rng.integers(0, len(truth), len(truth))
        for name, score in scores.items():
            draws[name][i] = fast(truth[pick], score[pick], thresholds[name])
    ci = lambda a: dict(zip(SHORT + TOP, np.percentile(a, [2.5, 97.5], axis=0).T.tolist()))  # noqa: E731
    return dict(intervals={k: ci(v) for k, v in draws.items()},
                difference_from_reference={k: ci(v - draws[reference]) for k, v in draws.items() if k != reference}, reference=reference)


def best_f1(truth, score):
    p, r, t = precision_recall_curve(truth, score)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f)])


def agreement(flags):
    a, b = flags.values()
    return dict(both=int((a & b).sum()), only_first=int((a & ~b).sum()), only_second=int((~a & b).sum()), neither=int((~a & ~b).sum()),
                kappa=cohen_kappa_score(a, b), jaccard=float((a & b).sum() / (a | b).sum()))


# --------------------------------------------------------------- Jeong dataset


def load(split):
    path = DATA / f"{split}.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[split], f"{path} differs from the pinned release"
    frame = pd.read_csv(path, dtype={"HS6 Code": str})
    return frame.drop(columns=LABELS), frame["Fraud"].to_numpy(bool)


class Prices:
    """Reference price per kilogram: training median of the product code, else of its HS4, HS2 or the whole set.

    A zero mass or price is treated as missing. It gives no unit price and takes no part in the medians.
    """

    def __init__(self, train, minimum=5):
        unit, code = self.unit(train), train["HS6 Code"]
        self.levels = []
        for digits in (6, 4, 2):
            g = unit.groupby(code.str[:digits]).agg(["median", "count"])
            self.levels.append((digits, g.loc[g["count"] >= minimum, "median"]))
        self.default = unit.median()

    @staticmethod
    def unit(frame):
        return np.log(frame["Item Price"].where(frame["Item Price"] > 0) / frame["Net Mass"].where(frame["Net Mass"] > 0))

    def add(self, frame):
        reference = pd.Series(np.nan, index=frame.index)
        for digits, medians in self.levels:
            reference = reference.fillna(frame["HS6 Code"].str[:digits].map(medians))
        unit = self.unit(frame)
        mass, price = (frame[c].where(frame[c] > 0) for c in ("Net Mass", "Item Price"))
        return frame.assign(**{"Net Mass": mass, "Item Price": price}, log_mass=np.log(mass), log_unit_price=unit,
                            log_price_ratio=unit - reference.fillna(self.default),
                            mass_missing=mass.isna().astype(float), price_missing=price.isna().astype(float))


def missing_counts(frame):
    mass, price = frame["Net Mass"] <= 0, frame["Item Price"] <= 0
    return dict(rows=len(frame), zero_mass=int(mass.sum()), zero_price=int(price.sum()), both=int((mass & price).sum()), either=int((mass | price).sum()))


class Robust:
    """The project's baseline: largest distance from the training median in scaled MAD units.

    A missing value adds no distance. An indicator is impossible here because its MAD is zero.
    """

    def __init__(self, x):
        self.center = np.nanmedian(x, axis=0)
        self.scale = np.maximum(np.nanmedian(abs(x - self.center), axis=0) * 1.4826, 1e-9)

    def score(self, x):
        return np.max(np.nan_to_num(abs((x - self.center) / self.scale), nan=0.0), axis=1)


class Boosting:
    def __init__(self, train, truth, drop=(), seed=0, **params):
        self.high = [c for c in HIGH if c not in drop]
        self.low = [c for c in LOW if c not in drop]
        self.numbers = [c for c in NUMBERS if c not in drop]
        self.target = TargetEncoder(random_state=seed, target_type="binary") if self.high else None
        self.ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan) if self.low else None
        parts = [train[self.numbers].to_numpy(float)]
        if self.high:  # fit_transform cross-fits, so a row never sees its own label
            parts.append(self.target.fit_transform(train[self.high].fillna("none").astype(str), truth))
        if self.low:
            parts.append(self.ordinal.fit_transform(train[self.low].astype(str)))
        x = np.hstack(parts)
        categorical = [False] * (len(self.numbers) + len(self.high)) + [True] * len(self.low)
        self.model = HistGradientBoostingClassifier(categorical_features=categorical, early_stopping=False, random_state=seed, **params).fit(x, truth)

    def matrix(self, frame):
        parts = [frame[self.numbers].to_numpy(float)]
        if self.high:
            parts.append(self.target.transform(frame[self.high].fillna("none").astype(str)))
        if self.low:
            parts.append(self.ordinal.transform(frame[self.low].astype(str)))
        return np.hstack(parts)

    def score(self, frame):
        return self.model.predict_proba(self.matrix(frame))[:, 1]


PRICE = ["log_price_ratio", "log_mass"]


def price_inputs(frame, indicators=False):
    return frame[PRICE + MISSING * indicators].to_numpy(float)


NAMES = ["Isolation Forest", "Robust z-score"]


def synthetic(spec):
    frame = generate(spec[1], np.random.default_rng(spec[0]), 0.04)
    return frame, frame.injected.to_numpy(bool)


def summary(m):
    return {k: m[k] for k in [*SHORT, "tp", "fp", "fn"]} | {
        f"{q}_top{k}": m["top"][f"{k}%"][q] for k in (5, 10, 4) for q in ("precision", "recall", "lift")}


def tune(out):
    result = {}
    # Project data: deployed settings, then sweeps, on a validation sample with its own seed.
    frame, truth = synthetic(VALID)
    x = features(frame)
    detector = Detector(*TRAIN)
    scores = detector.score(x)
    result["synthetic_validation"] = {n: metrics(truth, scores[:, i], detector.thresholds[i]) for i, n in enumerate(NAMES)}
    sweeps = []
    for name, values, build in [
        ("trees", [8, 16, 32, 64, 128, 256], lambda v: Detector(*TRAIN, trees=v)),
        ("training_rows", [500, 2000, 6000, 12000, 50000], lambda v: Detector(TRAIN[0], v)),
        ("training_contamination", [0.0, 0.01, 0.04, 0.08, 0.15], None),
        ("review_rate", [0.01, 0.02, 0.04, 0.08, 0.15], None),
        ("subsample", [64, 128, 256, 512, 1024], None),
    ]:
        for v in values:
            if name == "review_rate":  # same model, different threshold
                s, t = scores, np.quantile(detector.score(features(synthetic(TRAIN)[0])), 1 - v, axis=0)
            elif name == "training_contamination":  # threshold stays at the 96th percentile
                train = features(generate(TRAIN[1], np.random.default_rng(TRAIN[0]), v))
                forest, robust = IsolationForest(n_estimators=32, random_state=TRAIN[0]).fit(train), Robust(train)
                both = lambda z: np.column_stack([-forest.score_samples(z), robust.score(z)])  # noqa: E731
                s, t = both(x), np.quantile(both(train), 0.96, axis=0)
            elif name == "subsample":
                train = features(synthetic(TRAIN)[0])
                forest = IsolationForest(n_estimators=32, max_samples=v, random_state=TRAIN[0]).fit(train)
                s = np.column_stack([-forest.score_samples(x), scores[:, 1]])
                t = np.array([np.quantile(-forest.score_samples(train), 0.96), detector.thresholds[1]])
            else:
                d = build(v)
                s, t = d.score(x), d.thresholds
            sweeps += [dict(sweep=name, value=v, model=n, **summary(metrics(truth, s[:, i], t[i]))) for i, n in enumerate(NAMES)]
    for label, keep in {"all three": [0, 1, 2], "no unit price": [1, 2], "no freight": [0, 2], "no weight": [0, 1]}.items():
        train = features(synthetic(TRAIN)[0])[:, keep]
        forest, robust = IsolationForest(n_estimators=32, random_state=TRAIN[0]).fit(train), Robust(train)
        for n, f in zip(NAMES, (lambda z: -forest.score_samples(z), robust.score)):
            sweeps.append(dict(sweep="features", value=label, model=n, **summary(metrics(truth, f(x[:, keep]), np.quantile(f(train), 0.96)))))
    for i in range(10):  # fresh training and evaluation samples, never the test seed
        d = Detector(1000 + i)
        sample, t = synthetic((2000 + i, 10000))
        s = d.score(features(sample))
        sweeps += [dict(sweep="seed", value=i, model=n, **summary(metrics(t, s[:, j], d.thresholds[j]))) for j, n in enumerate(NAMES)]
    pd.DataFrame(sweeps).to_csv(out / "synthetic_sweeps.csv", index=False)

    # Jeong et al.: training months for fitting, validation months for every choice.
    (train, y), (valid, v) = load("train"), load("valid")
    result["jeong_missing"] = dict(train=missing_counts(train), valid=missing_counts(valid))
    prices = Prices(train)
    train, valid = prices.add(train), prices.add(valid)
    rows, best = [], None
    for rate, leaves, rounds, l2, indicators in product([0.03, 0.1], [15, 31, 63], [100, 300], [0.0, 10.0], [False, True]):
        params = dict(learning_rate=rate, max_leaf_nodes=leaves, max_iter=rounds, l2_regularization=l2)
        params["drop"] = [] if indicators else MISSING
        s = Boosting(train, y, **params).score(valid)
        rows.append(dict(params, drop=None, indicators=indicators, pr_auc=average_precision_score(v, s), roc_auc=roc_auc_score(v, s)))
        if best is None or rows[-1]["pr_auc"] > best[0]:
            best = (rows[-1]["pr_auc"], params, s)
    pd.DataFrame(rows).drop(columns="drop").to_csv(out / "jeong_boosting_grid.csv", index=False)
    params = best[1]
    # The forest handles missing values itself. Ten seeds decide whether the indicators help it.
    trials = {i: [average_precision_score(v, -IsolationForest(n_estimators=32, random_state=seed).fit(price_inputs(train, i)).score_samples(price_inputs(valid, i)))
                  for seed in range(10)] for i in (False, True)}
    indicators = bool(np.mean(trials[True]) > np.mean(trials[False]))
    result["jeong_forest_indicators"] = dict(without=trials[False], with_indicators=trials[True], chosen=indicators)
    a, b = price_inputs(train, indicators), price_inputs(valid, indicators)
    forest, robust = IsolationForest(n_estimators=32, random_state=TRAIN[0]).fit(a), Robust(price_inputs(train))
    s = {NAMES[0]: -forest.score_samples(b), NAMES[1]: robust.score(price_inputs(valid)), "Gradient boosting": best[2]}
    thresholds = {n: best_f1(v, q) for n, q in s.items()}
    result["jeong_validation"] = {n: metrics(v, q, thresholds[n]) for n, q in s.items()}
    extra = []
    for label, columns in GROUPS.items():
        q = Boosting(train, y, **dict(params, drop=[*params["drop"], *columns])).score(valid)
        extra.append(dict(study="without " + label, model="Gradient boosting", **summary(metrics(v, q, best_f1(v, q)))))
    for seed in range(10):
        q = Boosting(train, y, seed=seed, **params).score(valid)
        extra.append(dict(study=f"seed {seed}", model="Gradient boosting", **summary(metrics(v, q, best_f1(v, q)))))
        q = -IsolationForest(n_estimators=32, random_state=seed).fit(a).score_samples(b)
        extra.append(dict(study=f"seed {seed}", model=NAMES[0], **summary(metrics(v, q, best_f1(v, q)))))
    pd.DataFrame(extra).to_csv(out / "jeong_ablation_and_seeds.csv", index=False)
    result["choices"] = dict(boosting=params, forest_indicators=indicators, thresholds=thresholds)
    (out / "validation.json").write_text(json.dumps(result, indent=1))
    (out / "choices.json").write_text(json.dumps(result["choices"], indent=1))


IDENTITY_FREE = "Gradient boosting without trader identities"
NOTES = [
    "Precision, recall and lift at 5% and 10% inspection are the main Jeong metrics. Best-F1 thresholds are secondary.",
    "On the Jeong data the unsupervised detectors rank below random on validation. Their scores are not inverted.",
    "That result holds for this synthetic dataset. It says nothing about real customs data.",
    "No claim of beating Jeong et al.: features, tuning and the portion of the split used may differ.",
]


@functools.cache
def jeong_data():
    (train, y), (valid, v) = load("train"), load("valid")
    prices = Prices(train)
    return prices.add(train), y, prices.add(valid), v


def validation_scores(job):
    """Fit one boosting model on the training months and score the validation months. Runs in a worker process."""
    params, drop, seed, shuffle = job
    train, y, valid, _ = jeong_data()
    if shuffle is not None:
        y = np.random.default_rng(shuffle).permutation(y)
    return Boosting(train, y, seed=seed, drop=tuple(drop), **params).score(valid)


def refine(out):
    if (out / "test.json").exists():
        raise SystemExit("The test set was already scored, so no choice may change.")
    _, _, _, v = jeong_data()
    result, choices = (json.loads((out / f"{f}.json").read_text()) for f in ("validation", "choices"))
    axes = ["learning_rate", "max_leaf_nodes", "max_iter"]
    drop = choices["boosting"].pop("drop")
    grid = pd.read_csv(out / "jeong_boosting_grid.csv")
    if "round" not in grid:
        grid.insert(0, "round", 0)
    first = grid[grid["round"] == 0]
    log = first.to_dict("records")
    seen = {(*(r[a] for a in axes), r["l2_regularization"]) for r in log}
    best = max(log, key=lambda r: r["pr_auc"])
    steps = []
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        while True:
            edge = [a for a in axes if best[a] == max(r[a] for r in log)]
            if not edge:
                reason = "the best setting is inside the grid"
                break
            if steps and steps[-1]["gain"] < 0.005:
                reason = "the last extension gained less than 0.005 PR-AUC"
                break
            options = [[best[a], 2 * best[a]] if a in edge else [best[a]] for a in axes]
            jobs = [dict(zip([*axes, "l2_regularization"], c)) for c in product(*options, [0.0, 10.0]) if c not in seen]
            seen |= {tuple(j.values()) for j in jobs}
            for job, s in zip(jobs, pool.map(validation_scores, [(j, drop, 0, None) for j in jobs])):
                log.append(dict(job, round=len(steps) + 1, indicators=False, pr_auc=average_precision_score(v, s), roc_auc=roc_auc_score(v, s)))
            new = max(log, key=lambda r: r["pr_auc"])
            steps.append(dict(round=len(steps) + 1, extended=edge, fits=len(jobs), gain=new["pr_auc"] - best["pr_auc"], best={a: new[a] for a in [*axes, "l2_regularization", "pr_auc"]}))
            print(steps[-1], flush=True)
            best = new
            pd.DataFrame(log).to_csv(out / "jeong_boosting_grid.csv", index=False)
        params = {a: best[a] for a in [*axes, "l2_regularization"]}
        params |= {a: int(params[a]) for a in axes[1:]}
        jobs = {"chosen model": (params, drop, 0, None)}
        jobs |= {f"without {g}": (params, [*drop, *c], 0, None) for g, c in GROUPS.items()}
        jobs |= {f"seed {i}": (params, drop, i, None) for i in range(10)}
        jobs |= {f"shuffled training labels {i}": (params, drop, 0, 100 + i) for i in range(5)}
        scores = dict(zip(jobs, pool.map(validation_scores, jobs.values())))
    # Results of the Isolation Forest seeds do not depend on the boosting grid and are kept.
    kept = pd.read_csv(out / "jeong_ablation_and_seeds.csv")
    train, _, valid, _ = jeong_data()
    rows = [dict(study=k, model="Gradient boosting", **summary(metrics(v, s, best_f1(v, s)))) for k, s in scores.items()]
    for i in range(10):
        a, b = (price_inputs(f, choices["forest_indicators"]) for f in (train, valid))
        s = -IsolationForest(n_estimators=32, random_state=i).fit(a).score_samples(b)
        rows.append(dict(study=f"seed {i}", model=NAMES[0], **summary(metrics(v, s, best_f1(v, s)))))
    before = kept[kept.model == NAMES[0]].set_index("study").pr_auc
    assert all(abs(before[r["study"]] - r["pr_auc"]) < 1e-12 for r in rows if r["model"] == NAMES[0]), "Isolation Forest results changed"
    pd.DataFrame(rows).to_csv(out / "jeong_ablation_and_seeds.csv", index=False)
    shuffled = [(r["pr_auc"], r["roc_auc"]) for r in rows if r["study"].startswith("shuffled")]
    pr, roc = np.mean(shuffled, axis=0)
    # Limits were fixed before the run.
    passed = bool(abs(pr - v.mean()) < 0.02 and abs(roc - 0.5) < 0.03)
    result["jeong_shuffled_labels"] = dict(pr_auc=[a for a, _ in shuffled], roc_auc=[b for _, b in shuffled], mean_pr_auc=pr, mean_roc_auc=roc,
                                           validation_fraud_rate=v.mean(), rule="|mean PR-AUC - fraud rate| < 0.02 and |mean ROC-AUC - 0.5| < 0.03", passed=passed)
    result["jeong_grid_extension"] = dict(steps=steps, stopped_because=reason, combinations_logged=len(log))
    final = {"Gradient boosting": scores["chosen model"], IDENTITY_FREE: scores["without trader identities"]}
    a, b = (price_inputs(f, choices["forest_indicators"]) for f in (train, valid))
    final = {NAMES[0]: -IsolationForest(n_estimators=32, random_state=TRAIN[0]).fit(a).score_samples(b),
             NAMES[1]: Robust(price_inputs(train)).score(price_inputs(valid))} | final
    thresholds = {n: best_f1(v, s) for n, s in final.items()}
    result["jeong_validation"] = {n: metrics(v, s, thresholds[n]) for n, s in final.items()} | {"Flag everything": flag_everything(v)}
    result["notes"] = NOTES
    result["choices"] = dict(boosting=dict(params, drop=drop), forest_indicators=choices["forest_indicators"], thresholds=thresholds)
    (out / "validation.json").write_text(json.dumps(result, indent=1))
    (out / "choices.json").write_text(json.dumps(result["choices"], indent=1))
    print("shuffled labels:", result["jeong_shuffled_labels"], "stopped:", reason)


def test(out):
    if not json.loads((out / "validation.json").read_text()).get("jeong_shuffled_labels", {}).get("passed"):
        raise SystemExit("The shuffled-label check has not passed.")
    target = out / "test.json"
    if target.exists():
        raise SystemExit("The test sets were already scored once. Refusing to score them again.")
    choices, result = json.loads((out / "choices.json").read_text()), {}
    frame, truth = synthetic(TEST)
    detector = Detector(*TRAIN)
    both = detector.score(features(frame))
    s = {n: both[:, i] for i, n in enumerate(NAMES)}
    t = dict(zip(NAMES, detector.thresholds))
    recall = [
        dict(model=n, type=kind, injected=int(m.sum()), detected=int((s[n][m] >= t[n]).sum()), recall=float((s[n][m] >= t[n]).mean()))
        for n in NAMES for kind in frame.anomaly_type.unique() if kind != "Routine" for m in [(frame.anomaly_type == kind).to_numpy()]
    ]
    result["synthetic"] = dict(metrics={n: metrics(truth, s[n], t[n]) for n in NAMES}, recall_by_type=recall,
                               agreement=agreement({n: s[n] >= t[n] for n in NAMES}), bootstrap=bootstrap(truth, s, t, NAMES[1]))
    np.savez_compressed(out / "synthetic_test_scores.npz", truth=truth, **{n.replace(" ", "_"): q for n, q in s.items()})

    (train, y), (frame, truth) = load("train"), load("test")
    critical = pd.read_csv(DATA / "test.csv", usecols=["Critical Fraud"])["Critical Fraud"].to_numpy()
    result["jeong_missing"] = dict(test=missing_counts(frame))
    prices, indicators = Prices(train), choices["forest_indicators"]
    train, frame = prices.add(train), prices.add(frame)
    s = {NAMES[0]: -IsolationForest(n_estimators=32, random_state=TRAIN[0]).fit(price_inputs(train, indicators)).score_samples(price_inputs(frame, indicators)),
         NAMES[1]: Robust(price_inputs(train)).score(price_inputs(frame)),
         "Gradient boosting": Boosting(train, y, **choices["boosting"]).score(frame),
         IDENTITY_FREE: Boosting(train, y, **dict(choices["boosting"], drop=[*choices["boosting"]["drop"], *HIGH[:4]])).score(frame)}
    t = choices["thresholds"]
    recall = [dict(model=n, type=label, cases=int(m.sum()), detected=int((s[n][m] >= t[n]).sum()), recall=float((s[n][m] >= t[n]).mean()))
              for n in s for label, m in [("Fraud, not critical", critical == 1), ("Critical fraud", critical == 2)]]
    result["notes"] = NOTES
    result["jeong"] = dict(metrics={n: metrics(truth, s[n], t[n]) for n in s} | {"Flag everything": flag_everything(truth)}, recall_by_type=recall,
                           agreement=agreement({n: s[n] >= t[n] for n in NAMES}), bootstrap=bootstrap(truth, s, t, NAMES[1]))
    np.savez_compressed(out / "jeong_test_scores.npz", truth=truth, **{n.replace(" ", "_"): q for n, q in s.items()})
    target.write_text(json.dumps(result, indent=1))


def speed(out):
    """Training time, serialized size and scoring time, one thread, 10 repetitions."""
    choices = json.loads((out / "choices.json").read_text())
    params, indicators = choices["boosting"], choices["forest_indicators"]
    x_train, x = features(synthetic(TRAIN)[0]), features(generate(100_000, np.random.default_rng(VALID[0])))
    (train, y), (valid, _) = load("train"), load("valid")
    prices = Prices(train)
    train, valid = prices.add(train), prices.add(valid)
    a, b = price_inputs(train), price_inputs(valid)
    c, d = price_inputs(train, indicators), price_inputs(valid, indicators)
    cases = {
        ("synthetic", NAMES[0]): (lambda: IsolationForest(n_estimators=32, random_state=734).fit(x_train), lambda m, z: -m.score_samples(z), x),
        ("synthetic", NAMES[1]): (lambda: Robust(x_train), lambda m, z: m.score(z), x),
        ("jeong", NAMES[0]): (lambda: IsolationForest(n_estimators=32, random_state=734).fit(c), lambda m, z: -m.score_samples(z), d),
        ("jeong", NAMES[1]): (lambda: Robust(a), lambda m, z: m.score(z), b),
        ("jeong", "Gradient boosting"): (lambda: Boosting(train, y, **params), lambda m, z: m.score(z), valid),
    }
    rows = []
    for (data, name), (fit, score, z) in cases.items():
        for rep in range(11):
            start = time.perf_counter()
            model = fit()
            trained = time.perf_counter() - start
            row = dict(dataset=data, model=name, rep=rep, warmup=rep == 0, training_rows=len(x_train if data == "synthetic" else a), training_s=trained,
                       size_bytes=len(pickle.dumps(model)))
            for n in (1000, len(z)):
                start = time.perf_counter()
                score(model, z[:n])
                row["ms_per_1000_rows_batch_" + ("1000" if n == 1000 else "full")] = 1e6 * (time.perf_counter() - start) / n
            rows.append(dict(row, full_batch_rows=len(z)))
    pd.DataFrame(rows).to_csv(out / "model_speed.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["tune", "refine", "test", "speed"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "speed" and Path("/sys/class/power_supply/ACAD/online").read_text().strip() != "1":
        raise SystemExit("Stopped: the laptop is on battery")
    args.out.mkdir(parents=True, exist_ok=True)
    # Quality does not depend on speed, so only the speed measurement is limited to one core.
    os.sched_setaffinity(0, [0] if args.action == "speed" else range(0, 16, 2))
    globals()[args.action](args.out)
