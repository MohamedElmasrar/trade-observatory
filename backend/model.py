import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

PRODUCTS = np.array(
    ["Coffee", "Cotton fabric", "Olive oil", "Copper wire", "Solar modules"]
)
PRICES = np.array([5.4, 8.2, 6.7, 10.4, 23.5])
ORIGINS = np.array(["Brazil", "India", "Spain", "Chile", "China"])
PORTS = np.array(["Tanger Med", "Casablanca", "Agadir"])


ANOMALIES = np.array(["Undervaluation", "Overvaluation", "Inflated freight"])


def expected_freight(kg):
    return 160 + 0.247 * kg


def generate(n, rng, rate=0.04, offset=0):
    product = rng.integers(0, len(PRODUCTS), n)
    origin = np.where(rng.random(n) < 0.68, product, rng.integers(0, 5, n))
    weight = np.maximum(1, rng.lognormal(7.5, 0.9, n))
    value = weight * PRICES[product] * rng.lognormal(0, 0.32, n)
    freight = 160 + weight * rng.lognormal(-1.4, 0.42, n)
    anomaly = rng.random(n) < rate
    kind = rng.integers(0, 3, n)
    factor = rng.uniform(1.6, 7, n)
    value[anomaly & (kind == 0)] /= factor[anomaly & (kind == 0)]
    value[anomaly & (kind == 1)] *= factor[anomaly & (kind == 1)]
    freight[anomaly & (kind == 2)] *= factor[anomaly & (kind == 2)]
    return pd.DataFrame(
        {
            "id": np.arange(offset + 1, offset + n + 1),
            "day": rng.integers(0, 365, n),
            "product": product,
            "origin": origin,
            "port": rng.integers(0, 3, n),
            "kg": weight.round(2),
            "usd": value.round(2),
            "freight": freight.round(2),
            "injected": anomaly,
            "anomaly_type": np.where(anomaly, ANOMALIES[kind], "Routine"),
            "injection_factor": np.where(anomaly, factor, 1.0),
        }
    )


def features(frame):
    kg = frame.kg.to_numpy()
    return np.column_stack(
        [
            np.log(frame.usd / kg / PRICES[frame["product"]]),
            np.log(frame.freight / expected_freight(kg)),
            np.log(kg),
        ]
    )


class Detector:
    def __init__(self, seed=734, train_size=12000, rate=0.04, trees=32):
        self.train_seed = seed
        self.train_size = train_size
        self.rate = rate
        x = features(generate(train_size, np.random.default_rng(seed), rate))
        self.forest = IsolationForest(n_estimators=trees, random_state=seed).fit(x)
        self.center = np.median(x, axis=0)
        self.scale = np.maximum(np.median(abs(x - self.center), axis=0) * 1.4826, 1e-9)
        self.thresholds = np.quantile(self.score(x), 1 - rate, axis=0)

    def score(self, x):
        return np.column_stack(
            [
                -self.forest.score_samples(x),
                np.max(abs((x - self.center) / self.scale), axis=1),
            ]
        )

    def evaluate(self, seed=735, size=10000, rate=0.04, breakdown=False):
        if seed == self.train_seed:
            raise ValueError("Training and held-out evaluation require distinct seeds")
        test = generate(size, np.random.default_rng(seed), rate)
        truth = test.injected
        rows = []
        for i, score in enumerate(self.score(features(test)).T):
            pred = score >= self.thresholds[i]
            model = ["Isolation Forest", "Robust z-score"][i]
            if breakdown:
                for kind in ANOMALIES:
                    subset = test.anomaly_type == kind
                    for band, mask in [
                        ("All factors", subset),
                        ("Below 3×", subset & (test.injection_factor < 3)),
                        ("3× and above", subset & (test.injection_factor >= 3)),
                    ]:
                        total = int(mask.sum())
                        detected = int((pred & mask).sum())
                        rows.append(
                            {
                                "model": model,
                                "anomaly_type": kind,
                                "magnitude": band,
                                "injected": total,
                                "detected": detected,
                                "missed": total - detected,
                                "recall": detected / total if total else None,
                            }
                        )
                continue
            p, r, f, _ = precision_recall_fscore_support(
                truth, pred, average="binary", zero_division=0
            )
            tn, fp, fn, tp = (
                confusion_matrix(truth, pred, labels=[False, True]).ravel().tolist()
            )
            rows.append(
                {
                    "model": model,
                    "precision": p,
                    "recall": r,
                    "f1": f,
                    "roc_auc": roc_auc_score(truth, score),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "threshold": self.thresholds[i],
                    "train_seed": self.train_seed,
                    "train_size": self.train_size,
                    "train_rate": self.rate,
                    "trees": self.forest.n_estimators,
                    "test_rate": rate,
                    "test_seed": seed,
                    "test_size": size,
                }
            )
        return rows
