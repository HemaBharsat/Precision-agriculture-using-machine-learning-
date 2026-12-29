"""Reproduce the crop classification benchmark using only Python 3.10+."""
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

FEATURES = ("N", "P", "K", "temperature", "humidity", "ph", "rainfall")
DATA = Path(__file__).resolve().parent / "Data" / "crop_recommendation.csv"
FOLDS = 5
SEED = 42


def read_rows(path):
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [*FEATURES, "label"]:
            raise ValueError("Unexpected dataset schema")
        for line, row in enumerate(reader, 2):
            values = tuple(float(row[key]) for key in FEATURES)
            label = row["label"].strip()
            if not label or not all(map(math.isfinite, values)) or values in seen:
                raise ValueError(f"Missing label, nonfinite or repeated features at row {line}")
            seen.add(values)
            rows.append((values, label))
    return rows


def stratify(rows):
    by_class = defaultdict(list)
    for row in rows:
        by_class[row[1]].append(row)
    if len(by_class) < 2 or min(map(len, by_class.values())) < FOLDS:
        raise ValueError("Need at least two classes with five examples each")
    rng = random.Random(SEED)
    folds = [[] for _ in range(FOLDS)]
    for label in sorted(by_class):
        samples = by_class[label]
        rng.shuffle(samples)
        for i, sample in enumerate(samples):
            folds[i % FOLDS].append(sample)
    return folds


def fit(train):
    """Estimate priors, means and population variances on training rows only."""
    groups = defaultdict(list)
    for features, label in train:
        groups[label].append(features)
    model = {}
    for label, samples in groups.items():
        params = [(statistics.fmean(column), max(statistics.pvariance(column), 1e-9))
                  for column in zip(*samples)]
        model[label] = (math.log(len(samples) / len(train)), params)
    return model


def predict(model, values, indices):
    def score(label):
        prior, params = model[label]
        for i in indices:
            mean, variance = params[i]
            prior -= 0.5 * (math.log(variance) + (values[i] - mean) ** 2 / variance)
        return prior
    return max(sorted(model), key=score)


def metrics(pairs):
    actual = Counter(y for y, _ in pairs)
    predicted = Counter(p for _, p in pairs)
    hits = Counter(y for y, p in pairs if y == p)
    errors = Counter((y, p) for y, p in pairs if y != p)
    return {
        "correct": sum(hits.values()),
        "accuracy": round(sum(hits.values()) / len(pairs), 6),
        "macro_f1": round(statistics.fmean(
            2 * hits[y] / (actual[y] + predicted[y]) for y in actual
        ), 6),
        "top_errors": [{"actual": y, "predicted": p, "count": n}
                       for (y, p), n in errors.most_common(3)],
    }


def evaluate(rows):
    folds = stratify(rows)
    variants = {"npk_only": range(3), "all_features": range(len(FEATURES))}
    results = {name: [] for name in ["majority", *variants]}
    for i, test in enumerate(folds):
        train = [row for j, fold in enumerate(folds) if j != i for row in fold]
        model = fit(train)
        majority = max(sorted(model), key=lambda label: model[label][0])
        for features, label in test:
            results["majority"].append((label, majority))
            for name, indices in variants.items():
                results[name].append((label, predict(model, features, indices)))
    return {"rows": len(rows), "classes": len(model), "folds": FOLDS, "seed": SEED,
            "results": {name: metrics(pairs) for name, pairs in results.items()}}


if __name__ == "__main__":
    print(json.dumps(evaluate(read_rows(DATA)), indent=2))
