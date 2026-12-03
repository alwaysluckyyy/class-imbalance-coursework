"""Controlled comparison of class imbalance treatments on UCI Dry Bean."""

import argparse
import csv
import hashlib
import io
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "dry-bean.zip"
TRAIN_SIZE = 4000
TEST_SHARE = 0.30
SPLIT_SEED = 2026
SEEDS = (11, 29, 47, 71, 101)
THRESHOLD = 0.5
LEVELS = {"BARBUNYA": (20, 40, 100, 200, 400, 800), "BOMBAY": (20, 100, 320)}
MODELS = ("LR", "RF")
METHODS = ("base", "weight", "rus", "ros", "smote")
METRICS = ("accuracy", "precision", "recall", "f1", "balanced", "ap", "roc_auc")
FEATURES = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
    "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
    "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3",
    "ShapeFactor4",
)
EXPECTED_COUNTS = dict(BARBUNYA=1322, BOMBAY=522, CALI=1630, DERMASON=3546,
                       HOROZ=1928, SEKER=2027, SIRA=2636)


def load_data(path=DATA):
    with ZipFile(path) as bundle:
        member, = [name for name in bundle.namelist() if name.lower().endswith(".arff")]
        contents = bundle.read(member)
    source = io.StringIO(contents.decode("utf-8-sig"))
    names = []
    for line in source:
        fields = line.strip().split()
        if fields and fields[0].lower() == "@attribute":
            names.append(fields[1].lower())
        if line.strip().lower() == "@data":
            break
    expected = [name.lower() for name in FEATURES] + ["class"]
    if len(names) != len(expected) or any(
        name != wanted and (name, wanted) != ("aspectratio", "aspectration")
        for name, wanted in zip(names, expected)
    ):
        raise ValueError(f"Unexpected attribute order: {names}")
    rows = [row for row in csv.reader(source) if row and not row[0].startswith("%")]
    x = np.asarray([row[:-1] for row in rows], dtype=np.float64)
    varieties = np.asarray([row[-1].strip() for row in rows])
    if x.shape != (13611, 16) or Counter(varieties) != EXPECTED_COUNTS or not np.isfinite(x).all():
        raise ValueError("Dry Bean feature values or source counts do not match")

    _, first, group = np.unique(x, axis=0, return_index=True, return_inverse=True)
    if np.any(varieties != varieties[first[group]]):
        raise ValueError("Identical feature vectors carry conflicting variety labels")
    kept = np.sort(first)
    metadata = {
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "arff_member": member,
        "arff_sha256": hashlib.sha256(contents).hexdigest(),
        "raw_counts": EXPECTED_COUNTS,
        "unique_counts": dict(sorted(Counter(varieties[kept].tolist()).items())),
        "removed_duplicate_rows": len(rows) - len(kept),
        "features": FEATURES,
    }
    return x[kept], varieties[kept], kept, metadata


def split_data(varieties):
    return train_test_split(
        np.arange(len(varieties)), test_size=TEST_SHARE,
        random_state=SPLIT_SEED, stratify=varieties,
    )


def select_training(varieties, pool, target, n_positive, seed):
    positive = pool[varieties[pool] == target]
    negative = pool[varieties[pool] != target]
    rng = np.random.default_rng(seed)
    if n_positive > len(positive) or TRAIN_SIZE - n_positive >= len(negative):
        raise ValueError("The training pool cannot support this class ratio")
    majority, _ = train_test_split(
        negative, train_size=TRAIN_SIZE - n_positive,
        random_state=seed, stratify=varieties[negative],
    )
    return rng.permutation(np.r_[rng.permutation(positive)[:n_positive], majority])


def build_pipeline(model, method, seed):
    weights = "balanced" if method == "weight" else None
    estimators = {
        "LR": LogisticRegression(C=1.0, solver="lbfgs", max_iter=1500, class_weight=weights),
        "RF": RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=2, max_features="sqrt",
            class_weight=weights, random_state=seed, n_jobs=1,
        ),
    }
    samplers = {
        "rus": RandomUnderSampler(random_state=seed, replacement=False),
        "ros": RandomOverSampler(random_state=seed, shrinkage=None),
        "smote": SMOTE(random_state=seed, k_neighbors=5),
    }
    return Pipeline([
        ("scale", StandardScaler()),
        ("balance", samplers.get(method, "passthrough")),
        ("model", estimators[model]),
    ])


def measure(labels, scores):
    decisions = scores >= THRESHOLD
    tn, fp, fn, tp = (int(value) for value in
                      confusion_matrix(labels, decisions, labels=(0, 1)).ravel())
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced": (recall + tn / (tn + fp)) / 2,
        "ap": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
    }


def run_pair(x, varieties, pool, test, target, n_positive, seed):
    train = select_training(varieties, pool, target, n_positive, seed)
    x_train, y_train = x[train], (varieties[train] == target).astype(int)
    x_test, y_test = x[test], (varieties[test] == target).astype(int)
    outputs, scores_to_plot = [], {}
    for model in MODELS:
        for method in METHODS:
            pipeline = build_pipeline(model, method, seed)
            pipeline.fit(x_train, y_train)
            scores = pipeline.predict_proba(x_test)[:, 1]
            outputs.append({
                "target": target, "n_positive": n_positive, "train_share": n_positive / TRAIN_SIZE,
                "seed": seed, "model": model, "method": method, **measure(y_test, scores),
            })
            if seed == SEEDS[0] and n_positive == LEVELS[target][0]:
                scores_to_plot[f"{target}_{model}_{method}"] = scores
    return outputs, train, scores_to_plot


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in ("target", "n_positive", "train_share", "model", "method"))
        groups.setdefault(key, []).append(row)
    references = {
        (r["target"], r["n_positive"], r["model"], r["seed"]): r
        for r in rows if r["method"] == "base"
    }
    for key, group in groups.items():
        result = dict(zip(("target", "n_positive", "train_share", "model", "method"), key))
        for name in (*METRICS, "tn", "fp", "fn", "tp"):
            values = np.array([row[name] for row in group])
            result[f"{name}_mean"] = float(values.mean())
            result[f"{name}_sd"] = float(values.std(ddof=1))
        for name in ("f1", "ap"):
            differences = np.asarray([
                r[name] - references[(r["target"], r["n_positive"], r["model"], r["seed"])][name]
                for r in group
            ])
            result[f"delta_{name}"] = float(differences.mean())
            result[f"wins_{name}"] = int((differences > 1e-12).sum())
        yield result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    x, varieties, raw_indices, metadata = load_data()
    pool, test = split_data(varieties)
    scenario_keys = [(target, n, seed) for target, levels in LEVELS.items()
                     for n in levels for seed in SEEDS]
    with threadpool_limits(limits=1):
        outputs = Parallel(n_jobs=args.jobs, prefer="threads", verbose=5)(
            delayed(run_pair)(x, varieties, pool, test, *key) for key in scenario_keys
        )
    scores = {"true_" + target: (varieties[test] == target).astype(int) for target in LEVELS}
    all_rows = []
    training_indices = {}
    for (target, n, seed), (rows, train, chart_data) in zip(scenario_keys, outputs):
        all_rows.extend(rows)
        scores.update(chart_data)
        training_indices[f"{target}_{n}_{seed}"] = raw_indices[train].tolist()
    write_csv(out / "runs.csv", all_rows)
    write_csv(out / "summary.csv", list(summarize(all_rows)))
    np.savez_compressed(out / "plot_scores.npz", **scores)
    (out / "training_rows.json").write_text(
        json.dumps(training_indices, separators=(",", ":")), encoding="utf-8",
    )
    metadata.update(
        python=platform.python_version(), system=platform.system(),
        libraries={name: version(name) for name in (
            "numpy", "scipy", "scikit-learn", "imbalanced-learn", "joblib", "threadpoolctl"
        )},
        train_size=TRAIN_SIZE, test_share=TEST_SHARE, split_seed=SPLIT_SEED,
        seeds=SEEDS, levels=LEVELS, threshold=THRESHOLD,
        pool_counts=dict(sorted(Counter(varieties[pool].tolist()).items())),
        test_counts=dict(sorted(Counter(varieties[test].tolist()).items())),
        test_source_rows=raw_indices[test].tolist(), runs=len(all_rows),
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{len(all_rows)} test runs, {len(test)} fixed test rows")


if __name__ == "__main__":
    main()
