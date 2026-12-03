import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import study


RESULTS = Path(__file__).resolve().parent / "results"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.varieties, cls.source_rows, cls.info = study.load_data()
        cls.pool, cls.test = study.split_data(cls.varieties)

    def test_data_integrity_and_holdout(self):
        self.assertEqual(self.info["arff_sha256"],
                         "b2a4a76a2aedfb8ed415adfc1bfc70b5f202cb00cb72e500766e364c14834014")
        self.assertEqual(self.info["removed_duplicate_rows"], 68)
        self.assertEqual(self.x.shape, (13543, 16))
        self.assertEqual((len(self.pool), len(self.test)), (9480, 4063))
        self.assertEqual(np.intersect1d(self.pool, self.test).size, 0)
        self.assertEqual(np.union1d(self.pool, self.test).size, len(self.x))
        self.assertEqual(np.unique(self.x, axis=0).shape[0], len(self.x))

    def test_all_training_subsets(self):
        saved = json.loads((RESULTS / "training_rows.json").read_text(encoding="utf-8"))
        for target, levels in study.LEVELS.items():
            for seed in study.SEEDS:
                previous_positive = set()
                for n_positive in levels:
                    with self.subTest(target=target, seed=seed, count=n_positive):
                        idx = study.select_training(self.varieties, self.pool, target, n_positive, seed)
                        self.assertEqual(len(set(idx)), study.TRAIN_SIZE)
                        self.assertEqual(np.intersect1d(idx, self.test).size, 0)
                        self.assertTrue(np.isin(idx, self.pool).all())
                        positive = set(idx[self.varieties[idx] == target])
                        self.assertEqual(len(positive), n_positive)
                        self.assertLessEqual(previous_positive, positive)
                        previous_positive = positive
                        self.assertEqual(self.source_rows[idx].tolist(), saved[f"{target}_{n_positive}_{seed}"])

    def test_samplers_and_scaling(self):
        seed = study.SEEDS[0]
        train = study.select_training(self.varieties, self.pool, "BARBUNYA", 20, seed)
        x_train, y_train = self.x[train], (self.varieties[train] == "BARBUNYA").astype(int)
        for method, count in (("rus", 20), ("ros", 3980), ("smote", 3980)):
            with self.subTest(method=method):
                pipeline = study.build_pipeline("LR", method, seed)
                pipeline.fit(x_train, y_train)
                scaler = pipeline.named_steps["scale"]
                sampler = pipeline.named_steps["balance"]
                np.testing.assert_allclose(scaler.mean_, x_train.mean(axis=0), rtol=1e-12)
                balanced_x, labels = sampler.fit_resample(scaler.transform(x_train), y_train)
                self.assertEqual(balanced_x.shape, (2 * count, 16))
                self.assertEqual(np.bincount(labels).tolist(), [count, count])
                self.assertEqual(pipeline.predict_proba(self.x[self.test]).shape, (4063, 2))

    def test_metrics_known_example_and_tied_scores(self):
        result = study.measure(np.array([1, 0, 1, 0]), np.array([.9, .8, .4, .3]))
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertEqual(result["f1"], .5)
        self.assertAlmostEqual(result["ap"], (1 + 2/3) / 2)
        self.assertAlmostEqual(result["roc_auc"], .75)
        tied = study.measure(np.array([1, 0, 0, 0]), np.full(4, .1))
        self.assertEqual((tied["accuracy"], tied["f1"], tied["ap"]), (.75, 0, .25))
        on_boundary = study.measure(np.array([1, 0]), np.array([.5, .49]))
        self.assertEqual((on_boundary["tp"], on_boundary["fn"]), (1, 0))

    def test_export_and_independent_aggregation(self):
        runs = read_csv(RESULTS / "runs.csv")
        summary = read_csv(RESULTS / "summary.csv")
        self.assertEqual((len(runs), len(summary)), (450, 90))
        key_columns = ("target", "n_positive", "model", "method")
        groups = defaultdict(list)
        for entry in runs:
            tn, fp, fn, tp = (int(entry[name]) for name in ("tn", "fp", "fn", "tp"))
            self.assertEqual(tn + fp + fn + tp, len(self.test))
            self.assertEqual(fn + tp, np.count_nonzero(self.varieties[self.test] == entry["target"]))
            self.assertAlmostEqual(float(entry["f1"]), 2 * tp / (2 * tp + fp + fn))
            groups[tuple(entry[k] for k in key_columns)].append(entry)
        for agg in summary:
            key = tuple(agg[k] for k in key_columns)
            group = groups[key]
            self.assertEqual({int(r["seed"]) for r in group}, set(study.SEEDS))
            self.assertEqual(len(group), 5)
            for metric in (*study.METRICS, "tn", "fp", "fn", "tp"):
                values = [float(entry[metric]) for entry in group]
                self.assertAlmostEqual(float(agg[f"{metric}_mean"]), mean(values))
                self.assertAlmostEqual(float(agg[f"{metric}_sd"]), stdev(values))
            bases = {entry["seed"]: entry for entry in groups[key[:-1] + ("base",)]}
            for metric in ("ap", "f1"):
                diffs = [float(entry[metric]) - float(bases[entry["seed"]][metric])
                         for entry in group]
                self.assertAlmostEqual(float(agg[f"delta_{metric}"]), mean(diffs))
                self.assertEqual(int(agg[f"wins_{metric}"]), sum(x > 1e-12 for x in diffs))


if __name__ == "__main__":
    unittest.main()
