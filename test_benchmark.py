import unittest
from benchmark import DATA, evaluate, metrics, read_rows, stratify


class BenchmarkTests(unittest.TestCase):
    def test_partition(self):
        rows = read_rows(DATA)
        folds = stratify(rows)
        self.assertEqual(folds, stratify(rows))
        self.assertCountEqual(rows, [r for fold in folds for r in fold])
        self.assertTrue(all(len(set(y for _, y in fold)) == 22 for fold in folds))

    def test_missing_prediction_class_counts_as_zero(self):
        self.assertEqual(metrics([("a", "a"), ("b", "a")])["macro_f1"], 0.333333)

    def test_snapshot(self):
        report = evaluate(read_rows(DATA))
        self.assertEqual(report["rows"], 2200)
        self.assertEqual([r["correct"] for r in report["results"].values()],
                         [100, 1393, 2189])
