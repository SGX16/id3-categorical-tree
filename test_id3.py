import unittest
import pandas as pd
from id3 import DTree, sample


class TestTree(unittest.TestCase):
    def test_information(self):
        data = sample().to_numpy()
        self.assertAlmostEqual(DTree.calc_ent(data), 1)
        self.assertAlmostEqual(DTree().cond_ent(data, 0), 1 / 3)

    def test_recursive_split(self):
        model = DTree()
        tree = model.fit(sample())
        self.assertEqual(tree.feature_name, "sky")
        self.assertEqual(tree.tree["sun"].feature_name, "wind")
        for row in sample().to_dict("records"):
            self.assertEqual(model.predict(row), row["plan"])

    def test_unknown_category(self):
        model = DTree()
        model.fit(sample().iloc[:5])
        self.assertEqual(model.predict({"sky": "snow", "wind": "light"}), "indoor")

    def test_no_features(self):
        self.assertEqual(DTree().fit(pd.DataFrame({"label": [1, 0, 1]})).label, 1)

    def test_high_threshold(self):
        self.assertTrue(DTree(epsilon=1).fit(sample()).root)

    def test_empty_table(self):
        with self.assertRaises(ValueError):
            DTree().fit(sample().iloc[:0])
