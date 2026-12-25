"""Checks of the statistics in fill_values.py against values worked out by hand. Uses made-up numbers only."""

import unittest

import numpy as np
import pandas as pd
from fill_values import ONE, cliff, number, select, serial, show, two


class Statistics(unittest.TestCase):
    a = pd.DataFrame(dict(rep=[1, 2, 3], t=[2.0, 4.0, 6.0], workers=2, name=["x", "x", "y"]))
    b = pd.DataFrame(dict(rep=[3, 1, 2], t=[12.0, 4.0, 8.0], workers=1, name="x"))

    def test_one_group(self):
        x = np.array([2.0, 4.0, 6.0])
        self.assertEqual((ONE["mean"](x), ONE["sd"](x), ONE["iqr"](x), ONE["cv"](x)), (4, 2, 2, 50))
        self.assertAlmostEqual(ONE["ci_high"](x), 4 + 4.302652730 * 2 / 3**0.5, places=6)

    def test_two_groups(self):
        f = lambda s: two(s, "t", self.a, self.b)  # noqa: E731
        self.assertEqual((f("diff"), f("pct"), f("ratio"), f("speedup"), f("efficiency_pct")), (-4, -50, 0.5, 2, 100))
        self.assertAlmostEqual(f("paired_pct"), -50)  # every pair has the ratio 0.5, whatever the row order
        self.assertAlmostEqual(f("karp_flatt"), 0)
        self.assertEqual((f("scaled_speedup"), f("scaled_efficiency_pct")), (4, 200))

    def test_effect_sizes(self):
        self.assertEqual(cliff([1, 2], [3, 4]), -1)
        self.assertEqual(cliff([1, 4], [2, 3]), 0)
        self.assertAlmostEqual(serial(3.0, 4), 1 / 9)

    def test_filters(self):
        self.assertEqual(len(select(self.a, "name=x; t>2")), 1)
        self.assertEqual(len(select(self.a, "rep=1|3")), 2)
        with self.assertRaises(LookupError):
            select(self.a, "name=z")

    def test_format(self):
        self.assertEqual(number(-1234.5, 1), "$-$1\\,234.5")
        self.assertEqual(number(-0.0001, 3, True), "0.000")
        self.assertEqual((show(None, "score"), show(3e-6, "p"), show(0.834, "share%"), show(True, "text")), ("--", "$<$0.0001", "83.4", "yes"))


if __name__ == "__main__":
    unittest.main()
