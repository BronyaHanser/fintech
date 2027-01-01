import unittest

import pandas as pd

from run import make_labels


def sample(rows, fields):
    frame = pd.DataFrame(rows, columns=["code", "ts"] + fields)
    frame["ts"] = "2024-01-02 " + frame.ts
    return frame


class SpreadTest(unittest.TestCase):
    def test_weighting_and_ties(self):
        quotes = sample([("X", "09:31:01", 9.99, 10.01),
                         ("X", "09:31:03", 19.99, 20.01),
                         ("Y", "09:31:01", 1, 2)], ["bid", "ask"])
        trades = sample([("X", "09:31:02", 10.01, 100),
                         ("X", "09:31:03", 10.02, 300),
                         ("X", "09:31:11", 20.02, 100)], ["price", "size"])
        row = make_labels(trades, quotes).iloc[0]
        self.assertAlmostEqual(row.res_bp, 35)
        self.assertAlmostEqual(row.coverage, .8)
        self.assertEqual(row.matched, 2)

    def test_reject_future_invalid_and_lunch(self):
        quotes = sample([("X", "10:00:01", 9, 11), ("X", "10:00:02", 0, 11),
                         ("X", "11:29:59", 9, 11)], ["bid", "ask"])
        trades = sample([("X", "10:00:00", 10, 10), ("X", "10:00:03", 10, 10),
                         ("X", "13:00:01", 10, 10)], ["price", "size"])
        row = make_labels(trades, quotes, tolerance=7200).iloc[0]
        self.assertEqual(row.matched, 0)
        self.assertTrue(pd.isna(row.res_bp))


if __name__ == "__main__":
    unittest.main()
