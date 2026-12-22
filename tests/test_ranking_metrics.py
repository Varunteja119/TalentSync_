import unittest
from ranking_evaluation import ranking_metrics

class RankingMetricTests(unittest.TestCase):
    def test_known_example(self):
        result = ranking_metrics(["A", "C", "B"], ["A", "B"])
        self.assertAlmostEqual(result["Precision@3"], 2 / 3)
        self.assertEqual(result["Recall@3"], 1)
        self.assertEqual(result["MRR"], 1)
        self.assertAlmostEqual(result["nDCG@3"], 1.5 / (1 + 1 / __import__("math").log2(3)))

    def test_short_empty_and_duplicate_rankings(self):
        self.assertEqual(ranking_metrics([], ["A"])["Hit@3"], 0)
        self.assertEqual(ranking_metrics(["A", "A"], ["A"])["Precision@3"], 1 / 3)
