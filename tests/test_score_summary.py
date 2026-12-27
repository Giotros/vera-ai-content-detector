import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from score_summary import classify, format_summary


class ClassifyTest(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(classify(0.10), "Likely Authentic")
        self.assertEqual(classify(0.40), "Uncertain")
        self.assertEqual(classify(0.60), "Possibly AI-Generated")
        self.assertEqual(classify(0.90), "Likely AI-Generated")

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            classify(1.5)

    def test_summary_orders_checks(self):
        text = format_summary(0.82, {"noise": 0.60, "metadata": 0.95})
        self.assertLess(text.index("metadata"), text.index("noise"))


if __name__ == "__main__":
    unittest.main()
