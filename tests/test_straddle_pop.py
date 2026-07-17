"""Regression test for the straddle probability-of-profit fix.

Run with:  python -m unittest tests.test_straddle_pop  (from the project root)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from straddle import QuantStraddleAnalyzer


class TestStraddlePOP(unittest.TestCase):
    def test_pop_matches_theoretical_value_not_inverted(self):
        # S=100, breakevens 90/110, iv=30%, T=36 DTE, r=4.5%.
        # Correct risk-neutral POP ~= 28.8%. The pre-fix formula had the
        # N(d)/1-N(d) terms swapped and gave 100% for this exact input --
        # if that ever regresses, this assertion catches it immediately.
        pop = QuantStraddleAnalyzer.straddle_pop(
            S=100.0, upper_be=110.0, lower_be=90.0,
            iv=0.30, T=36 / 365, r=0.045,
        )
        self.assertAlmostEqual(pop, 0.288, delta=0.01)
        self.assertLess(pop, 0.5, "POP should not be inflated toward 100%")


if __name__ == "__main__":
    unittest.main()
