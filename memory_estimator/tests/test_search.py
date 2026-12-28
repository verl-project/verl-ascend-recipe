import unittest

from memory_estimator.utils.search import bounded_grid, pareto_front


class SearchTest(unittest.TestCase):
    def test_bounded_grid(self):
        grid = {"nodes": [2, 4], "dp": [1, 2]}
        rows, truncated = bounded_grid(grid, max_candidates=2)
        self.assertEqual(rows, [{"nodes": 2, "dp": 1}, {"nodes": 2, "dp": 2}])
        self.assertTrue(truncated)
        self.assertFalse(bounded_grid(grid, max_candidates=4)[1])
        for bad in ({"dp": []}, {"tp": "16"}):
            with self.assertRaises(ValueError):
                bounded_grid(bad)

    def test_pareto_excludes_unknown_and_infeasible(self):
        def row(peak, rate, feasible=True):
            return dict(peak_device_bytes=peak, tokens_per_second=rate, feasible=feasible)

        rows = [row(10, 2), row(9, 2), row(8, 1), row(10, 3), row(1, 9, False), row(None, 7), row(1, None)]
        self.assertEqual(pareto_front(rows), [row(8, 1), row(9, 2), row(10, 3)])
        tied = [dict(row(10, 3), tp=tp) for tp in (4, 8)]
        self.assertEqual(pareto_front(tied), tied)
