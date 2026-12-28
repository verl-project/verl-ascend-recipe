import unittest

from memory_estimator.rl.data import batch_profiles
from memory_estimator.rollout.requests import gqa_page_bytes, page_count


class MicrobatchTests(unittest.TestCase):
    def test_preserve_verl_assignment(self):
        lengths = [8, 7, 6, 5]
        self.assertEqual(batch_profiles(lengths, [[0, 3], [1, 2]], max_tokens=13), ((8, 5), (7, 6)))
        self.assertEqual(batch_profiles(lengths, [[2, 1], [3], [0]]), ((6, 7), (5,), (8,)))
        with self.assertRaisesRegex(ValueError, "budget"):
            batch_profiles(lengths, [[0, 1], [2, 3]], max_tokens=13)

    def test_invalid_assignments(self):
        for partitions in ([[0]], [[0], [0]], [[0, 1], []], [[0, -1]], [[0, 2]]):
            with self.subTest(partitions=partitions), self.assertRaises(ValueError):
                batch_profiles([8, 7], partitions)


class CachePageTests(unittest.TestCase):
    def test_page_boundaries(self):
        self.assertEqual([page_count(n, 4) for n in (0, 3, 4, 5)], [0, 1, 1, 2])
        # At length 5, positions 1 through 4 occupy two pages even with a four-token window.
        self.assertEqual([page_count(n, 4, window=4) for n in (3, 4, 5, 8, 9)], [1, 1, 2, 1, 2])

    def test_gqa_sharding_and_replication(self):
        self.assertEqual(gqa_page_bytes(16, 4, 128, tp=2), 16384)
        self.assertEqual(gqa_page_bytes(16, 4, 128, tp=8), 8192)
        self.assertEqual(gqa_page_bytes(16, 1, 128, tp=8, element_size=1), 4096)
        with self.assertRaisesRegex(ValueError, "evenly"):
            gqa_page_bytes(16, 3, 128, tp=8)
