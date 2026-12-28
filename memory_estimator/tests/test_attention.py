import unittest

from memory_estimator.training.memory.attention import eager_score_elements


class EagerAttentionTests(unittest.TestCase):
    def test_segments_are_independent(self):
        self.assertEqual(eager_score_elements([8, 4], 8), 640)
        self.assertEqual(eager_score_elements([8, 8], 8), 1024)
        self.assertEqual(eager_score_elements([12], 8), 1152)

    def test_invalid_dimensions(self):
        for lengths, heads in (([2, 0], 8), ([-1], 8), ([2], 0)):
            with self.subTest(lengths=lengths, heads=heads), self.assertRaises(ValueError):
                eager_score_elements(lengths, heads)
