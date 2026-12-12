import unittest
from miniinfer.decode import greedy


class DecodeTest(unittest.TestCase):
    def test_inputs_and_stop(self):
        for cached in (False, True):
            calls = []
            def step(tokens, state):
                calls.append(tokens)
                total = sum(tokens) + (state or 0)
                return total, total
            self.assertEqual(greedy([1, 2], step, 5, {12}, cached), [3, 6])
            expected = [[1, 2], [3], [6]] if cached else [[1, 2], [1, 2, 3], [1, 2, 3, 6]]
            self.assertEqual(calls, expected)

    def test_limit(self):
        self.assertEqual(greedy([1], lambda x, s: (2, None), 2, {3}), [2, 2])

    def test_empty(self):
        with self.assertRaises(ValueError):
            greedy([], None, 1, set())
