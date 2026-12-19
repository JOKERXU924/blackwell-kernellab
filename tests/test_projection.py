import unittest
from unittest.mock import patch

import torch

from benchmarks.projection import rowwise, summarize


class ProjectionTests(unittest.TestCase):
    def test_per_row_calls(self):
        x = torch.arange(12.0).reshape(3, 4)
        w = torch.eye(4)[:2]
        with patch("torch.nn.functional.linear", wraps=torch.nn.functional.linear) as fn:
            self.assertTrue(torch.equal(rowwise(x, w), x[:, :2]))
            self.assertEqual([c.args[0].shape for c in fn.call_args_list], [(1, 4)] * 3)

    def test_timings(self):
        self.assertEqual(summarize([1, 2, 3, 100])["median_us"], 2.5)
        for values in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                summarize(values)
