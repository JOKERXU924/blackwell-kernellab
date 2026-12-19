import json
import unittest
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

from benchmarks.plot import render


class ReportTests(unittest.TestCase):
    def test_published_samples(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        data = json.loads((docs / "rtx5090.json").read_text())
        for row in data["results"]:
            for mode in ("eager", "graph"):
                record = row[mode]
                for name in ("rowwise", "l2"):
                    samples = record[name]["samples_us"]
                    self.assertEqual(len(samples), 2 * data["environment"]["rounds"])
                    self.assertEqual(median(samples), record[name]["median_us"])
                self.assertAlmostEqual(record["speedup"],
                                       record["rowwise"]["median_us"] / record["l2"]["median_us"])
        svg = render(data)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (docs / "speedup.svg").read_text(encoding="utf-8"))
