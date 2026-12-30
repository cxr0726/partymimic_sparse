"""Check the autonomous panel and protect the published directory."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from tools.data.collect_pick_hold import collect
from tools.data.prepare_pick_hold_eval import layouts


class EntryTest(unittest.TestCase):
    def test_distinct_stratified_resets(self):
        panel = list(layouts())
        self.assertEqual(panel, list(layouts()))
        self.assertEqual(len({str(layout) for _, layout in panel}), 50)
        self.assertEqual([g for g, _ in panel], ["near", "far"] * 25)
        for group, lo, hi in (("near", 0.21, 0.25), ("far", 0.25, 0.60)):
            subset = [layout for g, layout in panel if g == group]
            self.assertEqual(
                sorted(Counter(lay.asset for lay in subset).values()), [6, 6, 6, 7]
            )
            for layout in subset:
                self.assertTrue(lo <= layout.gap <= hi)
                self.assertTrue(0.05 <= -layout.relative()[1] <= 0.25)

    def test_no_collection_in_published_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pick_hold_480_bundle").mkdir()
            with self.assertRaisesRegex(ValueError, "published"):
                collect(SimpleNamespace(root=root))
            self.assertFalse((root / "collection").exists())
