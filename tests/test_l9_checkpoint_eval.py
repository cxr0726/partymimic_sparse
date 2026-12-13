"""The 75-case panel is train-only, repeatable and safe to resume."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from partymimic.evokeypoint.l9 import checkpoint_eval as ev


class CheckpointPanelTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.layouts = self.root / "layouts.json"
        for d in ("stats", "train", "results"):
            (self.root / d).mkdir()
        full, clips, layouts = [], [], []
        for i in range(100):
            name = f"layout{i}"
            layouts.append({"case": name, "episode": 2, "apple_offset_xy": [0.0, 0.01]})
            if i == 72:
                continue
            full.append(
                {
                    "case": name,
                    "episode_index": i,
                    "source_episode_index": 2,
                    "tasks": [ev.DEFAULT_L9_INSTRUCTION],
                }
            )
            if i < 49:
                for v in range(2):
                    pair = {
                        "parent_case": name,
                        "parent_frame": 500,
                        "apple_delta_table_xy_m": [0.02, -0.01],
                        "apple_grasp_frame": 138,
                    }
                    clips.append(
                        dict(full[-1], case=f"{name}_clip{v}", episode_index=i * 2 + v, p1a=pair)
                    )
        ev.save(self.layouts, layouts)
        rows = {"full": full, "p1a": clips}
        ids = {name: [r["episode_index"] for r in data] for name, data in rows.items()}
        ev.save(
            self.root / "manifest.json",
            {
                "validation_parents": ["layout72"],
                "datasets": {name: {"train": idx} for name, idx in ids.items()},
            },
        )
        for name, data in rows.items():
            ev.save(
                self.root / f"train/{name}.json",
                {"dataset_name": name, "datalist": data, "normalization_path": f"../stats/{name}.json"},
            )
            ev.save(
                self.root / f"stats/{name}.json",
                {"training_episodes": ids, "normalization_group": "joint", "action": [1], "proprio": [2]},
            )

    def test_panel(self):
        panel, stats = ev.make_panel(self.root, self.layouts)
        self.assertEqual(panel, ev.make_panel(self.root, self.layouts)[0])
        self.assertNotEqual(panel, ev.make_panel(self.root, self.layouts, seed=12)[0])
        self.assertEqual(stats.parent, self.root / "stats")
        self.assertEqual([r["group"] for r in panel], ["full"] * 50 + ["p1a"] * 25)
        self.assertEqual(len({r["case"]["case"] for r in panel}), 75)
        self.assertNotIn("layout72", [r["case"]["case"] for r in panel])
        clips = [r["case"] for r in panel[50:]]
        self.assertEqual(len({c["p1a"]["parent_case"] for c in clips}), 25)
        self.assertTrue(all(c["apple_offset_xy"] == [0.02, 0.0] for c in clips))
        self.assertTrue(all("apple_grasp_frame" not in c["p1a"] for c in clips))

    def test_reject_mixed_stats_and_held_out_parent(self):
        stats = self.root / "stats/full.json"
        ev.save(stats, dict(ev.read(stats), action=[0]))
        with self.assertRaisesRegex(ValueError, "normalization"):
            ev.make_panel(self.root, self.layouts)
        manifest = self.root / "manifest.json"
        ev.save(manifest, dict(ev.read(manifest), validation_parents=["layout4"]))
        with self.assertRaisesRegex(ValueError, "training layout"):
            ev.make_panel(self.root, self.layouts)

    def test_interrupted_then_resumed(self):
        panel, _ = ev.make_panel(self.root, self.layouts)
        out, lines = self.root / "results", []

        def episode(case, client, **kwargs):
            if len(lines) == 51 and client == "interrupted":
                raise RuntimeError("worker error")
            clip = "p1a" in case
            self.assertEqual(kwargs["max_steps"], 450 if clip else 1600)
            return {
                "case": case["case"],
                "success": clip,
                "fell": False,
                "termination": "max_steps",
                "steps_executed": kwargs["max_steps"],
                "timing": {"mean_infer_ms": 140.0, "wall_time_s": 2},
                "hand_events": {"right_close": [134] if clip else [], "open_to_close_frames": None},
                "milestones": {
                    "basket_lifted": False,
                    "basket_on_table": clip,
                    "apple_in_basket": clip,
                    "apple_lifted": clip,
                },
                "physics": {"interfoot_peak_200hz_N": 0.0},
            }

        with patch.object(ev, "evaluate_l9_episode", side_effect=episode) as run:
            with self.assertRaisesRegex(RuntimeError, "worker error"):
                ev.run_panel(panel, out, "interrupted", self.root, None, lines.append)
            self.assertFalse((out / "summary.json").exists())
            summary = ev.run_panel(panel, out, "resumed", self.root, None, lines.append)
            self.assertEqual(run.call_count, 76)  # one failed attempt, no repeated completed episodes
        self.assertEqual(summary["full"]["count"], 50)
        self.assertEqual(summary["full"]["success"], 0)
        self.assertEqual(summary["p1a"]["success"], 25)
        self.assertEqual(summary["p1a"]["median_frames_to_close"], 134)
        self.assertIsNone(summary["full"]["median_frames_to_close"])
        self.assertIn("bsk_lift=-", lines[50])
        self.assertIn("[75/75]", lines[74])
