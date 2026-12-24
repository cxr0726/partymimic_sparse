"""Check T2 closed-loop panel membership independently of local training files."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from partymimic.evokeypoint.t2.eval_layouts import (
    DATASET,
    DEFAULT_MANIFEST,
    GROUPS,
    L9_NORM,
    PANEL_SIZES,
    build_manifest,
    load_eval_cases,
)
from tools.eval import eval_t2_vla


class T2EvalLayoutsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.panel = json.loads(DEFAULT_MANIFEST.read_text())

    def test_eval_defaults_to_repo_even_with_old_deployment(self):
        pm = self.root / "partymimic_sparse"
        pm.mkdir()
        project = self.root / "lambda_sparse"
        project.mkdir()
        legacy = self.root / "t2_v1_server/runtime"
        legacy.mkdir(parents=True)
        with (
            patch.object(eval_t2_vla, "ROOT", pm),
            patch.object(eval_t2_vla, "run") as run,
            patch("sys.argv", ["eval_t2_vla", "--check-bundle", "bundle"]),
            patch.dict(os.environ, L9_RUNTIME_ROOT=str(legacy), clear=True),
        ):
            eval_t2_vla.main()
            args = run.call_args.args[0]
            self.assertEqual(args.runtime_root, pm)
            self.assertEqual(args.openlambda_root, project)
            os.environ["T2_RUNTIME_ROOT"] = str(legacy)
            eval_t2_vla.main()
            self.assertEqual(run.call_args.args[0].runtime_root, legacy)

    def save(self, path, value):
        path = self.root / path
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value))
        return path

    def make_bundle(self):
        held = self.panel["offline_validation"]
        split = {"train": [i for i in range(120) if i not in held], "validation": held}
        self.save("manifest.json", {"datasets": {DATASET: split}, "seed": 297})
        self.save(
            f"stats/{DATASET}.json", {"training_episodes": {DATASET: split["train"]}}
        )
        for key, indices in split.items():
            rows = []
            for i in indices:
                # A failed first attempt in slot 3 led to an accepted retry.
                source = 123 if i == 3 else i
                rows.append(
                    {
                        "episode_index": i,
                        "source_episode_index": source,
                        "case": f"case_{source:04d}",
                        "seed": self.panel["train_seed"],
                        "tasks": [self.panel["instruction"]],
                        "vla_50_15_passed": True,
                        "vla_50_20_passed": True,
                    }
                )
            self.save(
                f"{key}/{DATASET}.json", {"dataset_name": DATASET, "datalist": rows}
            )

    def test_disjoint_fixed_panels_and_balanced_quick_check(self):
        all_cases = load_eval_cases(groups=GROUPS)
        self.assertEqual(Counter(r["split"] for r in all_cases), PANEL_SIZES)
        self.assertEqual(
            {r["episode_index"] for r in all_cases if r["split"] == "train"},
            set(range(120)) - {41, 95},
        )
        self.assertEqual(len({r["case"] for r in all_cases}), len(all_cases))
        self.assertEqual(
            len({tuple(r["anchors"]["bottle"]) for r in all_cases}), len(all_cases)
        )
        self.assertEqual(len({tuple(r["spawn"]) for r in all_cases}), len(all_cases))
        self.assertEqual(len({r["randomization"]["seed"] for r in all_cases}), 3)
        quick = load_eval_cases(limit=12)
        self.assertEqual([r["split"] for r in quick], ["val"] * 12 + ["train"] * 12)
        for group in GROUPS:
            cases = [
                r
                for r in (all_cases if group == "unseen" else quick)
                if r["split"] == group
            ]
            self.assertEqual(cases, load_eval_cases(groups=group, limit=len(cases)))
            expected = 5 if group == "unseen" else 2
            self.assertEqual(
                Counter(c["randomization"]["lateral_bin"] for c in cases),
                {i: expected for i in range(6)},
            )

    def test_retries_use_source_layout_index_and_bundle_checks_fit_membership(self):
        self.make_bundle()
        skill = {
            **self.panel["origin"],
            "provenance": {"instruction": self.panel["instruction"]},
        }
        path = self.save("panel.json", build_manifest(skill, self.root))
        train = load_eval_cases(path, groups="train", bundle=self.root)
        case = train[3]
        self.assertEqual(case["case"], "case_0123")
        self.assertEqual(case["episode_index"], 3)
        self.assertEqual(case["randomization"]["index"], 123)
        with self.assertRaisesRegex(ValueError, "source_indices"):
            load_eval_cases(bundle=self.root)
        self.save(
            f"stats/{DATASET}.json", {"training_episodes": {DATASET: list(range(120))}}
        )
        with self.assertRaisesRegex(ValueError, "normalization"):
            load_eval_cases(path, bundle=self.root)

    def test_l9_norm_changes_only_the_fit_population(self):
        self.make_bundle()
        skill = {
            **self.panel["origin"],
            "provenance": {"instruction": self.panel["instruction"]},
        }
        path = self.save("panel.json", build_manifest(skill, self.root))
        baseline = load_eval_cases(path, bundle=self.root, groups=GROUPS)
        manifest = json.loads((self.root / "manifest.json").read_text())
        split = manifest["datasets"][DATASET]
        split["normalization_group"] = L9_NORM
        self.save("manifest.json", manifest)
        p0 = "humano_l9_ep2_sparse5_v2_p0_100"
        p1a = "humano_l9_ep2_sparse5_v2_p1a_100"
        fit = {
            DATASET: split["train"],
            p0: [i for i in range(100) if i != 71],
            p1a: list(range(98)),
        }
        stats = {"training_episodes": fit, "normalization_group": L9_NORM}
        target = f"stats/{DATASET}.json"
        with self.assertRaisesRegex(ValueError, "normalization"):
            load_eval_cases(path, bundle=self.root)
        self.save(target, stats)
        self.assertEqual(load_eval_cases(path, bundle=self.root, groups=GROUPS), baseline)
        for name, held in [(DATASET, 41), (p0, 71), (p1a, 98), (p1a, 99), ("extra", 0)]:
            contaminated = {**fit, name: fit.get(name, []) + [held]}
            self.save(target, {**stats, "training_episodes": contaminated})
            with self.assertRaisesRegex(ValueError, "normalization"):
                load_eval_cases(path, bundle=self.root)
        self.save(target, stats)
        manifest["datasets"][p0] = {"train": fit[p0], "validation": [71]}
        self.save("manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "T2-only"):
            load_eval_cases(path, bundle=self.root)

    def test_bad_groups_and_data_leakage_rejected_before_slicing(self):
        for kwargs in (
            {"groups": ()},
            {"groups": "train,train"},
            {"groups": "other"},
            {"limit": 0},
        ):
            with self.assertRaises(ValueError):
                load_eval_cases(**kwargs)
        for key, value in [
            ("unseen_seed", self.panel["train_seed"]),
            ("offline_validation", [41, 41]),
            ("source_indices", list(range(119)) + [118]),
        ]:
            path = self.save("bad.json", {**self.panel, key: value})
            with self.assertRaises(ValueError):
                load_eval_cases(path, groups="train", limit=1)
