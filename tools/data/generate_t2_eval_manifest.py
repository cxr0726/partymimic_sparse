"""Build a portable T2 closed-loop evaluation panel from a prepared OpenLambda bundle."""

import argparse
import json
from pathlib import Path

from partymimic.evokeypoint.t2.demo import DEFAULT_SKILL, load_skill
from partymimic.evokeypoint.t2.eval_layouts import DEFAULT_MANIFEST, build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("data_vla/t2_v1/t2_120_bundle"))
    parser.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    parser.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--val-seed", type=int, default=2026122302)
    parser.add_argument("--unseen-seed", type=int, default=2026122303)
    args = parser.parse_args()
    panel = build_manifest(
        load_skill(args.skill),
        args.bundle,
        val_seed=args.val_seed,
        unseen_seed=args.unseen_seed,
    )
    payload = json.dumps(panel, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(payload, encoding="utf-8")
    print(f"Saved {args.out}, offline validation {panel['offline_validation']}")


if __name__ == "__main__":
    main()
