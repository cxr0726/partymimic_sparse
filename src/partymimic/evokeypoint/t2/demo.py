"""Optional distilled T2 skill reader for rebuilding the fixed layout manifest."""

import json
from pathlib import Path

from partymimic.robot import get_robot

from ..scene import BODY_NAMES

DEFAULT_SKILL = Path("data/huscale_t2/skills/task2.json")
TASK = "task2_vla_forward"


def load_skill(path: Path = DEFAULT_SKILL) -> dict:
    """Load the distilled skill without the source simulator or episode."""
    skill = json.loads(Path(path).read_text())
    if skill.get("task") != TASK or skill.get("schema_version") != 1:
        raise ValueError("Expected a T2 skill (schema version 1)")
    if skill["body_names"] != list(BODY_NAMES) or skill["joint_names"] != list(
        get_robot("g1mj").joint_names
    ):
        raise ValueError("T2 skill uses a different Sparse5 body or joint order")
    return skill
