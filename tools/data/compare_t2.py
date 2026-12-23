"""Compare paired T2 collections without replaying physics or aligning their clocks."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from zipfile import BadZipFile

import numpy as np

SIDES = ("before", "after")
CLOCKS = ("50_15", "50_20")
MATCH = (
    "task",
    "seed",
    "spawn",
    "anchors",
    "randomization",
    "control_hz",
    "physics_hz",
)
INVALID = (OSError, BadZipFile, KeyError, ValueError, IndexError, TypeError)
AXES = ("front", "back", "left", "right", "up", "down")
DIAGONALS = tuple(f"{x}_{y}" for x in ("front", "back") for y in ("left", "right"))


def _probes(path, directions, prefix=""):
    probes = json.loads(path.read_text())
    trials = probes["trials"]
    if not probes["baseline"]["passed"] or len(trials) != 2 * len(directions):
        raise ValueError(f"incomplete grasp check in {path}")
    return {
        **{
            f"{prefix}passed_{cm}cm": sum(
                trials[f"{a}_{cm}cm"]["passed"] for a in directions
            )
            for cm in (1, 2)
        },
        f"{prefix}failed_probes": ",".join(
            k for k, v in trials.items() if not v["passed"]
        ),
    }


def _measure(folder, report):
    trial = report["trial"]
    variants = report.get("vla_replay", {}).get("variants", {})
    if not report["accepted"]:
        failed = list(trial["failures"])
        failed.extend(k for k, v in variants.items() if not v["passed"])
        reason = ",".join(failed) or "certification"
        return {"accepted": False, "failures": reason}, None

    with np.load(folder / "reference_1d.npz", allow_pickle=False) as z:
        initial = z["initial_state"]
        if initial.ndim != 1 or not initial.size or not np.isfinite(initial).all():
            raise ValueError(f"invalid initial_state in {folder}")
        if z["control_hz"] != report["control_hz"] or any(
            len(z[k]) != report["frames"] for k in ("cmd_ref_kp_pose_w", "cmd_hand")
        ):
            raise ValueError(f"archive clock or length mismatch in {folder}")
    probes = _probes(folder / "grasp_check.json", AXES)
    if (folder / "diagonal.json").exists():
        probes.update(_probes(folder / "diagonal.json", DIAGONALS, "diagonal_"))
    if not trial["accepted"] or not all(variants[k]["passed"] for k in CLOCKS):
        raise ValueError(f"inconsistent acceptance in {folder}")
    grip = trial["grip"]
    runs = [trial, *(variants[k]["task"] for k in CLOCKS)]
    if not all(run["accepted"] and run["huscale"]["passed"] for run in runs):
        raise ValueError(f"inconsistent task result in {folder}")
    return {
        "accepted": True,
        "frames": report["frames"],
        "duration_s": report["duration_s"],
        "four_links_pct": 100 * grip["four_or_more_links_fraction"],
        "median_palm_gap_mm": 1000 * grip["median_palm_clearance_m"],
        "max_grip_gap_ticks": trial["max_grip_gap_ticks"],
        "max_terminal_speed_cm_s": 100
        * max(r["terminal_peak_speed_mps"] for r in runs),
        **probes,
    }, initial


def _pair(name, before, after):
    paths = [before / name, after / name]
    a, b = [json.loads((p / "report.json").read_text()) for p in paths]
    for key in MATCH:
        if a[key] != b[key]:
            raise ValueError(f"mismatched {key}")
    if name != f"case_{a['randomization']['index']}":
        raise ValueError("wrong layout index")
    left, start = _measure(paths[0], a)
    right, end = _measure(paths[1], b)
    checked = start is not None and end is not None
    if checked and ("diagonal_passed_1cm" in left) != ("diagonal_passed_1cm" in right):
        raise ValueError("unpaired diagonal checks")
    if checked and not np.array_equal(start, end):
        raise ValueError("mismatched initial_state")
    return {
        "case": name,
        "initial_state_checked": checked,
        "before": left,
        "after": right,
    }


def _aggregate(pairs, side):
    # Acceptance uses every comparable layout. Quality uses the same successful
    # subset on both sides, so rejecting a hard layout cannot change the sample mix.
    matched = [p[side] for p in pairs if p["initial_state_checked"]]
    passed = sum(p[side]["accepted"] for p in pairs)
    out = {"accepted": passed, "total": len(pairs), "paired_successes": len(matched)}
    if pairs:
        out["pass_pct"] = 100 * passed / len(pairs)
    if matched:
        for key in (
            "duration_s",
            "four_links_pct",
            "median_palm_gap_mm",
        ):
            out[f"mean_{key}"] = mean(row[key] for row in matched)
        out["max_terminal_speed_cm_s"] = max(
            r["max_terminal_speed_cm_s"] for r in matched
        )
        held_out = [r for r in matched if "diagonal_passed_1cm" in r]
        out["diagonal_probes_per_distance"] = len(DIAGONALS) * len(held_out)
        for cm in (1, 2):
            key = f"diagonal_passed_{cm}cm"
            out[key] = sum(r[key] for r in held_out)
        out["max_grip_gap_ticks"] = max(row["max_grip_gap_ticks"] for row in matched)
        out["probes_per_distance"] = len(AXES) * len(matched)
        for key in ("frames", "passed_1cm", "passed_2cm"):
            out[key] = sum(row[key] for row in matched)
    return out


def _write(out, stem, data, rows):
    (out / f"{stem}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    with (out / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def compare(before, after, out, count=None):
    names = {
        p.name for root in (before, after) for p in root.glob("case_*") if p.is_dir()
    }
    if count is not None:
        names.update(f"case_{i}" for i in range(count))
    if not names:
        raise ValueError("No case_* folders found")
    cases, errors = [], {}
    for name in sorted(names, key=lambda n: (len(n), n)):
        try:
            cases.append(_pair(name, before, after))
        except INVALID as exc:
            errors[name] = str(exc)
    summary = {side: _aggregate(cases, side) for side in SIDES}
    summary["delta"] = {
        k: summary["after"][k] - v for k, v in summary["before"].items()
    }
    summary["invalid"] = errors
    summary["rejected"] = {
        s: [p["case"] for p in cases if not p[s]["accepted"]] for s in SIDES
    }
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        row = {k: v for k, v in case.items() if k not in SIDES}
        for side in SIDES:
            row.update({f"{side}_{k}": v for k, v in case[side].items()})
        rows.append(row)
    invalid = [{"case": n, "error": err} for n, err in errors.items()]
    _write(out, "cases", cases + invalid, rows + invalid)
    _write(
        out, "summary", summary, [{"side": s, **summary[s]} for s in (*SIDES, "delta")]
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*SIDES, "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument(
        "--count", type=int, help="Also require case_0 through case_(count-1)"
    )
    summary = compare(**vars(parser.parse_args()))
    print(json.dumps(summary, indent=2))
    if summary["invalid"]:
        raise SystemExit(1)
