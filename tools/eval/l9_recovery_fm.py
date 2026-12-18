r"""Module 3 step 4. Run in the OpenLambda venv, independently of the simulator.

  ~/workspace/openlambda/.venv/bin/python tools/eval/l9_recovery_fm.py \
      --model /path/to/ckpt-20000 --data-root data_vla/l9_v2_new \
      --out results/fm --reference-count 20 /path/to/recovery/case1 [...]

Scores velocity-flow errors, never generated action MSE. Reference cutoffs are
computed only on clean training demonstrations from the checkpoint manifest,
grouped by the stage of the first intervention. Use all 99 training demos for
the most stable q95. FM scores and quantiles are descriptive only.
--production also indexes physically eligible train recoveries independently of FM
under D_corr.json, leaving their complete physical replay files in place.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HORIZON, BLOCKS, SAMPLES = 50, 4, 32
MIN_REFERENCES = 20
# Keep this OpenLambda-only script independent of MuJoCo and PartyMimic.
LOOKAHEAD = 10  # Sparse5 future ticks included in the physical replay file


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class NoDiagnosticWindow(ValueError):
    """The episode can still be used for masked training."""


def block_starts(length: int, spans: list[tuple[int, int]]) -> list[int]:
    """Sample evenly among valid starts, with at least one full block in each B."""
    if not spans or len(spans) > BLOCKS:
        raise ValueError("need one to four repair spans")
    previous = 0
    for a, b in spans:
        if type(a) is not int or type(b) is not int or not previous <= a < b <= length:
            raise ValueError("invalid or overlapping half-open repair spans")
        if b - a < HORIZON:
            raise NoDiagnosticWindow("repair shorter than a full FM window")
        previous = b
    # The unsuccessful student continuations between repairs are not trained.
    intervals = [*spans, (previous, length)]
    available = [i for a, b in intervals for i in range(a, b - HORIZON + 1)]
    if len(available) < BLOCKS:
        raise NoDiagnosticWindow("not enough distinct 50-tick windows")
    selected = [
        available[i]
        for i in np.linspace(0, len(available) - 1, BLOCKS).round().astype(int)
    ]
    # Reserve one representative per repair before reassigning a nearby C block.
    reserved = set()
    for a, b in spans:
        midpoint = (a + b - HORIZON) // 2
        indices = [i for i, t in enumerate(selected) if a <= t <= b - HORIZON]
        if indices:
            reserved.add(min(indices, key=lambda i: abs(selected[i] - midpoint)))
    for a, b in spans:
        if not any(a <= t <= b - HORIZON for t in selected):
            midpoint = (a + b - HORIZON) // 2
            i = min(
                set(range(BLOCKS)) - reserved, key=lambda j: abs(selected[j] - midpoint)
            )
            selected[i] = midpoint
            reserved.add(i)
    return sorted(selected)


def reference_meta(bundle: Path, stats: Path) -> tuple[dict, set[str]]:
    """Use only prequalified full demos, never validation data or a candidate's scores."""
    raw = read_json(stats)
    name = raw["dataset_name"]
    meta = read_json(bundle / "train" / stats.name)
    manifest = read_json(bundle / "manifest.json")
    split = manifest["datasets"][name]
    forbidden = set(manifest["validation_parents"])
    # The external rollout set includes layouts not in data_bundle at all.
    manifests = Path(__file__).resolve().parents[2] / "manifests"
    for suffix in ("val15", "unseen20"):
        holdout = manifests / f"humano_l9_module3_{suffix}.json"
        forbidden.update(row["case"] for row in read_json(holdout))
    train = [r["episode_index"] for r in meta["datalist"]]
    if (
        train != split["train"]
        or train != raw["training_episodes"][name]
        or set(train).intersection(split["validation"])
        or len(train) != len(set(train))
    ):
        raise ValueError(
            "inconsistent train split in manifest and normalization statistics"
        )
    if meta["fps"] != 50 or meta["embodiment_id"] != 1 or meta["dataset_name"] != name:
        raise ValueError("expected L-9 50 Hz full demonstrations")
    for item in meta["datalist"]:
        if "p1a" in item or item["case"] in forbidden:
            raise ValueError("calibration must exclude variants and held-out parents")
        if not (item.get("vla_50_15_passed") and item.get("vla_50_20_passed")):
            raise ValueError("calibration trajectory did not pass replay checks")
    return meta, forbidden


def recovery_starts(length: int, segments: list[dict], *, certified=False) -> list[int]:
    """A terminal delivery ends with teacher actions and no student continuation."""
    spans = []
    usable = length - LOOKAHEAD if certified else length
    for i, segment in enumerate(segments):
        end = segment.get("handback_t")
        terminal = segment.get("terminal", False)
        if not isinstance(terminal, bool):
            raise TypeError("expected a boolean terminal flag")
        if terminal:
            if (
                i != len(segments) - 1
                or segment.get("stage_id") != "delivery"
                or "handback_t" not in segment
                or end is not None
                or "handback_query" in segment
                or "independent_t" in segment
                or segment.get("end_t") != length - LOOKAHEAD
            ):
                raise ValueError("invalid terminal delivery or unexpected handback")
            # The preview is executed for P0 certification only. It is neither
            # part of the teacher intervention nor a subsequent student phase.
            end = segment["end_t"]
            usable = end
            for prior, next_span in itertools.pairwise(segments):
                resume = prior.get("independent_t", prior.get("handback_t"))
                if type(resume) is not int or resume >= next_span["takeover_t"]:
                    raise ValueError("missing student continuation before next repair")
        spans.append((segment.get("supervision_t", segment["takeover_t"]), end))
    return block_starts(usable, spans)


def recovery_data(path: Path, meta: dict, cache=None) -> tuple[dict, list[int], str]:
    raw_spans = meta.get("segments") or [meta]
    terminal = raw_spans[-1].get("terminal", False)
    if "terminal" in meta and meta["terminal"] is not terminal:
        raise ValueError("inconsistent final repair type")
    if terminal and "handback" in meta and meta["handback"] is not (len(raw_spans) > 1):
        raise ValueError("inconsistent handback flag for terminal delivery")
    with np.load(path / "trajectory.npz", allow_pickle=False) as z:
        poses, hands, measured, proprio = (
            z[key] for key in ("cmd", "hands", "measured", "proprio")
        )
    length = len(poses)
    for a, shape in (
        (poses, (6, 7)),
        (hands, (2,)),
        (measured, (6, 7)),
        (proprio, (46,)),
    ):
        if a.shape != (length, *shape) or not np.isfinite(a).all():
            raise ValueError(f"expected finite ({length}, {shape}) rows")
    if np.any((hands < 0) | (hands > 1)):
        raise ValueError("hand closure out of bounds")
    if any(
        not np.allclose(np.linalg.norm(p[..., 3:], axis=-1), 1, atol=1e-4)
        for p in (poses, measured)
    ):
        raise ValueError("expected unit wxyz quaternions")
    starts = recovery_starts(
        length, raw_spans, certified=meta.get("certified_stream", False)
    )
    if cache is not None:
        with np.load(cache, allow_pickle=False) as sparse:
            if not np.array_equal(sparse["ticks"], starts):
                raise ValueError(
                    "Cached FM ticks disagree with the supervision windows"
                )
            selected = sparse["frames"]
    else:
        frames = np.load(path / "rgb.npy", mmap_mode="r", allow_pickle=False)
        if len(frames) != length:
            raise ValueError("expected one frame per command")
        selected = frames[starts]
    if selected.shape != (len(starts), 360, 640, 3) or selected.dtype != np.uint8:
        raise ValueError("expected 640x360 RGB uint8")
    data = {
        "cmd_ref_kp": poses,
        "cmd_hand": hands,
        "meas_pelvis": measured[:, 0],
        "proprio": proprio,
        "rgb": selected,
    }
    stage = str(
        raw_spans[0].get(
            "stage_id", raw_spans[0].get("stage", meta.get("stage_id", ""))
        )
    ).lower()
    # Classify by the first intervention, not the last failure.
    if "deliver" in stage or "apple_release" in stage or "deposit" in stage:
        phase = "delivery"
    elif "apple" in stage or "fruit" in stage:
        phase = "apple"
    elif "carry" in stage or "basket_place" in stage:
        phase = "carry"
    elif "basket" in stage:
        phase = "basket"
    else:
        raise ValueError("missing or unknown first repair stage_id")
    return data, starts, phase


def training_reference(
    meta: dict, item: dict, data_root: Path, phase: str
) -> tuple[dict, list[int]]:
    from lambda0.data.domain_handler.sparse5 import load_sparse5_parquet
    from lambda0.data.video import decode

    root = data_root / meta["root_path"]
    idx = item["episode_index"]
    key = {
        "episode_index": idx,
        "episode_chunk": idx // meta["chunks_size"],
        "video_key": meta["video_key"],
    }
    data = load_sparse5_parquet(root / meta["data_path"].format(**key))
    if len(data["proprio"]) != item["length"]:
        raise ValueError("episode length mismatch in calibration data")
    stage_id = {"basket": 1, "carry": 2, "apple": 4, "delivery": 4}[phase]
    mask = data["stage_id"] == stage_id
    if phase == "delivery":
        mask &= data["cmd_hand"][:, 1] >= 0.5
    if not np.any(mask):
        raise ValueError(f"No {phase} phase in training reference {item['case']}")
    start = int(np.flatnonzero(mask)[0])
    # Reference demos have no change of controller.
    starts = block_starts(item["length"], [(start, item["length"])])
    data["rgb"] = decode(root / meta["video_path"].format(**key), starts)
    return data, starts


class FrozenFlow:
    def __init__(self, checkpoint: Path, stats: Path, device: str):
        import torch
        from lambda0.data.heterogeneous_collator import HeterogeneousActionCollator
        from lambda0.data.normalization import DatasetNormalizer
        from lambda0.models.modeling_lambda0 import Lambda0
        from lambda0.models.processing_lambda0 import Lambda0Processor

        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.normalizer = DatasetNormalizer(
            stats,
            expected_action_space="robot_partymimic_sparse5",
            expected_coordinate_contract="sparse5_chunk_xy_quotient_v1",
            expected_normalization_contract="quantile_q01_q99_v1",
            action_dim=53,
            proprio_dim=46,
        )
        self.model = (
            Lambda0.from_pretrained_or_vlm(
                str(checkpoint),
                dtype=dtype,
                strict_checkpoint_loading=True,
                num_actions=HORIZON,
                prediction_type="velocity",
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .to(device=self.device, dtype=dtype)
            .eval()
            .requires_grad_(False)
        )
        self.processor = Lambda0Processor.from_pretrained(str(checkpoint))
        self.collate = HeterogeneousActionCollator(
            self.model.max_action_dim, self.model.max_proprio_dim
        )

    def score(self, data: dict, starts: list[int], instruction: str, seed: int) -> dict:
        import torch
        from lambda0.data.domain_handler.sparse5 import encode_sparse5_chunk
        from lambda0.training.engine import prepare_inputs

        losses = []
        for j, start in enumerate(starts):
            sl = slice(start, start + HORIZON)
            labels = encode_sparse5_chunk(
                data["cmd_ref_kp"][sl],
                data["cmd_hand"][sl],
                data["meas_pelvis"][start],
            )
            frame = torch.from_numpy(data["rgb"][j].copy(order="C")).permute(2, 0, 1)
            batch = self.collate(
                [
                    {
                        "action_space_id": 6,
                        "embodiment_id": 1,
                        "language_instruction": instruction,
                        "image_input": frame.unsqueeze(0).float() / 255,
                        "image_mask": torch.ones(1, dtype=torch.bool),
                        "proprio": self.normalizer.normalize_proprio(
                            data["proprio"][start]
                        ),
                        "action": self.normalizer.normalize_action(labels),
                    }
                ]
            )
            with (
                torch.no_grad(),
                torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
                ),
            ):
                inputs = prepare_inputs(batch, self.processor, self.device, self.model)
                # Lambda0.forward caches one VLM pass and expands the expert batch
                # before drawing M independent shifted Beta(1.5, 1) times and epsilons.
                metrics = self.model(
                    **inputs,
                    rtc_max_delay=0,
                    action_expert_noise_samples=SAMPLES,
                    noise_seed=seed + j,
                )
            losses.append(float(metrics["loss"].item()))
        if len(losses) != BLOCKS or not np.isfinite(losses).all():
            raise ValueError("expected four finite FM losses")
        return {
            "block_starts": starts,
            "block_scores": losses,
            "fm_loss_score": float(np.mean(losses)),
        }


def cutoff(scores: list[float]) -> float | None:
    if len(scores) < MIN_REFERENCES or not np.isfinite(scores).all():
        return None
    return float(np.quantile(scores, 0.95))


def reference_scores(report, model, stats_digest, seed, refs):
    """Reuse only the same frozen anchor's clean demonstration calibration."""
    if (
        Path(report["model"]).resolve() != model
        or report["stats_sha256"] != stats_digest
        or report["seed"] != seed
        or report["k"] != BLOCKS
        or report["noise_samples"] != SAMPLES
    ):
        raise ValueError("Incompatible FM calibration anchor or scoring settings")
    phases = {}
    for phase, record in report["calibration"].items():
        scores = record["references"]
        if [s["case"] for s in scores] != [s["case"] for s in refs]:
            raise ValueError("FM calibration split or reference order changed")
        phases[phase] = {
            "references": scores,
            "q95": cutoff([s["fm_loss_score"] for s in scores]),
        }
    return phases


def eligibility(result, md, forbidden, digest, production):
    """FM describes a repair. Only provenance determines indexing after P0."""
    q95 = result.get("q95")
    result["fm_above_q95"] = None if q95 is None else result["fm_loss_score"] > q95
    result["accepted"] = False
    if (
        md.get("split") != "train"
        or not md.get("case")
        or md["case"] in forbidden
        or md.get("parent_case") in forbidden
    ):
        result["reason"] = "not_an_eligible_training_case"
    elif md.get("stats_sha256") != digest:
        result["reason"] = "missing_locked_stats"
    elif not production:
        result["reason"] = "diagnostic_only"
    else:
        result.pop("reason", None)
        result["accepted"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument(
        "--model", required=True, type=Path, help="Frozen round-0 checkpoint"
    )
    parser.add_argument("--stats", type=Path, help="P0 stats file from that checkpoint")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference-count", type=int, default=20)
    parser.add_argument(
        "--reference-report",
        type=Path,
        help="Previous FM report for the same clean training references",
    )
    parser.add_argument(
        "--fm-cache", type=Path, help="Compact frame directory from export_l9_recovery"
    )
    parser.add_argument("--seed", type=int, default=297)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--production",
        action="store_true",
        help="Index train episodes only, using certified anchor",
    )
    args = parser.parse_args()
    if args.reference_count < 0:
        parser.error("negative --reference-count")
    model = args.model.resolve()
    bundle = model / "data_bundle"
    if args.stats is None:
        paths = list((bundle / "stats").glob("*p0*.json"))
        if len(paths) != 1:
            parser.error("specify --stats from the frozen checkpoint")
        args.stats = paths[0]
    stats = args.stats.resolve()
    if stats.parent != (bundle / "stats").resolve():
        parser.error("stats must come from the given frozen checkpoint")
    digest = hashlib.sha256(stats.read_bytes()).hexdigest()
    meta, forbidden = reference_meta(bundle, stats)
    config = read_json(model / "training_config.json")
    anchor = config["freeze_vlm"] is True or (config.get("vlm_lora") or {}).get(
        "rank"
    ) in (16, 32)
    if args.production and not anchor:
        parser.error("a full-FT checkpoint is a diagnostic proxy only")
    instruction = meta["datalist"][0]["tasks"][0]
    records, calibration = [], {}
    scorer = None
    # Fix the reference sample before evaluating any candidate. Never refit on test scores.
    train = meta["datalist"]
    rng = np.random.default_rng(args.seed)
    refs = [train[int(i)] for i in rng.permutation(len(train))[: args.reference_count]]
    if args.reference_report:
        calibration = reference_scores(
            read_json(args.reference_report), model, digest, args.seed, refs
        )
    for path in dict.fromkeys(p.resolve() for p in args.candidates):
        result = {"path": str(path.resolve()), "accepted": False}
        records.append(result)
        try:
            md = read_json(path / "metadata.json")
            result.update(case=md.get("case"), split=md.get("split"))
            if md.get("p0_passed") is not True:
                raise ValueError("P0 replay failed or missing")
            if md.get("stats_sha256") not in (None, digest):
                raise ValueError("trajectory stats differ from frozen checkpoint")
            if md.get("instruction", instruction) != instruction:
                raise ValueError("unexpected task instruction")
            # Bind optional diagnostics to this stream and segment description.
            result["metadata_sha256"] = hashlib.sha256(
                (path / "metadata.json").read_bytes()
            ).hexdigest()
            with (path / "trajectory.npz").open("rb") as stream:
                result["trajectory_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
            if args.fm_cache:
                filename = args.fm_cache / (result["trajectory_sha256"] + ".npz")
                data, starts, phase = recovery_data(path, md, filename)
            else:
                data, starts, phase = recovery_data(path, md)
            result["scored_rgb_sha256"] = hashlib.sha256(
                data["rgb"].tobytes()
            ).hexdigest()
            result["segments"] = md.get("segments") or [
                {
                    key: md[key]
                    for key in (
                        "stage_id",
                        "takeover_t",
                        "handback_t",
                        "terminal",
                        "end_t",
                    )
                    if key in md
                }
            ]
        except NoDiagnosticWindow as e:
            result["fm_unavailable"] = str(e)
            eligibility(result, md, forbidden, digest, args.production)
            continue
        except (ValueError, OSError, KeyError, TypeError) as e:
            result["reason"] = str(e)
            continue
        if scorer is None:
            scorer = FrozenFlow(model, stats, args.device)
        if phase not in calibration:
            scores = []
            for ref_index, item in enumerate(refs):
                if ref_index % 20 == 0:
                    print(f"Calibrating {phase}: {ref_index}/{len(refs)}", flush=True)
                if item["tasks"] != [instruction]:
                    raise ValueError("inconsistent task in reference split")
                example, ticks = training_reference(meta, item, args.data_root, phase)
                scores.append(
                    dict(
                        case=item["case"],
                        **scorer.score(example, ticks, instruction, args.seed),
                    )
                )
            calibration[phase] = {
                "references": scores,
                "q95": cutoff([s["fm_loss_score"] for s in scores]),
            }
        threshold = calibration[phase]["q95"]
        result.update(
            phase=phase,
            q95=threshold,
            **scorer.score(data, starts, instruction, args.seed),
        )
        eligibility(result, md, forbidden, digest, args.production)
    report = {
        "model": str(model),
        "stats_sha256": digest,
        "proxy": not anchor,
        "production": args.production,
        "fm_policy": "diagnostic_only",
        "k": BLOCKS,
        "noise_samples": SAMPLES,
        "seed": args.seed,
        "calibration": calibration,
        "candidates": records,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fm_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if args.production:
        index = {
            "model": str(model),
            "stats_sha256": digest,
            "datalist": [x for x in records if x["accepted"]],
        }
        (args.out / "D_corr.json").write_text(
            json.dumps(index, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
