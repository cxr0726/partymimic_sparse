"""Read the original proposals, retries and accepted episodes without touching the producer."""

import argparse
import csv
import io
import json
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ASSETS = {"apple": "苹果", "bottle": "瓶子", "can": "易拉罐", "milk": "牛奶盒"}
REASONS = {
    "palm": "掌距超限",
    "wrap": "三指包覆不足",
    "table": "碰桌",
    "preclose_shift": "合指前推移过大",
    "hold": "末段未稳定持物",
    "slip": "持物滑移",
    "opposition_gap": "对向接触中断",
    "opposition_duty": "对向接触占比不足",
    "load": "承重异常",
    "foot_drift": "足部漂移",
    "double_support": "双足支撑不足",
    "drift": "末段漂移",
    "replay": "独立回放或分块未通过",
    "motor_speed": "关节超速",
    "reference_speed": "参考超速",
    "upright": "躯干倾斜",
}


def read(path):
    return json.loads(path.read_text())


def record(path):
    doc = read(path)
    r = doc["logs"][-1]
    p = doc["proposal"]
    nominal = r["nominal_ok"]
    stage, reasons, probes = "", set(), []
    if doc["accepted"]:
        if not (r["ok"] and r["certificates"]["accepted"] and r["passed_2cm"] == 4):
            raise ValueError(f"Inconsistent certificate at {path}")
    elif not nominal:
        stage = "标称"
        reasons.update(r["failures"])
        if r["retained"]:
            if r["palm_p90_m"] > (0.026 if p["asset"] == "apple" else 0.014):
                reasons.add("palm")
            if r["three_finger"] < 0.8:
                reasons.add("wrap")
    elif r.get("passed_2cm") != 4:
        stage = "扰动"
        for direction, probe in r["probes_2cm"].items():
            if not probe["retained"]:
                reasons.update(probe["failures"])
                probes.append(direction)
    else:
        stage = "复验"
        reasons.add("replay")
    search = r["search_summary"]
    # The CPU-winning measurements replace the GPU winner in the last log entry.
    trials = [c.get("search_result", c) for c in doc["logs"]]
    return {
        "id": p["proposal_id"],
        "asset": p["asset"],
        "group": p["group"],
        "draw": p["redraw"],
        "seed": p["layout_seed"],
        "backend": doc["search_backend"],
        "success": doc["accepted"],
        "candidate": r["name"],
        "nominal": nominal,
        "passed_2cm": r.get("passed_2cm"),
        "hold": r["hold"],
        "palm_mm": 1000 * r["palm_p90_m"],
        "three_finger": r["three_finger"],
        "station_gap_cm": 100 * r["pelvis_gap"],
        "gap_cm": 100 * p["gap"],
        "right_cm": 100 * p["right"],
        "ticks": r["ticks"],
        "walk": r["station"]["walk_ticks"],
        "stage": stage,
        "failed_probes": "|".join(probes),
        "reasons": "|".join(sorted(reasons)),
        "search_ok": search["accepted"],
        "candidates": search["candidates"],
        "reused_candidates": search["resumed_candidates"],
        "reused_ticks": search["reused_ticks"],
        "probe_count": sum(len(c.get("probes_2cm", {})) for c in trials),
        "seconds": doc.get("seconds") or doc["summary"]["seconds"],
        "end": path.stat().st_mtime,
    }


def classify(attempts):
    """Collapse GPU and CPU on the same physical draw, never merge different draws."""
    layouts = {}
    for row in attempts:
        key = row["id"], row["draw"]
        by_backend = layouts.setdefault(key, {})
        if row["backend"] in by_backend:
            raise ValueError(f"Duplicate {key} {row['backend']}")
        by_backend[row["backend"]] = row
    first, lost, pending, paired = [], [], [], []
    for key, entry in layouts.items():
        gpu, cpu = entry.get("gpu"), entry.get("cpu")
        if gpu and not gpu["success"] and not cpu:
            pending.append(gpu)
            continue
        if cpu and gpu:
            if gpu["success"] or gpu["seed"] != cpu["seed"]:
                raise ValueError(f"Invalid retry {key}")
            paired.append((gpu, cpu))
        row = cpu or gpu
        if not key[1]:
            first.append(row)
        if not row["success"]:
            lost.append(row)
    return first, lost, pending, paired


def pct(a, n):
    return f"{a}/{n}（{a / n:.1%}）" if n else "—"


def save(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def monitor(root, out, cache):
    status = read(root / "status.json")
    meta = root / "collection"
    # Rejection and accepted output names are distinct and both publish atomically.
    files = sorted((root / "episodes").glob("*/report.json")) + sorted(
        (meta / "rejects").glob("*.json")
    )
    for path in files:
        if path not in cache:
            cache[path] = record(path)
    attempts = sorted(
        [cache[p] for p in files],
        key=lambda x: (x["id"], x["draw"], x["backend"] == "cpu"),
    )
    triples = list((root / "videos").glob("*/manifest.json"))
    done = [r for r in attempts if r["success"]]
    first, lost, pending, paired = classify(attempts)
    gpu = [r for r in attempts if r["backend"] == "gpu" and not r["draw"]]
    initial_bad = [r for r in first if not r["success"]]
    count = len(done)
    target = status["target_physics"]
    stage = status["stage"]
    now = time.time()
    first_log = (meta / "physics.log").read_text().splitlines()
    start = (
        datetime.strptime(first_log[0][:19], "%Y-%m-%d %H:%M:%S").timestamp()
        if first_log
        else status["started"]
    )
    endpoint = status["updated"] if stage == "complete" else now
    physics_end = max((r["end"] for r in done), default=now) if count == target else now
    render_end = (
        max((p.stat().st_mtime for p in triples), default=now)
        if len(triples) == target
        else now
    )
    render_records = {}
    for line in (meta / "render.log").read_text().splitlines():
        if line.startswith('{"done":'):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not item["resumed"]:
                render_records[item["id"]] = item
    groups = []
    for asset, name in ASSETS.items():
        for grp in ["near", "far"]:

            def rows(items, a=asset, g=grp):
                return [r for r in items if r["asset"] == a and r["group"] == g]

            a, b, c = rows(gpu), rows(first), rows(done)
            groups.append(
                {
                    "asset": asset,
                    "group": grp,
                    "name": name + ("近" if grp == "near" else "远"),
                    "gpu_pass": sum(r["success"] for r in a),
                    "gpu_n": len(a),
                    "first_pass": sum(r["success"] for r in b),
                    "resolved": len(b),
                    "pending_cpu": len(rows(pending)),
                    "accepted": len(c),
                    "cpu_rescue_first": sum(
                        r["backend"] == "cpu" and r["success"] for r in b
                    ),
                    "redrawn_accepted": sum(r["draw"] > 0 for r in c),
                    "avg_worker_s": round(statistics.mean(r["seconds"] for r in c), 2)
                    if c
                    else None,
                    "avg_candidates": round(
                        statistics.mean(r["candidates"] for r in c), 2
                    )
                    if c
                    else None,
                    "avg_probes": round(statistics.mean(r["probe_count"] for r in c), 2)
                    if c
                    else None,
                }
            )
    matched = [
        (a, b)
        for a, b in paired
        if not a["search_ok"]
        and not b["search_ok"]
        and all(
            a[k] == b[k] for k in ("candidates", "probe_count", "ticks", "reused_ticks")
        )
    ]
    summary = {
        "stage": stage,
        "time": time.strftime("%F %T"),
        "elapsed_s": round(endpoint - start, 1),
        "physics_s": round(physics_end - start, 1),
        "video_elapsed_s": round(render_end - start, 1),
        "accepted": count,
        "triples": len(triples),
        "groups": groups,
        "first_ok": len(first) - len(initial_bad),
        "resolved": len(first),
        "gpu_direct": sum(r["success"] for r in gpu),
        "gpu_first": len(gpu),
        "lost_layouts": len(lost),
        "pending_cpu": len(pending),
        "fallback": len(paired),
        "rescued": sum(b["success"] for a, b in paired),
        "fallback_seconds": round(sum(b["seconds"] for a, b in paired), 2),
        "gpu_search_pass_cpu_rejected": sum(
            not r["success"] and r["search_ok"] and r["backend"] == "gpu"
            for r in attempts
        ),
        "matched_rejections": len(matched),
        "matched_gpu_s": round(sum(a["seconds"] for a, b in matched), 2),
        "matched_cpu_s": round(sum(b["seconds"] for a, b in matched), 2),
        "frames": sum(r["ticks"] for r in done),
        "candidates": sum(r["candidates"] for r in attempts),
        "probe_count": sum(r["probe_count"] for r in attempts),
        "reused_ticks": sum(r["reused_ticks"] for r in attempts),
        "physics_worker_s": round(sum(r["seconds"] for r in attempts), 2),
        "render_worker_s": round(sum(r["seconds"] for r in render_records.values()), 2),
        "stages": Counter(r["stage"] for r in initial_bad),
        "initial_reasons": Counter(
            f for r in initial_bad for f in r["reasons"].split("|") if f
        ),
    }
    table = [
        "# Pick-and-Hold 采集监控",
        "",
        f"{summary['time']} · {stage} · 物理入库 {count}/{target} · 三外观验收 {len(triples)}/{target} 组，共 {3 * len(triples)} 段视频。",
        "",
        "首个布局允许在原地用 CPU 重搜。仍失败才换布局。补采成功不会把首试失败改成成功。原布局尚在等待 CPU 回退时不进入已判定分母。同一布局内教师可以搜索多个候选。",
        "",
        "| 分组 | GPU 路径直接入库 | 首布局最终成功 | 原布局 CPU 救回 | 换布局后入库 | 已入库 | 入库任务进程均秒 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        table.append(
            f"| {g['name']} | {pct(g['gpu_pass'], g['gpu_n'])} | {pct(g['first_pass'], g['resolved'])} | {g['cpu_rescue_first']} | {g['redrawn_accepted']} | {g['accepted']} | {g['avg_worker_s'] or '—'} |"
        )
    table += [
        f"| 合计 | {pct(summary['gpu_direct'], len(gpu))} | {pct(summary['first_ok'], len(first))} | {sum(g['cpu_rescue_first'] for g in groups)} | {sum(g['redrawn_accepted'] for g in groups)} | {count} | — |",
        "",
        f"所有布局含补采，CPU 回退已判定 {len(paired)} 次，救回 {summary['rescued']} 次，另有 {len(pending)} 次等待回退。共淘汰 {len(lost)} 个不同布局。",
        "",
        "## 墙钟与进程耗时",
        "",
        f"从首次启动累计 {summary['elapsed_s'] / 60:.1f} 分钟。物理 {count * 60 / max(1, summary['physics_s']):.2f} 条/分钟，渲染验收 {len(triples) * 60 / max(1, summary['video_elapsed_s']):.2f} 组/分钟。按各自完成时间截断，两项同时推进。",
        "",
        f"已结束任务的物理进程耗时合计 {summary['physics_worker_s']:.1f} 秒，其中 CPU 回退 {summary['fallback_seconds']:.1f} 秒。渲染进程合计 {summary['render_worker_s']:.1f} 秒。多进程累计秒数不代表实际等待时间。",
        "",
        f"同一布局、候选数、探测数、长度及标称复用拍数相同，且两条路径均在搜索阶段被拒的 {len(matched)} 对，GPU 路径 {summary['matched_gpu_s']:.2f} 秒，CPU 路径 {summary['matched_cpu_s']:.2f} 秒。该子集不含成功布局的终验和渲染。",
        "",
        "## 首布局不通过的原因",
        "",
        "按同布局 CPU 重搜的最终结果记录。标称未通过时只列搜索器选出的诊断候选。扰动失败按方向取并集，原因可重叠。",
        "",
        "| 槽位 | 阶段 | 诊断候选 | 扰动失败方向 | 原因 |",
        "|---|---|---|---|---|",
    ]
    for r in initial_bad:
        why = "、".join(REASONS.get(k, k) for k in r["reasons"].split("|"))
        table.append(
            f"| {r['id']} | {r['stage']} | {r['candidate']} | {r['failed_probes'].replace('|', '、') or '—'} | {why} |"
        )
    if not initial_bad:
        table.append("| 暂无 | — | — | — | — |")
    save(out / "progress.md", "\n".join(table) + "\n")
    save(
        out / "progress.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    if attempts:
        fp = io.StringIO()
        writer = csv.DictWriter(fp, fieldnames=list(attempts[0]))
        writer.writeheader()
        writer.writerows(attempts)
        save(out / "attempts.csv", fp.getvalue())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    last = None
    cache = {}
    while True:
        s = monitor(args.root, args.out, cache)
        current = tuple(
            s[k]
            for k in (
                "stage",
                "accepted",
                "triples",
                "fallback",
                "rescued",
                "lost_layouts",
            )
        )
        if last != current:
            print(s["time"], *current, flush=True)
            last = current
        if args.interval <= 0 or s["stage"] == "complete":
            break
        if s["stage"] == "failed":
            raise SystemExit("Producer stopped, inspect supervisor logs.")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
