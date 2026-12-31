#!/usr/bin/env python3
"""Aggregate official RoboDojo _result.json files for RUHL wave triage.

Scans `<eval_root>/<task>/<policy_name>/arx_x5/<seed>_ckpt_name=no-checkpoint,action_type=joint/<run_tag>/_result.json`,
validates layout uniqueness and score finiteness, prints a failure-triage table
sorted by lowest mean score first, and optionally exports Markdown and CSV reports.

Usage:
  python harness/summarize_eval.py \
    --eval-root /path/to/RoboDojo/eval_result/RoboDojo \
    --policy-name RUHL \
    --out-md eval_progress.md \
    --out-csv eval_progress.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class RunSummary:
    task: str
    seed: int
    run_tag: str
    episodes: int
    successes: int
    sr_pct: float
    mean_score: float


def load_run(result_json: Path, task: str, seed: int, run_tag: str) -> RunSummary:
    data = json.loads(result_json.read_text())
    details = data.get("details", {})
    n = len(details)
    if n == 0:
        raise ValueError(f"Empty details in {result_json}")
    layout_ids = {v.get("layout_id") for v in details.values()}
    if None not in layout_ids and len(layout_ids) != n:
        raise ValueError(f"Duplicate layout_id detected in {result_json}")
    succ = 0
    total_score = 0.0
    for rec in details.values():
        s = float(rec["score"])
        if not math.isfinite(s):
            raise ValueError(f"Non-finite score in {result_json}")
        succ += int(bool(rec["success"]))
        total_score += s
    return RunSummary(
        task=task,
        seed=seed,
        run_tag=run_tag,
        episodes=n,
        successes=succ,
        sr_pct=round(100.0 * succ / n, 2),
        mean_score=round(100.0 * total_score / n, 2),
    )


def discover_runs(eval_root: Path, policy_name: str, tag_prefix: str = "") -> list[RunSummary]:
    runs: list[RunSummary] = []
    if not eval_root.exists():
        raise SystemExit(f"Eval root does not exist: {eval_root}")
    for task_dir in sorted(p for p in eval_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        arx_dir = task_dir / policy_name / "arx_x5"
        if not arx_dir.exists():
            continue
        for seed_dir in sorted(arx_dir.glob("*_ckpt_name=no-checkpoint,action_type=joint")):
            seed_str = seed_dir.name.split("_", 1)[0]
            if not seed_str.isdigit():
                continue
            seed = int(seed_str)
            for tag_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
                if tag_prefix and not tag_dir.name.startswith(tag_prefix):
                    continue
                rf = tag_dir / "_result.json"
                if rf.exists():
                    runs.append(load_run(rf, task_dir.name, seed, tag_dir.name))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate official RoboDojo evaluation results for RUHL.")
    ap.add_argument("--eval-root", required=True, help="Path to eval_result/RoboDojo directory")
    ap.add_argument("--policy-name", default="RUHL", help="Policy subdirectory name (default: RUHL)")
    ap.add_argument("--tag-prefix", default="", help="Optional run tag prefix filter")
    ap.add_argument("--out-md", default="", help="Optional path to write Markdown report")
    ap.add_argument("--out-csv", default="", help="Optional path to write CSV report")
    args = ap.parse_args()

    runs = discover_runs(Path(args.eval_root).resolve(), args.policy_name, args.tag_prefix)
    if not runs:
        raise SystemExit("No matching _result.json files found.")

    # Sort lowest score first for immediate failure triage.
    runs.sort(key=lambda r: (r.mean_score, r.task, r.seed))
    total_ep = sum(r.episodes for r in runs)
    total_succ = sum(r.successes for r in runs)
    unweighted_mean = sum(r.mean_score for r in runs) / len(runs)

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    header = (
        f"RUHL Eval Summary ({ts}) | runs={len(runs)} | episodes={total_ep} | "
        f"success={total_succ}/{total_ep} ({100.0 * total_succ / max(1, total_ep):.1f}%) | "
        f"unweighted_mean={unweighted_mean:.2f}%"
    )
    print(header)
    print(f"{'Task':<36} {'Seed':>4} {'Ep':>4} {'SR%':>6} {'Mean%':>7}  Tag")
    print("-" * 78)
    for r in runs:
        print(f"{r.task:<36} {r.seed:>4} {r.episodes:>4} {r.sr_pct:>6.1f} {r.mean_score:>7.2f}  {r.run_tag}")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["task", "seed", "run_tag", "episodes", "successes", "sr_pct", "mean_score"])
            for r in runs:
                w.writerow([r.task, r.seed, r.run_tag, r.episodes, r.successes, r.sr_pct, r.mean_score])
        print(f"Wrote CSV: {out_csv}")

    if args.out_md:
        lines = [
            "# RUHL Evaluation Triage Report",
            "",
            header,
            "",
            "| Task | Seed | Episodes | Success Rate | Mean Score | Run Tag |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
        for r in runs:
            lines.append(
                f"| `{r.task}` | {r.seed} | {r.episodes} | `{r.sr_pct:.1f}%` | `{r.mean_score:.2f}%` | `{r.run_tag}` |"
            )
        out_md = Path(args.out_md)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote Markdown: {out_md}")


if __name__ == "__main__":
    main()
