#!/usr/bin/env python3
"""Live terminal watcher for Transformer Snake Colab runs.

Usage:
    python3 /Users/elichen/code/perfect_snake/transformer_snake/watch.py
    python3 /Users/elichen/code/perfect_snake/transformer_snake/watch.py --once
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

EXP_ROOT = Path("/Users/elichen/code/perfect_snake/experiments_tx")


def _load_metrics(metrics_path: Path) -> tuple[list[dict], list[dict]]:
    trains, evals = [], []
    if not metrics_path.exists():
        return trains, evals
    for line in metrics_path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "eval":
            evals.append(rec)
        elif rec.get("type") == "train":
            trains.append(rec)
    return trains, evals


def _render_run(run_dir: Path) -> str:
    name = run_dir.name
    trains, evals = _load_metrics(run_dir / "metrics.jsonl")
    log_path = run_dir / "train.log"
    mtime = log_path.stat().st_mtime if log_path.exists() else 0.0
    age_s = int(time.time() - mtime) if mtime else -1
    age_str = f"{age_s}s ago" if age_s >= 0 else "no sync yet"

    lines = [f"=== {name} (last sync: {age_str}) ==="]
    if trains:
        t = trains[-1]
        best_max = max(r.get("nat_best_max", r.get("nat_max", 0)) for r in trains)
        lines.append(
            f"  Latest train: step={t['step']/1e6:6.2f}M (u={t['update']})  sps={t['sps']:.0f}  lr={t['lr']:.2e}"
        )
        lines.append(
            f"  Natural:      mean={t['nat_score']:5.1f}  max={t.get('nat_max', 0):3d}  "
            f"best={best_max:3d}  spf={t['nat_spf']:5.1f}  win={t['nat_win']*100:4.1f}%"
        )
        lines.append(
            f"  Health:       ev={t['ev']:.3f}  kl={t['kl']:.4f}  cf={t['clipfrac']:.3f}  "
            f"ent={t['ent']:.3f}  fl={t['aux_flood']:.4f}  tail={t.get('aux_tail',0):.4f}  "
            f"gf100k={t.get('greedy_fatal_100k',0):.2f}  rsurv={t.get('rep_surv',0)*100:4.1f}%  "
            f"new_w={t.get('inproj_new_norm',0):.4f}"
        )
        lines.append("  Recent train steps:")
        for r in trains[-6:]:
            lines.append(
                f"    {r['step']/1e6:6.2f}M | nat={r['nat_score']:5.1f} w={r['nat_win']*100:4.1f}% "
                f"spf={r['nat_spf']:4.1f} ev={r['ev']:.3f} gf100k={r.get('greedy_fatal_100k',0):4.2f} "
                f"tail={r.get('aux_tail',0):.4f} new_w={r.get('inproj_new_norm',0):.4f}"
            )
    else:
        lines.append("  (waiting for first synced train log)")

    if evals:
        lines.append("  Deterministic 20-seed evals:")
        for e in evals[-6:]:
            d = e.get("death_reasons", {})
            lines.append(
                f"    {e['step']/1e6:6.2f}M | wins={e['wins']:2d}/{e['episodes']} "
                f"mean={e['mean_score']:5.1f} med={e['median_score']:5.1f} "
                f"min={e['min_score']:3d} max={e['max_score']:3d} "
                f"spf={str(e['steps_per_food']):>5s} "
                f"deaths=w{d.get('wall',0)}/s{d.get('self',0)}/st{d.get('stall',0)} "
                f"blunders={e.get('avoidable_adjacent_blunders', 0)}"
            )
    return "\n".join(lines)


def _latest_runs(n: int = 2) -> list[str]:
    scored = []
    for d in EXP_ROOT.iterdir():
        if not d.is_dir():
            continue
        mp = d / "metrics.jsonl"
        lp = d / "train.log"
        mt = max(mp.stat().st_mtime if mp.exists() else 0.0, lp.stat().st_mtime if lp.exists() else 0.0)
        if mt > 0:
            scored.append((mt, d.name))
    scored.sort(reverse=True)
    return [name for _, name in scored[:n]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=str, default="auto", help="'auto' for latest 2 active runs, or comma-separated names")
    p.add_argument("--interval", type=float, default=10.0)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()

    while True:
        run_names = _latest_runs(2) if args.runs == "auto" else [r.strip() for r in args.runs.split(",") if r.strip()]
        out = [f"Snake Transformer Live Watch  ({time.strftime('%H:%M:%S')})"]
        out.append("-" * 92)
        for rn in run_names:
            out.append(_render_run(EXP_ROOT / rn))
            out.append("")
        text = "\n".join(out)
        if not args.once:
            os.system("clear")
        print(text, flush=True)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
