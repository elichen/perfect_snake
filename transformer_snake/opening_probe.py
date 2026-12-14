"""Fast deterministic opening probe on 1,024 natural starts (stops at score >= 2 or termination).

Measures score-0/1 stalls, opening collisions, 4-cell spinning cycles, and first-food latency
using exact reference `snake_env.SnakeEnv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from snake_env import SnakeEnv  # noqa: E402
from transformer_snake.fast_env import (  # noqa: E402
    extract_compact_obs_from_snake_env,
    extract_compact_obs_v2_from_snake_env,
)
from transformer_snake.model import SnakeTransformerPolicy, TransformerConfig  # noqa: E402


def run_opening_probe(
    ckpt_path: str | Path,
    seed_start: int = 900001,
    n_seeds: int = 1024,
    target_score: int = 2,
    device: str = "cuda",
    use_fp16: bool = False,
    batch_envs: int = 128,
) -> dict:
    t0 = time.time()
    dev = torch.device(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TransformerConfig(**ck["model_config"])
    model = SnakeTransformerPolicy(cfg).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    obs_v2 = cfg.obs_version >= 2
    n = cfg.board_size
    area = n * n
    amp_enabled = use_fp16 and dev.type == "cuda"
    amp_dtype = torch.float16 if use_fp16 else torch.float32

    seeds = list(range(seed_start, seed_start + n_seeds))
    reached = 0
    stalls_s0 = 0
    stalls_s1 = 0
    coll_wall = 0
    coll_self = 0
    cycles_4 = 0
    first_food_steps: list[int] = []
    reach_steps: list[int] = []

    for start in range(0, len(seeds), batch_envs):
        batch_seeds = seeds[start : start + batch_envs]
        B = len(batch_seeds)
        envs = [SnakeEnv(n=n) for _ in range(B)]
        for e, sd in zip(envs, batch_seeds):
            e.reset(seed=sd)
        active = [True] * B
        got_s1 = [False] * B
        hist = [deque(maxlen=24) for _ in range(B)]
        had_cycle4 = [False] * B

        b_np = np.empty((B, area), dtype=np.int16 if obs_v2 else np.uint8)
        h_np = np.empty((B,), dtype=np.int64)
        l_np = np.empty((B,), dtype=np.int64)
        sf_np = np.empty((B,), dtype=np.float32) if obs_v2 else None

        while any(active):
            act_idx = [i for i, a in enumerate(active) if a]
            M = len(act_idx)
            for k, i in enumerate(act_idx):
                e = envs[i]
                if obs_v2:
                    b, h, l, sf = extract_compact_obs_v2_from_snake_env(e)[:4]
                    b_np[k] = b
                    h_np[k] = h
                    l_np[k] = l
                    sf_np[k] = sf
                else:
                    b, h, l = extract_compact_obs_from_snake_env(e)[:3]
                    b_np[k] = b
                    h_np[k] = h
                    l_np[k] = l
                hist[i].append(e.snake[0])
                if not had_cycle4[i] and len(hist[i]) == 24 and len(set(hist[i])) <= 4:
                    had_cycle4[i] = True

            bt = torch.from_numpy(b_np[:M]).to(dev)
            ht = torch.from_numpy(h_np[:M]).to(dev)
            lt = torch.from_numpy(l_np[:M]).to(dev)
            sft = torch.from_numpy(sf_np[:M]).to(dev) if obs_v2 else None
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, _ = model(bt, ht, lt, return_flood=False, stall_frac=sft)
                acts = logits.argmax(dim=-1).cpu().numpy()

            for k, i in enumerate(act_idx):
                e = envs[i]
                _, _, term, trunc, info = e.step(int(acts[k]))
                if not got_s1[i] and e.score >= 1:
                    got_s1[i] = True
                    first_food_steps.append(int(e.total_steps))
                if term or trunc:
                    active[i] = False
                    rs = info.get("reason", "unknown")
                    if rs == "stall":
                        if e.score == 0:
                            stalls_s0 += 1
                        else:
                            stalls_s1 += 1
                    elif rs == "wall":
                        coll_wall += 1
                    elif rs == "self":
                        coll_self += 1
                    if had_cycle4[i]:
                        cycles_4 += 1
                elif e.score >= target_score:
                    active[i] = False
                    reached += 1
                    reach_steps.append(int(e.total_steps))
                    if had_cycle4[i]:
                        cycles_4 += 1

    stalls_tot = stalls_s0 + stalls_s1
    coll_tot = coll_wall + coll_self
    report = {
        "checkpoint": str(ckpt_path),
        "global_step": int(ck.get("global_step", 0)),
        "seeds": f"{seed_start}:{n_seeds}",
        "target_score": target_score,
        "reached_target": reached,
        "reach_rate": round(reached / max(1, n_seeds), 5),
        "stalls": stalls_tot,
        "stalls_score0": stalls_s0,
        "stalls_score1": stalls_s1,
        "stall_rate": round(stalls_tot / max(1, n_seeds), 5),
        "collisions": coll_tot,
        "coll_wall": coll_wall,
        "coll_self": coll_self,
        "cycles_4cell": cycles_4,
        "first_food_mean_steps": round(float(np.mean(first_food_steps)), 2) if first_food_steps else 0.0,
        "first_food_p95_steps": round(float(np.percentile(first_food_steps, 95)), 1) if first_food_steps else 0.0,
        "first_food_max_steps": int(max(first_food_steps)) if first_food_steps else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--seed-start", type=int, default=900001)
    p.add_argument("--n-seeds", type=int, default=1024)
    p.add_argument("--target-score", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--batch-envs", type=int, default=128)
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()
    rep = run_opening_probe(
        args.checkpoint,
        seed_start=args.seed_start,
        n_seeds=args.n_seeds,
        target_score=args.target_score,
        device=args.device,
        use_fp16=args.fp16,
        batch_envs=args.batch_envs,
    )
    print(json.dumps(rep, indent=2), flush=True)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
