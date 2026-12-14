"""Deterministic greedy evaluator for SnakeTransformerPolicy.

Runs directly against the reference `snake_env.SnakeEnv` so seed suites
(e.g. 200001-200200, 600-seed regression, 5000-seed certification) have
identical RNG/food sequences to `perfect_snake/eval.py` and `DONE_BAR.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Ensure parent repo (perfect_snake) is importable for reference SnakeEnv
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from snake_env import SnakeEnv  # noqa: E402
from transformer_snake.fast_env import (  # noqa: E402
    extract_compact_obs_from_snake_env,
    extract_compact_obs_v2_from_snake_env,
)
from transformer_snake.model import SnakeTransformerPolicy, TransformerConfig  # noqa: E402


FILL_BUCKET_EDGES = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
FILL_BUCKET_NAMES = ["0-50", "50-80", "80-95", "95-100"]


def wilson_ci_95(wins: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _bfs_shortest_path_to_food(env: SnakeEnv) -> Optional[int]:
    """Shortest path length from head to food avoiding occupied cells (tail vacates if >1 step)."""
    fr, fc = env.food_pos
    if fr < 0:
        return None
    n = env.n
    hr, hc = env.snake_head
    if (hr, hc) == (fr, fc):
        return 0
    occ = env._occ
    vis = np.zeros((n, n), dtype=bool)
    vis[hr, hc] = True
    q = deque([(hr, hc, 0)])
    while q:
        r, c, d = q.popleft()
        nd = d + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and not vis[nr, nc]:
                if nr == fr and nc == fc:
                    return nd
                if not occ[nr, nc]:
                    vis[nr, nc] = True
                    q.append((nr, nc, nd))
    return None


def _fill_bucket_idx(fill: float) -> int:
    for i, (lo, hi) in enumerate(FILL_BUCKET_EDGES):
        if lo <= fill < hi:
            return i
    return len(FILL_BUCKET_EDGES) - 1


def _adjacent_hazards(env: SnakeEnv) -> list[str]:
    """Classify the 3 relative moves [left, straight, right] from current state.

    Returns one of: 'wall', 'self', 'safe_tail' (vacating tail only — invisible to pure actor),
    or 'safe_free' (visibly empty or food cell).
    """
    n = env.n
    hr, hc = env.snake_head
    tail = env.snake[-1]
    out = []
    for delta in (-1, 0, 1):
        nd = (env.direction + delta) % 4
        dr, dc = SnakeEnv.DIRECTIONS[nd]
        nr, nc = hr + dr, hc + dc
        if not (0 <= nr < n and 0 <= nc < n):
            out.append("wall")
        elif env._occ[nr, nc]:
            if (nr, nc) == tail and (nr, nc) != env.food_pos:
                out.append("safe_tail")
            else:
                out.append("self")
        else:
            out.append("safe_free")
    return out


@torch.no_grad()
def evaluate_policy_on_seeds(
    policy: SnakeTransformerPolicy,
    seeds: list[int],
    board_size: int = 20,
    device: str | torch.device = "cpu",
    batch_envs: int = 64,
    max_steps: int = 100_000,
    use_bf16: bool = False,
    use_fp16: bool = False,
    compile_model: bool = False,
    compute_shortest_path_ratio: bool = False,
    stop_after_failures: int = 0,
) -> dict:
    """Evaluate `policy` deterministically (greedy argmax) on exact reference `SnakeEnv` seeds."""
    policy_was_training = policy.training
    policy.eval()
    dev = torch.device(device)
    amp_enabled = (use_bf16 or use_fp16) and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    eval_fn = torch.compile(policy, mode="default") if compile_model else policy
    area = board_size * board_size
    max_score_possible = area - 3

    t0 = time.time()

    scores: list[int] = []
    ep_steps_list: list[int] = []
    win_steps_list: list[int] = []
    wins = 0
    failures: list[dict] = []
    death_reasons = {"wall": 0, "self": 0, "stall": 0, "max_steps": 0}
    death_fill_buckets = [0] * 10
    avoidable_blunders = 0
    blunder_visibly_free = 0
    blunder_vacating_tail_only = 0
    death_trapped_no_safe = 0

    # Fill-stratified steps/food accumulators (ordinary starts)
    bucket_steps = [0, 0, 0, 0]
    bucket_foods = [0, 0, 0, 0]
    sp_actual_steps = 0
    sp_shortest_steps = 0

    total_seeds = len(seeds)
    next_seed_ptr = 0
    stopped_early = False

    # Active slots
    n_slots = min(batch_envs, total_seeds)
    envs: list[Optional[SnakeEnv]] = [None] * n_slots
    slot_seeds: list[int] = [0] * n_slots
    slot_steps_this_food: list[int] = [0] * n_slots
    slot_sp_this_food: list[Optional[int]] = [None] * n_slots
    slot_food_start_fill: list[float] = [0.0] * n_slots

    def _spawn_slot(i: int) -> bool:
        nonlocal next_seed_ptr
        if next_seed_ptr >= total_seeds or stopped_early:
            envs[i] = None
            return False
        s = seeds[next_seed_ptr]
        next_seed_ptr += 1
        env = SnakeEnv(
            n=board_size,
            gamma=0.999,
            alpha=0.2,
            curriculum_prob=0.0,
            flood_fill_obs=False,
            head_centered=False,
        )
        env.reset(seed=s)
        envs[i] = env
        slot_seeds[i] = s
        slot_steps_this_food[i] = 0
        slot_food_start_fill[i] = env.snake_length / float(area)
        slot_sp_this_food[i] = _bfs_shortest_path_to_food(env) if compute_shortest_path_ratio else None
        return True

    for i in range(n_slots):
        _spawn_slot(i)

    obs_v2 = policy.cfg.obs_version >= 2
    boards_np = np.zeros((n_slots, area), dtype=np.int16 if obs_v2 else np.uint8)
    head_np = np.zeros((n_slots,), dtype=np.int64)
    len_np = np.zeros((n_slots,), dtype=np.int16)
    stall_np = np.zeros((n_slots,), dtype=np.float32) if obs_v2 else None

    while True:
        active_indices = [i for i, e in enumerate(envs) if e is not None]
        if not active_indices:
            break

        m = len(active_indices)
        for k, slot_i in enumerate(active_indices):
            if obs_v2:
                b, h, l, sf, _ = extract_compact_obs_v2_from_snake_env(envs[slot_i], flipped=False, include_flood=False)
                boards_np[k] = b
                head_np[k] = h
                len_np[k] = l
                stall_np[k] = sf
            else:
                b, h, l, _ = extract_compact_obs_from_snake_env(envs[slot_i], flipped=False, include_flood=False)
                boards_np[k] = b
                head_np[k] = h
                len_np[k] = l

        # When compiled, always pass fixed batch size n_slots to prevent graph recompilations
        pad_n = n_slots if compile_model else m
        if compile_model and m < n_slots:
            boards_np[m:n_slots] = boards_np[0]
            head_np[m:n_slots] = head_np[0]
            len_np[m:n_slots] = len_np[0]
            if obs_v2:
                stall_np[m:n_slots] = stall_np[0]

        b_t = torch.from_numpy(boards_np[:pad_n]).to(dev, non_blocking=True)
        h_t = torch.from_numpy(head_np[:pad_n]).to(dev, non_blocking=True)
        l_t = torch.from_numpy(len_np[:pad_n]).to(dev, non_blocking=True)
        s_t = torch.from_numpy(stall_np[:pad_n]).to(dev, non_blocking=True) if obs_v2 else None

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            if obs_v2:
                logits, _ = eval_fn(b_t, h_t, l_t, return_flood=False, stall_frac=s_t)
            else:
                logits, _ = eval_fn(b_t, h_t, l_t, return_flood=False)
        actions = torch.argmax(logits[:m], dim=-1).cpu().numpy()

        for k, slot_i in enumerate(active_indices):
            env = envs[slot_i]
            assert env is not None
            act = int(actions[k])
            pre_hazards = None
            pre_fill = env.snake_length / float(area)
            if True:
                # Cheap check only when step terminates; snapshot hazards if needed
                prev_score = env.score
                prev_len = env.snake_length
                # We compute hazards lazily only if death happens by checking before step?
                # Wait: checking 3 neighbors is O(1) (~1us), negligible!
                pre_hazards = _adjacent_hazards(env)

            _, _, terminated, truncated, info = env.step(act)
            slot_steps_this_food[slot_i] += 1
            reason = info.get("reason")

            if env.score > prev_score:
                b_idx = _fill_bucket_idx(slot_food_start_fill[slot_i])
                bucket_steps[b_idx] += slot_steps_this_food[slot_i]
                bucket_foods[b_idx] += 1
                if compute_shortest_path_ratio and slot_sp_this_food[slot_i] is not None and slot_sp_this_food[slot_i] > 0:
                    sp_actual_steps += slot_steps_this_food[slot_i]
                    sp_shortest_steps += slot_sp_this_food[slot_i]
                slot_steps_this_food[slot_i] = 0
                slot_food_start_fill[slot_i] = env.snake_length / float(area)
                if not terminated:
                    slot_sp_this_food[slot_i] = (
                        _bfs_shortest_path_to_food(env) if compute_shortest_path_ratio else None
                    )

            done = terminated or truncated or (env.total_steps >= max_steps)
            if done:
                if not terminated and not truncated and env.total_steps >= max_steps:
                    reason = "max_steps"
                scores.append(int(env.score))
                ep_steps_list.append(int(env.total_steps))
                if reason == "win":
                    wins += 1
                    win_steps_list.append(int(env.total_steps))
                else:
                    r_key = reason if reason in death_reasons else "self"
                    death_reasons[r_key] += 1
                    fill_decile = min(9, int((prev_len / float(area)) * 10.0))
                    death_fill_buckets[fill_decile] += 1
                    has_free = ("safe_free" in pre_hazards) if pre_hazards else False
                    has_tail = ("safe_tail" in pre_hazards) if pre_hazards else False
                    if r_key in ("wall", "self"):
                        if has_free:
                            avoidable_blunders += 1
                            blunder_visibly_free += 1
                        elif has_tail:
                            avoidable_blunders += 1
                            blunder_vacating_tail_only += 1
                        else:
                            death_trapped_no_safe += 1
                    failures.append({
                        "seed": slot_seeds[slot_i],
                        "score": int(env.score),
                        "length": int(prev_len),
                        "fill": round(pre_fill, 4),
                        "steps": int(env.total_steps),
                        "reason": r_key,
                        "action": act,
                        "adjacent": pre_hazards,
                    })
                    if stop_after_failures > 0 and len(failures) >= stop_after_failures:
                        stopped_early = True

                _spawn_slot(slot_i)

        if stopped_early:
            break

    if policy_was_training:
        policy.train()

    n_done = len(scores)
    total_steps_all = sum(ep_steps_list)
    total_score_all = sum(scores)
    win_rate = (wins / n_done) if n_done > 0 else 0.0
    ci_lo, ci_hi = wilson_ci_95(wins, n_done)
    steps_per_food = (total_steps_all / total_score_all) if total_score_all > 0 else float("inf")

    spf_by_fill = {}
    for i, name in enumerate(FILL_BUCKET_NAMES):
        spf_by_fill[name] = round(bucket_steps[i] / bucket_foods[i], 2) if bucket_foods[i] > 0 else None

    result = {
        "episodes": n_done,
        "requested_episodes": total_seeds,
        "stopped_early": stopped_early,
        "wins": wins,
        "win_rate": round(win_rate, 6),
        "wilson95": [round(ci_lo, 4), round(ci_hi, 4)],
        "rule_of_three_95_upper_p": round(3.0 / n_done, 6) if (n_done > 0 and wins == n_done) else None,
        "mean_score": round(float(np.mean(scores)), 2) if scores else 0.0,
        "median_score": round(float(np.median(scores)), 2) if scores else 0.0,
        "min_score": int(min(scores)) if scores else 0,
        "max_score": int(max(scores)) if scores else 0,
        "max_possible_score": max_score_possible,
        "steps_per_food": round(steps_per_food, 2) if math.isfinite(steps_per_food) else None,
        "steps_per_food_by_fill": spf_by_fill,
        "mean_win_steps": round(float(np.mean(win_steps_list)), 1) if win_steps_list else None,
        "p95_win_steps": round(float(np.percentile(win_steps_list, 95)), 1) if win_steps_list else None,
        "death_reasons": death_reasons,
        "death_fill_buckets": death_fill_buckets,
        "avoidable_adjacent_blunders": avoidable_blunders,
        "blunder_visibly_free": blunder_visibly_free,
        "blunder_vacating_tail_only": blunder_vacating_tail_only,
        "death_trapped_no_safe": death_trapped_no_safe,
        "blunders_per_100k": round(1e5 * avoidable_blunders / total_steps_all, 2) if total_steps_all > 0 else 0.0,
        "visibly_free_blunders_per_100k": round(1e5 * blunder_visibly_free / total_steps_all, 2) if total_steps_all > 0 else 0.0,
        "reach_50": round(sum(1 for s in scores if (s + 3) >= 0.50 * area) / n_done, 4) if n_done > 0 else 0.0,
        "reach_80": round(sum(1 for s in scores if (s + 3) >= 0.80 * area) / n_done, 4) if n_done > 0 else 0.0,
        "reach_95": round(sum(1 for s in scores if (s + 3) >= 0.95 * area) / n_done, 4) if n_done > 0 else 0.0,
        "shortest_path_ratio": (
            round(sp_actual_steps / sp_shortest_steps, 3) if sp_shortest_steps > 0 else None
        ),
        "elapsed_s": round(time.time() - t0, 2),
        "failed_seeds": [f["seed"] for f in failures],
        "sample_failures": failures[:20],
    }
    return result


def load_policy_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[SnakeTransformerPolicy, dict]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if "model_config" in ckpt:
        cfg = TransformerConfig.from_dict(ckpt["model_config"])
        state = ckpt["model_state_dict"]
    else:
        raise ValueError(f"Checkpoint {path} missing 'model_config'")
    policy = SnakeTransformerPolicy(cfg).to(device)
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, ckpt


def parse_seed_ranges(ranges_str: str) -> list[int]:
    """Parse '200001:200' or '20001:100,30001:100' into list of integer seeds."""
    seeds: list[int] = []
    for part in ranges_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            _, part = part.split("=", 1)
        start_s, count_s = part.split(":")
        start, count = int(start_s), int(count_s)
        seeds.extend(range(start, start + count))
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic greedy audit for Transformer Snake")
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--seeds", type=str, default="200001:200", help="Seed ranges start:count,...")
    parser.add_argument("--extra-seeds", type=str, default="", help="Comma-separated individual seeds")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-envs", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=100_000)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Compile model with fixed padded batch size")
    parser.add_argument("--shortest-path-ratio", action="store_true")
    parser.add_argument("--stop-after-failures", type=int, default=0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    policy, ckpt = load_policy_checkpoint(args.checkpoint, device=args.device)
    seeds = parse_seed_ranges(args.seeds)
    if args.extra_seeds.strip():
        seeds.extend(int(x.strip()) for x in args.extra_seeds.split(",") if x.strip())

    res = evaluate_policy_on_seeds(
        policy=policy,
        seeds=seeds,
        board_size=policy.board_size,
        device=args.device,
        batch_envs=args.batch_envs,
        max_steps=args.max_steps,
        use_bf16=args.bf16,
        use_fp16=args.fp16,
        compile_model=args.compile,
        compute_shortest_path_ratio=args.shortest_path_ratio,
        stop_after_failures=args.stop_after_failures,
    )
    res["checkpoint"] = str(args.checkpoint)
    res["model_config"] = policy.cfg.to_dict()
    res["global_step"] = ckpt.get("global_step")

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
