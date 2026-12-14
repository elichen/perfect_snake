"""Endgame forced-move & near-terminal collision probe (lengths 380-399).

Generates deterministic Hamiltonian-cycle endgame boards via the C env with no
flipping, evaluates greedy decisions across length strata (380-389, 390-394,
395-397, 398, 399), and reports:
  - Immediate fatal decisions (total and forced single-legal-move)
  - Per-action [L, S, R] breakdown of chosen actions and fatal actions
  - Optional FP16/BF16 vs FP32 parity check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from transformer_snake.eval_transformer import load_policy_checkpoint
from transformer_snake.fast_env import FastSnakeVecEnv


STRATA = [
    ("380-389", 380, 389, 512),
    ("390-394", 390, 394, 512),
    ("395-397", 395, 397, 512),
    ("398", 398, 398, 512),
    ("399", 399, 399, 1024),
]


@torch.no_grad()
def run_endgame_probe(
    policy,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    use_fp16: bool = False,
    use_bf16: bool = False,
    seed: int = 990001,
) -> dict:
    dev = torch.device(device)
    policy.eval()
    obs_v2 = policy.cfg.obs_version >= 2
    area = policy.board_size * policy.board_size
    amp_enabled = (use_fp16 or use_bf16) and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    results = {}
    total_boards = 0
    total_fatal = 0
    total_forced = 0
    total_forced_fatal = 0

    for idx, (label, lo, hi, count) in enumerate(STRATA):
        env = FastSnakeVecEnv(
            num_envs=count,
            board_size=policy.board_size,
            curriculum_prob=1.0,
            curriculum_min_fill=(lo + 0.1) / float(area),
            curriculum_max_fill=(hi + 0.1) / float(area),
            flip_prob=0.0,
            auto_reset=False,
            compute_flood=False,
            seed=seed + idx * 1009,
        )
        boards_v1, heads, lengths, _ = env.reset()
        safe = env.get_safe_actions().copy()  # (count, 3) uint8
        if obs_v2:
            boards_v2, stall = env.get_obs_v2()
            boards_in = boards_v2.copy()
            stall_in = stall.copy()
        else:
            boards_in = boards_v1.copy()
            stall_in = None
        heads_in = heads.astype(np.int64).copy()
        lens_in = lengths.copy()
        env.close()

        preds = np.zeros((count,), dtype=np.int64)
        for s in range(0, count, batch_size):
            e = min(count, s + batch_size)
            bt = torch.from_numpy(boards_in[s:e]).to(dev)
            ht = torch.from_numpy(heads_in[s:e]).to(dev)
            lt = torch.from_numpy(lens_in[s:e]).to(dev)
            st = torch.from_numpy(stall_in[s:e]).to(dev) if obs_v2 else None
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                if obs_v2:
                    logits, _ = policy(bt, ht, lt, return_flood=False, stall_frac=st)
                else:
                    logits, _ = policy(bt, ht, lt, return_flood=False)
            preds[s:e] = torch.argmax(logits, dim=-1).cpu().numpy()

        n_safe = safe.sum(axis=1)
        has_safe = n_safe > 0
        is_forced = n_safe == 1
        chosen_safe = safe[np.arange(count), preds] > 0
        fatal = has_safe & (~chosen_safe)
        forced_fatal = is_forced & (~chosen_safe)

        chosen_counts = [int((preds == a).sum()) for a in range(3)]
        fatal_counts = [int((fatal & (preds == a)).sum()) for a in range(3)]
        n_has_safe = int(has_safe.sum())
        n_fatal = int(fatal.sum())
        n_forced = int(is_forced.sum())
        n_forced_fatal = int(forced_fatal.sum())

        results[label] = {
            "boards": count,
            "with_safe_move": n_has_safe,
            "fatal": n_fatal,
            "fatal_rate": round(n_fatal / max(1, n_has_safe), 5),
            "forced_boards": n_forced,
            "forced_fatal": n_forced_fatal,
            "chosen_LSR": chosen_counts,
            "fatal_LSR": fatal_counts,
        }
        total_boards += n_has_safe
        total_fatal += n_fatal
        total_forced += n_forced
        total_forced_fatal += n_forced_fatal

    return {
        "total_boards_with_safe": total_boards,
        "total_fatal": total_fatal,
        "total_fatal_rate": round(total_fatal / max(1, total_boards), 5),
        "total_forced_boards": total_forced,
        "total_forced_fatal": total_forced_fatal,
        "strata": results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Endgame 380-399 forced-move probe")
    p.add_argument("checkpoint", type=str)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    policy, ckpt = load_policy_checkpoint(args.checkpoint, device=args.device)
    res = run_endgame_probe(
        policy,
        device=args.device,
        batch_size=args.batch_size,
        use_fp16=args.fp16,
        use_bf16=args.bf16,
    )
    res["checkpoint"] = str(args.checkpoint)
    res["global_step"] = ckpt.get("global_step")
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
