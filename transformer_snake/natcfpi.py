"""tx_v2_natcfpi: Iterative Natural-Greedy Counterfactual Policy Improvement.

Implements gpt-6.3-astra's exact zero-PPO self-play distillation protocol:
  1. Periodic 512-game natural-greedy C harvests (0% curriculum, 0% flip, argmax)
     with Terminal + Late-8 + Wide {9-16, 17-32, 33-64, 65-128, 129-256} capture.
  2. Multi-food-RNG paired verification (original RNG + 4 matched fresh food-RNG
     streams, H=1024, Grade A/B robustness + 10% full-game conversion audit).
  3. Bounded-target logit margin repair (margin=0.5) + Frozen-parent KL (beta=20)
     on a 250k-state 4-stratum parent anchor reservoir (fresh AdamW, critic frozen).
  4. Hard training-time guardrails every 32 steps on a disjoint 32,768-state panel
     + 256-game paired C training-validation gate (zero stalls, win steps <=101%).
  5. Strict dev/benchmark isolation: 200001:200 is NEVER touched during selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from transformer_snake.eval_transformer import load_policy_checkpoint
from transformer_snake.fast_env import FastSnakeVecEnv
from transformer_snake.model import SnakeTransformerPolicy

REASON_NONE = 0
REASON_WALL = 1
REASON_SELF = 2
REASON_STALL = 3
REASON_WIN = 4


def _flip_action(a: int) -> int:
    if a == 0:
        return 2
    if a == 2:
        return 0
    return 1


def _flip_mask3(mask: int) -> int:
    b0 = mask & 1
    b1 = (mask >> 1) & 1
    b2 = (mask >> 2) & 1
    return (b2 << 0) | (b1 << 1) | (b0 << 2)


def _popcount3(m: int) -> int:
    return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1)


@dataclass
class HarvestRoot:
    incident_id: int
    state_bytes: np.ndarray
    dist: int
    band: int
    safe_mask: int
    orig_ga: int


@dataclass
class VerifiedLabel:
    incident_id: int
    dist: int
    band: int
    grade: str            # "A" or "B"
    weight: float         # 1.0 or 0.5
    pos_mask_orig: int    # bitmask of A+ actions (original orientation)
    pos_mask_flip: int    # bitmask of A+ actions (mirrored)
    orig_ga: int
    board_orig: np.ndarray
    head_orig: int
    board_flip: np.ndarray
    head_flip: int
    length: int
    stall_frac: float
    state_bytes: np.ndarray  # kept for 10% full-game audit
    best_alt: int


class AnchorBank:
    """Stores 4-stratum parent states with cached FP32 parent logits."""

    def __init__(self, max_per_stratum: dict[str, int]):
        self.max_per_stratum = dict(max_per_stratum)
        self.strata: dict[str, dict[str, list]] = {
            k: {"boards": [], "heads": [], "lens": [], "sf": [], "sm": [], "logits": []}
            for k in max_per_stratum
        }
        self.seen_per_stratum: dict[str, int] = {k: 0 for k in max_per_stratum}
        self._finalized = False
        self.arrays: dict[str, dict[str, np.ndarray]] = {}

    def add_batch(
        self,
        stratum: str,
        boards: np.ndarray,
        heads: np.ndarray,
        lens: np.ndarray,
        sf: np.ndarray,
        sm: np.ndarray,
        logits: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        cap = self.max_per_stratum[stratum]
        st = self.strata[stratum]
        n = int(boards.shape[0])
        for i in range(n):
            self.seen_per_stratum[stratum] += 1
            c = self.seen_per_stratum[stratum]
            if len(st["boards"]) < cap:
                st["boards"].append(boards[i].copy())
                st["heads"].append(int(heads[i]))
                st["lens"].append(int(lens[i]))
                st["sf"].append(float(sf[i]))
                st["sm"].append(int(sm[i]))
                st["logits"].append(logits[i].astype(np.float32).copy())
            else:
                j = int(rng.integers(0, c))
                if j < cap:
                    st["boards"][j] = boards[i].copy()
                    st["heads"][j] = int(heads[i])
                    st["lens"][j] = int(lens[i])
                    st["sf"][j] = float(sf[i])
                    st["sm"][j] = int(sm[i])
                    st["logits"][j] = logits[i].astype(np.float32).copy()

    def finalize(self) -> None:
        for k, st in self.strata.items():
            if len(st["boards"]) == 0:
                self.arrays[k] = {
                    "boards": np.zeros((0, 400), dtype=np.int16),
                    "heads": np.zeros((0,), dtype=np.int64),
                    "lens": np.zeros((0,), dtype=np.int16),
                    "sf": np.zeros((0,), dtype=np.float32),
                    "sm": np.zeros((0,), dtype=np.uint8),
                    "logits": np.zeros((0, 3), dtype=np.float32),
                }
            else:
                self.arrays[k] = {
                    "boards": np.stack(st["boards"], axis=0).astype(np.int16),
                    "heads": np.array(st["heads"], dtype=np.int64),
                    "lens": np.array(st["lens"], dtype=np.int16),
                    "sf": np.array(st["sf"], dtype=np.float32),
                    "sm": np.array(st["sm"], dtype=np.uint8),
                    "logits": np.stack(st["logits"], axis=0).astype(np.float32),
                }
        self.strata.clear()
        self._finalized = True

    def counts(self) -> dict[str, int]:
        if self._finalized:
            return {k: int(v["boards"].shape[0]) for k, v in self.arrays.items()}
        return {k: len(v["boards"]) for k, v in self.strata.items()}


@torch.no_grad()
def forward_chunked_v2(
    policy_fn,
    boards_np: np.ndarray,
    heads_np: np.ndarray,
    lens_np: np.ndarray,
    sf_np: np.ndarray,
    device: torch.device,
    chunk_size: int = 64,
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run compiled BF16 inference in exact static chunk_size padded batches."""
    n = int(boards_np.shape[0])
    if n == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
    area = int(boards_np.shape[1])
    out_lg = np.empty((n, 3), dtype=np.float32)
    out_ga = np.empty((n,), dtype=np.int32)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        m = e - s
        if m == chunk_size:
            b_t = torch.from_numpy(boards_np[s:e]).to(device, non_blocking=True)
            h_t = torch.from_numpy(heads_np[s:e].astype(np.int64)).to(device, non_blocking=True)
            l_t = torch.from_numpy(lens_np[s:e]).to(device, non_blocking=True)
            sf_t = torch.from_numpy(sf_np[s:e]).to(device, non_blocking=True)
        else:
            b_pad = np.zeros((chunk_size, area), dtype=np.int16)
            h_pad = np.zeros((chunk_size,), dtype=np.int64)
            l_pad = np.ones((chunk_size,), dtype=np.int16)
            sf_pad = np.zeros((chunk_size,), dtype=np.float32)
            b_pad[:m] = boards_np[s:e]
            h_pad[:m] = heads_np[s:e]
            l_pad[:m] = lens_np[s:e]
            sf_pad[:m] = sf_np[s:e]
            b_t = torch.from_numpy(b_pad).to(device, non_blocking=True)
            h_t = torch.from_numpy(h_pad).to(device, non_blocking=True)
            l_t = torch.from_numpy(l_pad).to(device, non_blocking=True)
            sf_t = torch.from_numpy(sf_pad).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg, _ = policy_fn(b_t, h_t, l_t, return_flood=False, stall_frac=sf_t)
        lg_np = lg[:m].float().cpu().numpy()
        out_lg[s:e] = lg_np
        out_ga[s:e] = np.argmax(lg_np, axis=-1).astype(np.int32)
    return out_lg, out_ga


@torch.no_grad()
def run_natural_c_games(
    policy_fn,
    seed_bases: list[int],
    device: torch.device,
    board_size: int = 20,
    num_envs: int = 256,
    max_steps: int = 30_000,
    use_bf16: bool = True,
    harvest_roots: bool = False,
    incident_id_start: int = 1,
    anchor_bank: Optional[AnchorBank] = None,
    guardrail_bank: Optional[AnchorBank] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[dict, list[HarvestRoot], int]:
    """Run N = len(seed_bases) * num_envs natural greedy C games to completion."""
    t0 = time.perf_counter()
    if rng is None:
        rng = np.random.default_rng(12345)

    all_roots: list[HarvestRoot] = []
    inc_id = incident_id_start
    total_games = 0
    wins = 0
    stalls = 0
    timeouts = 0
    collisions = 0
    win_steps_list: list[int] = []
    scores_list: list[int] = []
    total_board_steps = 0
    win_counter_global = 0

    collect_anchors = (anchor_bank is not None) or (guardrail_bank is not None)

    for sb in seed_bases:
        env = FastSnakeVecEnv(
            num_envs=num_envs,
            board_size=board_size,
            curriculum_prob=0.0,
            flip_prob=0.0,
            auto_reset=False,
            compute_flood=False,
            seed=int(sb),
        )
        if harvest_roots:
            env.enable_harvest_history(hist_len=512)

        _, head_np, len_np, _ = env.reset()
        b_cur, sf_cur = env.get_obs_v2()
        h_cur = head_np.astype(np.int64)
        l_cur = len_np.copy()
        sm_cur = env.get_safe_masks_batch()

        active = np.ones((num_envs,), dtype=np.uint8)
        acts_full = np.zeros((num_envs,), dtype=np.int32)
        ep_done_reason = np.zeros((num_envs,), dtype=np.uint8)
        ep_done_score = np.zeros((num_envs,), dtype=np.int32)
        ep_done_steps = np.zeros((num_envs,), dtype=np.int32)

        # Per-lane lightweight anchor buffers (flushed ONLY if lane wins!)
        if collect_anchors:
            lane_bufs = [
                {k: {"b": [], "h": [], "l": [], "sf": [], "sm": [], "lg": []} for k in ("uniform", "stall", "fill80", "margin")}
                for _ in range(num_envs)
            ]
        else:
            lane_bufs = None

        step_i = 0
        while active.any() and step_i < max_steps:
            step_i += 1
            act_ids = np.flatnonzero(active)
            total_board_steps += len(act_ids)

            lg_act, ga_act = forward_chunked_v2(
                policy_fn,
                b_cur[act_ids],
                h_cur[act_ids],
                l_cur[act_ids],
                sf_cur[act_ids],
                device=device,
                chunk_size=64,
                use_bf16=use_bf16,
            )
            acts_full[act_ids] = ga_act

            # Subsample anchor states from active lanes before stepping
            if collect_anchors:
                # Vectorized criteria checks
                area = board_size * board_size
                for j, ei in enumerate(act_ids):
                    ei_int = int(ei)
                    lb = lane_bufs[ei_int]
                    sf_v = float(sf_cur[ei_int])
                    ln_v = int(l_cur[ei_int])
                    sm_v = int(sm_cur[ei_int])
                    lg_v = lg_act[j]
                    # Uniform ~1/20 steps (cap 300/game)
                    if len(lb["uniform"]["b"]) < 300 and (step_i % 20 == (ei_int % 20)):
                        lb["uniform"]["b"].append(b_cur[ei_int].copy())
                        lb["uniform"]["h"].append(int(h_cur[ei_int]))
                        lb["uniform"]["l"].append(ln_v)
                        lb["uniform"]["sf"].append(sf_v)
                        lb["uniform"]["sm"].append(sm_v)
                        lb["uniform"]["lg"].append(lg_v.copy())
                    # Elevated stall >= 0.25 (keep ALL up to 250/game — rare & crucial!)
                    if sf_v >= 0.25 and len(lb["stall"]["b"]) < 250:
                        lb["stall"]["b"].append(b_cur[ei_int].copy())
                        lb["stall"]["h"].append(int(h_cur[ei_int]))
                        lb["stall"]["l"].append(ln_v)
                        lb["stall"]["sf"].append(sf_v)
                        lb["stall"]["sm"].append(sm_v)
                        lb["stall"]["lg"].append(lg_v.copy())
                    # High fill >= 80% (~1/6 steps, cap 200/game)
                    if ln_v >= int(0.80 * area) and len(lb["fill80"]["b"]) < 200 and (step_i % 6 == (ei_int % 6)):
                        lb["fill80"]["b"].append(b_cur[ei_int].copy())
                        lb["fill80"]["h"].append(int(h_cur[ei_int]))
                        lb["fill80"]["l"].append(ln_v)
                        lb["fill80"]["sf"].append(sf_v)
                        lb["fill80"]["sm"].append(sm_v)
                        lb["fill80"]["lg"].append(lg_v.copy())
                    # Close-margin branching (top1 - top2 <= 1.0, popcount>=2, cap 200/game)
                    if _popcount3(sm_v) >= 2 and len(lb["margin"]["b"]) < 200:
                        s_lg = np.sort(lg_v)
                        if float(s_lg[2] - s_lg[1]) <= 1.0 and (step_i % 4 == (ei_int % 4)):
                            lb["margin"]["b"].append(b_cur[ei_int].copy())
                            lb["margin"]["h"].append(int(h_cur[ei_int]))
                            lb["margin"]["l"].append(ln_v)
                            lb["margin"]["sf"].append(sf_v)
                            lb["margin"]["sm"].append(sm_v)
                            lb["margin"]["lg"].append(lg_v.copy())

            b_next, h_next, l_next, sf_next, sm_next, dones, reasons, _, sc_out, st_out = env.step_harvest_v2(
                acts_full, active
            )

            done_ids = np.flatnonzero((active > 0) & (dones > 0))
            if len(done_ids) > 0:
                for ei in done_ids:
                    ei_int = int(ei)
                    rs = int(reasons[ei_int])
                    ep_done_reason[ei_int] = rs
                    ep_done_score[ei_int] = int(sc_out[ei_int])
                    ep_done_steps[ei_int] = int(st_out[ei_int])
                    active[ei_int] = 0

                    if rs == REASON_WIN:
                        win_counter_global += 1
                        if collect_anchors:
                            # Strictly game-disjoint split: every 8th win goes to Guardrail panel G
                            target_bank = (
                                guardrail_bank
                                if (guardrail_bank is not None and (win_counter_global % 8 == 0))
                                else anchor_bank
                            )
                            if target_bank is not None:
                                lb = lane_bufs[ei_int]
                                for k in ("uniform", "stall", "fill80", "margin"):
                                    if lb[k]["b"]:
                                        target_bank.add_batch(
                                            k,
                                            np.stack(lb[k]["b"], axis=0),
                                            np.array(lb[k]["h"], dtype=np.int64),
                                            np.array(lb[k]["l"], dtype=np.int16),
                                            np.array(lb[k]["sf"], dtype=np.float32),
                                            np.array(lb[k]["sm"], dtype=np.uint8),
                                            np.stack(lb[k]["lg"], axis=0),
                                            rng,
                                        )
                            lane_bufs[ei_int] = None
                    else:
                        if collect_anchors:
                            lane_bufs[ei_int] = None  # Never include failed games in anchor!
                        if harvest_roots and rs in (REASON_WALL, REASON_SELF):
                            st_u8, dists, bands, sms = env.extract_harvest_roots(ei_int, max_out=24)
                            if len(dists) > 0:
                                for ri in range(len(dists)):
                                    all_roots.append(
                                        HarvestRoot(
                                            incident_id=inc_id,
                                            state_bytes=st_u8[ri],
                                            dist=int(dists[ri]),
                                            band=int(bands[ri]),
                                            safe_mask=int(sms[ri]),
                                            orig_ga=-1,  # filled in verification pass
                                        )
                                    )
                                inc_id += 1

            # Update active observations
            still_act = np.flatnonzero(active)
            if len(still_act) > 0:
                b_cur[still_act] = b_next[still_act]
                h_cur[still_act] = h_next[still_act]
                l_cur[still_act] = l_next[still_act]
                sf_cur[still_act] = sf_next[still_act]
                sm_cur[still_act] = sm_next[still_act]

        # Summarize batch
        for ei in range(num_envs):
            total_games += 1
            rs = int(ep_done_reason[ei])
            if rs == REASON_WIN:
                wins += 1
                win_steps_list.append(int(ep_done_steps[ei]))
                scores_list.append(int(ep_done_score[ei]))
            elif rs == REASON_STALL:
                stalls += 1
                scores_list.append(int(ep_done_score[ei]))
            elif rs in (REASON_WALL, REASON_SELF):
                collisions += 1
                scores_list.append(int(ep_done_score[ei]))
            else:
                timeouts += 1
                scores_list.append(int(ep_done_score[ei]))

        env.close()

    elapsed = time.perf_counter() - t0
    stats = {
        "games": total_games,
        "wins": wins,
        "win_rate": round(wins / max(1, total_games), 4),
        "collisions": collisions,
        "stalls": stalls,
        "timeouts": timeouts,
        "mean_score": round(float(np.mean(scores_list)), 2) if scores_list else 0.0,
        "mean_win_steps": round(float(np.mean(win_steps_list)), 1) if win_steps_list else None,
        "p95_win_steps": round(float(np.percentile(win_steps_list, 95)), 1) if win_steps_list else None,
        "harvested_incidents": inc_id - incident_id_start,
        "harvested_roots": len(all_roots),
        "board_steps": total_board_steps,
        "bps": round(total_board_steps / max(elapsed, 1e-6), 1),
        "elapsed_s": round(elapsed, 1),
    }
    return stats, all_roots, inc_id


@torch.no_grad()
def _batch_rollout_slots(
    policy_fn,
    scratch_env: FastSnakeVecEnv,
    states_u8: np.ndarray,
    first_actions: np.ndarray,
    horizon: int,
    device: torch.device,
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched exact-RNG rollouts (forced step 0, frozen greedy thereafter) up to horizon.

    Returns (alive_steps [N], foods [N], term_reason [N]).
    """
    N = int(states_u8.shape[0])
    alive_steps = np.zeros((N,), dtype=np.int32)
    foods = np.zeros((N,), dtype=np.int32)
    term_reason = np.full((N,), REASON_NONE, dtype=np.uint8)
    cap = scratch_env.num_envs

    for s in range(0, N, cap):
        e = min(N, s + cap)
        m = e - s
        b_cur, h_cur, l_cur, sf_cur, _ = scratch_env.restore_states_batch_v2(
            states_u8[s:e], flip_toggle=np.zeros((m,), dtype=np.uint8)
        )
        active = np.ones((m,), dtype=np.uint8)
        f_act = first_actions[s:e].astype(np.int32)
        b_cur, h_cur, l_cur, sf_cur, dones, reasons, ate = scratch_env.step_masked_v2(f_act, active)
        alive_steps[s:e] = 1
        foods[s:e] = (ate > 0).astype(np.int32)
        dm = dones > 0
        term_reason[s:e][dm] = reasons[dm]
        active[dm] = 0

        acts_full = np.zeros((m,), dtype=np.int32)
        for step_i in range(2, horizon + 1):
            act_ids = np.flatnonzero(active)
            if len(act_ids) == 0:
                break
            _, ga = forward_chunked_v2(
                policy_fn,
                b_cur[act_ids],
                h_cur[act_ids],
                l_cur[act_ids],
                sf_cur[act_ids],
                device=device,
                chunk_size=64,
                use_bf16=use_bf16,
            )
            acts_full[act_ids] = ga
            b_next, h_next, l_next, sf_next, dones, reasons, ate = scratch_env.step_masked_v2(acts_full, active)
            ab = active.astype(bool)
            alive_steps[s:e][ab] = step_i
            foods[s:e][ab] += (ate[ab] > 0).astype(np.int32)
            dm = ab & (dones > 0)
            if dm.any():
                term_reason[s:e][dm] = reasons[dm]
                active[dm] = 0
            still = np.flatnonzero(active)
            if len(still) > 0:
                b_cur[still] = b_next[still]
                h_cur[still] = h_next[still]
                l_cur[still] = l_next[still]
                sf_cur[still] = sf_next[still]

    return alive_steps, foods, term_reason


@torch.no_grad()
def verify_roots_paired(
    policy_fn,
    roots: list[HarvestRoot],
    device: torch.device,
    board_size: int = 20,
    horizon: int = 1024,
    n_fresh_rngs: int = 4,
    use_bf16: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> tuple[list[VerifiedLabel], dict]:
    """Exact Astra §3 Multi-Food-RNG Paired Verification."""
    t0 = time.perf_counter()
    if rng is None:
        rng = np.random.default_rng(54321)
    R = len(roots)
    if R == 0:
        return [], {"roots": 0, "stage1_roots": 0, "grade_a": 0, "grade_b": 0, "elapsed_s": 0.0}

    scratch_env = FastSnakeVecEnv(
        num_envs=512,
        board_size=board_size,
        auto_reset=False,
        compute_flood=False,
        flip_prob=0.0,
        seed=88888,
    )

    # 1. Extract original obs & recompute exact greedy action b at each root
    nb = scratch_env.state_nbytes()
    root_states = np.stack([r.state_bytes for r in roots], axis=0)
    b_orig_all = np.empty((R, board_size * board_size), dtype=np.int16)
    h_orig_all = np.empty((R,), dtype=np.int32)
    l_orig_all = np.empty((R,), dtype=np.int16)
    sf_orig_all = np.empty((R,), dtype=np.float32)
    sm_orig_all = np.empty((R,), dtype=np.uint8)
    for s in range(0, R, 512):
        e = min(R, s + 512)
        b0, h0, l0, sf0, sm0 = scratch_env.restore_states_batch_v2(
            root_states[s:e], flip_toggle=np.zeros((e - s,), dtype=np.uint8)
        )
        b_orig_all[s:e] = b0
        h_orig_all[s:e] = h0
        l_orig_all[s:e] = l0
        sf_orig_all[s:e] = sf0
        sm_orig_all[s:e] = sm0

    _, orig_ga = forward_chunked_v2(
        policy_fn, b_orig_all, h_orig_all, l_orig_all, sf_orig_all, device=device, chunk_size=64, use_bf16=use_bf16
    )

    # 2. Stage 1 (Original RNG): baseline + all safe non-greedy alternatives for horizon=1024
    s1_states = []
    s1_acts = []
    s1_meta = []  # (root_idx, action, is_baseline)
    for r_idx in range(R):
        ga = int(orig_ga[r_idx])
        sm = int(sm_orig_all[r_idx])
        s1_states.append(root_states[r_idx])
        s1_acts.append(ga)
        s1_meta.append((r_idx, ga, True))
        for a in range(3):
            if a != ga and (sm & (1 << a)):
                s1_states.append(root_states[r_idx])
                s1_acts.append(a)
                s1_meta.append((r_idx, a, False))

    s1_st_arr = np.stack(s1_states, axis=0)
    s1_act_arr = np.array(s1_acts, dtype=np.int32)
    s1_steps, s1_foods, s1_rs = _batch_rollout_slots(
        policy_fn, scratch_env, s1_st_arr, s1_act_arr, horizon=horizon, device=device, use_bf16=use_bf16
    )

    # Parse Stage 1 outcomes per root
    base_collided = [False] * R
    base_exact_dist = 0
    stage1_alts_by_root: dict[int, list[int]] = {}
    for slot_i, (r_idx, a, is_base) in enumerate(s1_meta):
        rs = int(s1_rs[slot_i])
        st = int(s1_steps[slot_i])
        fd = int(s1_foods[slot_i])
        if is_base:
            if rs in (REASON_WALL, REASON_SELF) and st <= roots[r_idx].dist + 1:
                base_collided[r_idx] = True
                base_exact_dist += 1
        else:
            passed = (rs == REASON_WIN) or ((rs == REASON_NONE) and (st >= horizon) and (fd >= 1))
            if passed:
                stage1_alts_by_root.setdefault(r_idx, []).append(a)

    # Filter to roots where baseline reproduced collision AND >=1 alt passed Stage 1
    s2_roots = [r_idx for r_idx, alts in stage1_alts_by_root.items() if base_collided[r_idx] and len(alts) > 0]

    # 3. Stage 2 (4 Fresh Matched Food-RNG Streams, H=1024)
    s2_states = []
    s2_acts = []
    s2_meta = []  # (root_idx, rng_k, action, is_baseline)
    for r_idx in s2_roots:
        ga = int(orig_ga[r_idx])
        alts = stage1_alts_by_root[r_idx]
        for k in range(n_fresh_rngs):
            fresh_seed = (
                (int(roots[r_idx].incident_id) * 1000003)
                ^ (int(roots[r_idx].dist) * 9176)
                ^ ((k + 1) * 0x9E3779B97F4A7C15)
            ) & 0xFFFFFFFFFFFFFFFF
            reseeded = FastSnakeVecEnv.reseed_state_bytes(root_states[r_idx], fresh_seed)
            # Baseline on fresh RNG k
            s2_states.append(reseeded)
            s2_acts.append(ga)
            s2_meta.append((r_idx, k, ga, True))
            # Each Stage-1 passing alt on EXACT SAME fresh RNG k
            for a in alts:
                s2_states.append(reseeded)
                s2_acts.append(a)
                s2_meta.append((r_idx, k, a, False))

    labels: list[VerifiedLabel] = []
    n_grade_a = 0
    n_grade_b = 0
    n_rejected_rng = 0
    n_rejected_stall = 0

    if s2_states:
        s2_st_arr = np.stack(s2_states, axis=0)
        s2_act_arr = np.array(s2_acts, dtype=np.int32)
        s2_steps, s2_foods, s2_rs = _batch_rollout_slots(
            policy_fn, scratch_env, s2_st_arr, s2_act_arr, horizon=horizon, device=device, use_bf16=use_bf16
        )

        # Group Stage 2 results: per (root_idx, action) -> [pass_k] and stalled flag
        base_pass_cnt: dict[int, int] = {r_idx: 0 for r_idx in s2_roots}
        alt_pass_cnt: dict[tuple[int, int], int] = {}
        alt_stalled: dict[tuple[int, int], bool] = {}

        for slot_i, (r_idx, k, a, is_base) in enumerate(s2_meta):
            rs = int(s2_rs[slot_i])
            st = int(s2_steps[slot_i])
            fd = int(s2_foods[slot_i])
            passed = (rs == REASON_WIN) or ((rs == REASON_NONE) and (st >= horizon) and (fd >= 1))
            if is_base:
                if passed:
                    base_pass_cnt[r_idx] += 1
            else:
                key = (r_idx, a)
                alt_pass_cnt[key] = alt_pass_cnt.get(key, 0) + (1 if passed else 0)
                if rs == REASON_STALL:
                    alt_stalled[key] = True

        # Extract mirrored twins for accepted roots
        accepted_meta = []
        for r_idx in s2_roots:
            b_cnt = base_pass_cnt[r_idx]
            grade_a_alts = []
            grade_b_alts = []
            any_stall_rej = False
            for a in stage1_alts_by_root[r_idx]:
                key = (r_idx, a)
                if alt_stalled.get(key, False):
                    any_stall_rej = True
                    continue
                a_cnt = alt_pass_cnt.get(key, 0)
                adv = a_cnt - b_cnt
                if a_cnt >= 3 and adv >= 2:
                    grade_a_alts.append(a)
                elif a_cnt >= 3 and adv >= 1:
                    grade_b_alts.append(a)

            if grade_a_alts:
                accepted_meta.append((r_idx, "A", 1.0, grade_a_alts))
                n_grade_a += 1
            elif grade_b_alts:
                accepted_meta.append((r_idx, "B", 0.5, grade_b_alts))
                n_grade_b += 1
            else:
                n_rejected_rng += 1
                if any_stall_rej:
                    n_rejected_stall += 1

        if accepted_meta:
            acc_r_ids = [x[0] for x in accepted_meta]
            acc_states = root_states[acc_r_ids]
            b_flip_all = np.empty((len(acc_r_ids), board_size * board_size), dtype=np.int16)
            h_flip_all = np.empty((len(acc_r_ids),), dtype=np.int32)
            for s in range(0, len(acc_r_ids), 512):
                e = min(len(acc_r_ids), s + 512)
                bf, hf, _, _, _ = scratch_env.restore_states_batch_v2(
                    acc_states[s:e], flip_toggle=np.ones((e - s,), dtype=np.uint8)
                )
                b_flip_all[s:e] = bf
                h_flip_all[s:e] = hf

            for j, (r_idx, grade, w, pos_alts) in enumerate(accepted_meta):
                pm = 0
                for a in pos_alts:
                    pm |= (1 << a)
                labels.append(
                    VerifiedLabel(
                        incident_id=roots[r_idx].incident_id,
                        dist=roots[r_idx].dist,
                        band=roots[r_idx].band,
                        grade=grade,
                        weight=w,
                        pos_mask_orig=pm,
                        pos_mask_flip=_flip_mask3(pm),
                        orig_ga=int(orig_ga[r_idx]),
                        board_orig=b_orig_all[r_idx].copy(),
                        head_orig=int(h_orig_all[r_idx]),
                        board_flip=b_flip_all[j].copy(),
                        head_flip=int(h_flip_all[j]),
                        length=int(l_orig_all[r_idx]),
                        stall_frac=float(sf_orig_all[r_idx]),
                        state_bytes=root_states[r_idx].copy(),
                        best_alt=pos_alts[0],
                    )
                )

    # 4. Random 10% full-game conversion audit on accepted labels
    audit_n = 0
    audit_wins = 0
    if labels:
        k_aud = max(1, min(len(labels), int(round(0.10 * len(labels)))))
        aud_ids = rng.choice(len(labels), size=k_aud, replace=False)
        aud_states = np.stack([labels[int(i)].state_bytes for i in aud_ids], axis=0)
        aud_acts = np.array([labels[int(i)].best_alt for i in aud_ids], dtype=np.int32)
        _, _, aud_rs = _batch_rollout_slots(
            policy_fn, scratch_env, aud_states, aud_acts, horizon=30_000, device=device, use_bf16=use_bf16
        )
        audit_n = int(k_aud)
        audit_wins = int((aud_rs == REASON_WIN).sum())

    scratch_env.close()

    unique_inc_acc = len({lb.incident_id for lb in labels})
    unique_inc_all = len({r.incident_id for r in roots})
    vstats = {
        "roots_in": R,
        "incidents_in": unique_inc_all,
        "base_repro_exact": base_exact_dist,
        "stage1_pass_roots": len(s2_roots),
        "grade_a": n_grade_a,
        "grade_b": n_grade_b,
        "accepted_roots": len(labels),
        "accepted_incidents": unique_inc_acc,
        "rejected_rng": n_rejected_rng,
        "rejected_stall": n_rejected_stall,
        "audit10_wins": audit_wins,
        "audit10_total": audit_n,
        "audit10_conv": round(audit_wins / max(1, audit_n), 3) if audit_n > 0 else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return labels, vstats


@torch.no_grad()
def evaluate_guardrails(
    policy_fn,
    guardrail_bank: AnchorBank,
    device: torch.device,
    use_bf16: bool = True,
) -> dict:
    """Measure exact Astra §5 guardrails on the fixed disjoint 32,768-state panel."""
    parts = ["uniform", "stall", "fill80", "margin"]
    all_kl_sum = 0.0
    all_n = 0
    all_flips = 0
    uni_flips = 0
    mrg_flips = 0
    stall_flips = 0
    stall_n = 0
    fill80_flips = 0
    fill80_n = 0
    new_unsafe = 0

    for k in parts:
        arr = guardrail_bank.arrays[k]
        n = int(arr["boards"].shape[0])
        if n == 0:
            continue
        lg_s, ga_s = forward_chunked_v2(
            policy_fn, arr["boards"], arr["heads"], arr["lens"], arr["sf"],
            device=device, chunk_size=64, use_bf16=use_bf16,
        )
        lg_p = arr["logits"]
        ga_p = np.argmax(lg_p, axis=-1)

        # Forward KL(pi_parent || pi_student) in FP32
        t_p = torch.from_numpy(lg_p).float()
        t_s = torch.from_numpy(lg_s).float()
        lp_p = F.log_softmax(t_p, dim=-1)
        lp_s = F.log_softmax(t_s, dim=-1)
        p_p = lp_p.exp()
        kl_vec = (p_p * (lp_p - lp_s)).sum(dim=-1)
        all_kl_sum += float(kl_vec.sum().item())
        all_n += n

        flips = (ga_s != ga_p)
        n_fl = int(flips.sum())
        all_flips += n_fl
        if k == "uniform":
            uni_flips += n_fl
        elif k == "margin":
            mrg_flips += n_fl
        elif k == "stall":
            stall_flips += n_fl
            stall_n += n
        elif k == "fill80":
            fill80_flips += n_fl
            fill80_n += n

        # Count additional immediately unsafe choices (parent chose safe, student chose unsafe)
        sm = arr["sm"]
        p_safe = ((sm >> ga_p) & 1) == 1
        s_safe = ((sm >> ga_s) & 1) == 1
        new_unsafe += int((p_safe & (~s_safe)).sum())

    mean_kl = all_kl_sum / max(1, all_n)
    overall_flip_pct = 100.0 * all_flips / max(1, all_n)
    uniform_n = int(guardrail_bank.arrays["uniform"]["boards"].shape[0])
    margin_n = int(guardrail_bank.arrays["margin"]["boards"].shape[0])
    uniform_flip_pct = 100.0 * uni_flips / max(1, uniform_n) if uniform_n > 0 else 0.0
    margin_flip_pct = 100.0 * mrg_flips / max(1, margin_n) if margin_n > 0 else 0.0
    stall_flip_pct = 100.0 * stall_flips / max(1, stall_n) if stall_n > 0 else 0.0
    fill80_flip_pct = 100.0 * fill80_flips / max(1, fill80_n) if fill80_n > 0 else 0.0

    passed = (
        (mean_kl <= 0.003)
        and (uniform_flip_pct <= 0.50)
        and (stall_flip_pct <= 0.25)
        and (fill80_flip_pct <= 0.50)
        and (new_unsafe == 0)
    )
    return {
        "passed": passed,
        "n": all_n,
        "mean_kl": round(mean_kl, 6),
        "uniform_flip_pct": round(uniform_flip_pct, 4),
        "margin_flip_pct": round(margin_flip_pct, 4),
        "overall_flip_pct": round(overall_flip_pct, 4),
        "stall_flip_pct": round(stall_flip_pct, 4),
        "fill80_flip_pct": round(fill80_flip_pct, 4),
        "new_unsafe": new_unsafe,
    }


@torch.no_grad()
def evaluate_label_acceptance(
    policy_fn,
    labels: list[VerifiedLabel],
    device: torch.device,
    use_bf16: bool = True,
) -> float:
    if not labels:
        return 0.0
    boards = np.stack([lb.board_orig for lb in labels], axis=0)
    heads = np.array([lb.head_orig for lb in labels], dtype=np.int64)
    lens = np.array([lb.length for lb in labels], dtype=np.int16)
    sf = np.array([lb.stall_frac for lb in labels], dtype=np.float32)
    _, ga = forward_chunked_v2(policy_fn, boards, heads, lens, sf, device=device, chunk_size=64, use_bf16=use_bf16)
    hits = sum(1 for i, lb in enumerate(labels) if ((lb.pos_mask_orig >> int(ga[i])) & 1) == 1)
    return hits / len(labels)


def _sample_repair_by_incident(
    by_inc_cur: dict[int, list[VerifiedLabel]],
    by_inc_hist: dict[int, list[VerifiedLabel]],
    n_total: int,
    hist_frac: float,
    rng: np.random.Generator,
) -> list[VerifiedLabel]:
    """Sample repair roots uniformly by incident, then uniformly by eligible root."""
    out: list[VerifiedLabel] = []
    n_hist = int(round(n_total * hist_frac)) if by_inc_hist else 0
    n_cur = n_total - n_hist
    if not by_inc_cur:
        n_hist = n_total
        n_cur = 0

    cur_ids = list(by_inc_cur.keys())
    hist_ids = list(by_inc_hist.keys())
    for _ in range(n_cur):
        iid = cur_ids[int(rng.integers(0, len(cur_ids)))]
        lst = by_inc_cur[iid]
        out.append(lst[int(rng.integers(0, len(lst)))])
    for _ in range(n_hist):
        iid = hist_ids[int(rng.integers(0, len(hist_ids)))]
        lst = by_inc_hist[iid]
        out.append(lst[int(rng.integers(0, len(lst)))])
    return out


def fit_round(
    raw_student: SnakeTransformerPolicy,
    compiled_student,
    cur_train_labels: list[VerifiedLabel],
    hist_train_labels: list[VerifiedLabel],
    cur_val_labels: list[VerifiedLabel],
    anchor_bank: AnchorBank,
    guardrail_bank: AnchorBank,
    device: torch.device,
    round_idx: int,
    max_opt_steps: int = 256,
    warmup_steps: int = 20,
    val_interval: int = 32,
    kl_beta: float = 20.0,
    lr_mult: float = 1.0,
    readout_lr: float = 1e-4,
    last_block_lr: float = 0.0,
    repair_margin: float = 0.5,
    use_bf16: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Exact Astra §4–5 supervised margin + frozen-parent KL fit with hard guardrails."""
    t0 = time.perf_counter()
    if rng is None:
        rng = np.random.default_rng(1000 + round_idx)

    # Freeze critic & auxiliary heads; configure differential AdamW groups (fresh moments)
    trunk_params, actor_params, v2_params, readout_params, last_blk_params = [], [], [], [], []
    last_blk_prefix = f"blocks.{raw_student.cfg.n_layers - 1}."
    for name, p in raw_student.named_parameters():
        if name.startswith("value_fc") or name.startswith("flood_head") or name.startswith("aux_tail_head"):
            p.requires_grad = False
            continue
        p.requires_grad = True
        if name in ("boundary_emb",) or name.startswith("action_emb") or name.startswith("action_fc"):
            readout_params.append(p)
        elif name == "input_proj_v2_extra":
            v2_params.append(p)
        elif name.startswith("actor_fc"):
            actor_params.append(p)
        elif last_block_lr > 0.0 and name.startswith(last_blk_prefix):
            last_blk_params.append(p)
        else:
            trunk_params.append(p)

    base_lrs = [1e-6 * lr_mult, 1e-5 * lr_mult, 3e-6 * lr_mult]
    param_groups = [
        {"params": trunk_params, "lr": base_lrs[0]},
        {"params": actor_params, "lr": base_lrs[1]},
        {"params": v2_params, "lr": base_lrs[2]},
    ]
    if readout_params:
        base_lrs.append(float(readout_lr))
        param_groups.append({"params": readout_params, "lr": base_lrs[-1]})
    if last_blk_params:
        base_lrs.append(float(last_block_lr))
        param_groups.append({"params": last_blk_params, "lr": base_lrs[-1]})
    adam_kwargs = dict(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **adam_kwargs)

    # Group labels by incident ID for uniform-by-incident sampling
    by_inc_cur: dict[int, list[VerifiedLabel]] = {}
    for lb in cur_train_labels:
        by_inc_cur.setdefault(lb.incident_id, []).append(lb)
    by_inc_hist: dict[int, list[VerifiedLabel]] = {}
    for lb in hist_train_labels:
        by_inc_hist.setdefault(lb.incident_id, []).append(lb)
    hist_frac = 0.5 if (round_idx >= 2 and len(by_inc_hist) > 0) else 0.0

    # Stratum quotas per optimizer step: 768 uniform + 256 stall + 256 fill80 + 256 margin = 1,536 (= 24 x 64)
    stratum_quotas = [("uniform", 768), ("stall", 256), ("fill80", 256), ("margin", 256)]
    # Fallback if any stratum is empty (e.g. tiny smoke test)
    nonempty_strata = [k for k, _ in stratum_quotas if anchor_bank.arrays[k]["boards"].shape[0] > 0]
    assert nonempty_strata, "Anchor bank is completely empty!"

    last_good_sd = {k: v.detach().cpu().clone() for k, v in raw_student.state_dict().items()}
    best_step = 0
    stop_reason = "max_steps"

    init_train_acc = evaluate_label_acceptance(compiled_student, cur_train_labels, device, use_bf16=use_bf16)
    init_val_acc = evaluate_label_acceptance(compiled_student, cur_val_labels, device, use_bf16=use_bf16)
    print(f"  [R{round_idx} fit] start: train_acc={init_train_acc*100:.1f}% val_acc={init_val_acc*100:.1f}% (train_inc={len(by_inc_cur)} hist_inc={len(by_inc_hist)})", flush=True)

    history_log = []
    for step in range(1, max_opt_steps + 1):
        # Linear warmup over first 20 optimizer steps
        scale_lr = min(1.0, float(step) / float(max(1, warmup_steps)))
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * scale_lr

        raw_student.train()
        optimizer.zero_grad(set_to_none=True)

        # 1. Repair microbatch (32 roots, 50% mirror flip, padded to 64 or direct B=32)
        rep_items = _sample_repair_by_incident(by_inc_cur, by_inc_hist, 32, hist_frac, rng)
        r_b = np.empty((32, raw_student.n_tokens), dtype=np.int16)
        r_h = np.empty((32,), dtype=np.int64)
        r_l = np.empty((32,), dtype=np.int16)
        r_sf = np.empty((32,), dtype=np.float32)
        r_pm = np.zeros((32, 3), dtype=np.float32)
        r_w = np.empty((32,), dtype=np.float32)
        for i, lb in enumerate(rep_items):
            fl = bool(rng.random() < 0.5)
            r_b[i] = lb.board_flip if fl else lb.board_orig
            r_h[i] = lb.head_flip if fl else lb.head_orig
            r_l[i] = lb.length
            r_sf[i] = lb.stall_frac
            pm = lb.pos_mask_flip if fl else lb.pos_mask_orig
            for a in range(3):
                r_pm[i, a] = 1.0 if ((pm >> a) & 1) else 0.0
            r_w[i] = lb.weight

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            z_rep, _ = raw_student(
                torch.from_numpy(r_b).to(device, non_blocking=True),
                torch.from_numpy(r_h).to(device, non_blocking=True),
                torch.from_numpy(r_l).to(device, non_blocking=True),
                return_flood=False,
                stall_frac=torch.from_numpy(r_sf).to(device, non_blocking=True),
            )
        z_rep_f = z_rep.float()
        pm_t = torch.from_numpy(r_pm).to(device, non_blocking=True)
        w_t = torch.from_numpy(r_w).to(device, non_blocking=True)
        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)
        max_pos = torch.where(pm_t > 0.5, z_rep_f, neg_inf).max(dim=-1).values
        max_neg = torch.where(pm_t < 0.5, z_rep_f, neg_inf).max(dim=-1).values
        margin = max_pos - max_neg
        l_repair = (w_t * F.relu(repair_margin - margin)).mean()
        l_repair.backward()

        # 2. Anchor KL microbatches (1,536 states = 24 microbatches of B=64)
        anc_b_list, anc_h_list, anc_l_list, anc_sf_list, anc_lg_list = [], [], [], [], []
        for sk, quota in stratum_quotas:
            src_k = sk if anchor_bank.arrays[sk]["boards"].shape[0] > 0 else nonempty_strata[0]
            arr = anchor_bank.arrays[src_k]
            n_avail = int(arr["boards"].shape[0])
            idx = rng.integers(0, n_avail, size=quota)
            anc_b_list.append(arr["boards"][idx])
            anc_h_list.append(arr["heads"][idx])
            anc_l_list.append(arr["lens"][idx])
            anc_sf_list.append(arr["sf"][idx])
            anc_lg_list.append(arr["logits"][idx])

        anc_b = np.concatenate(anc_b_list, axis=0)
        anc_h = np.concatenate(anc_h_list, axis=0)
        anc_l = np.concatenate(anc_l_list, axis=0)
        anc_sf = np.concatenate(anc_sf_list, axis=0)
        anc_lg = np.concatenate(anc_lg_list, axis=0)

        n_anc_micro = 24
        kl_acc_val = 0.0
        for mi in range(n_anc_micro):
            s = mi * 64
            e = s + 64
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_anc, _ = raw_student(
                    torch.from_numpy(anc_b[s:e]).to(device, non_blocking=True),
                    torch.from_numpy(anc_h[s:e]).to(device, non_blocking=True),
                    torch.from_numpy(anc_l[s:e]).to(device, non_blocking=True),
                    return_flood=False,
                    stall_frac=torch.from_numpy(anc_sf[s:e]).to(device, non_blocking=True),
                )
            z_s = z_anc.float()
            z_p = torch.from_numpy(anc_lg[s:e]).to(device, non_blocking=True).float()
            lp_p = F.log_softmax(z_p, dim=-1)
            lp_s = F.log_softmax(z_s, dim=-1)
            kl_mb = (lp_p.exp() * (lp_p - lp_s)).sum(dim=-1).mean()
            (kl_beta * kl_mb / float(n_anc_micro)).backward()
            kl_acc_val += float(kl_mb.detach().item())
        kl_mean_step = kl_acc_val / float(n_anc_micro)

        gn = float(nn.utils.clip_grad_norm_(
            [p for p in raw_student.parameters() if p.requires_grad], 0.5
        ).detach().item())
        optimizer.step()

        # 3. Hard guardrail check every val_interval steps
        if (step % val_interval == 0) or (step == max_opt_steps):
            raw_student.eval()
            gr = evaluate_guardrails(compiled_student, guardrail_bank, device, use_bf16=use_bf16)
            tr_acc = evaluate_label_acceptance(compiled_student, cur_train_labels, device, use_bf16=use_bf16)
            va_acc = evaluate_label_acceptance(compiled_student, cur_val_labels, device, use_bf16=use_bf16)
            rec = {
                "step": step,
                "l_repair": round(float(l_repair.detach().item()), 5),
                "train_kl": round(kl_mean_step, 6),
                "gn": round(gn, 3),
                "train_acc": round(tr_acc, 4),
                "val_acc": round(va_acc, 4),
                **gr,
            }
            history_log.append(rec)
            print(
                f"  [R{round_idx} step={step:3d}] l_rep={rec['l_repair']:.4f} tr_kl={rec['train_kl']:.5f} "
                f"tr_acc={tr_acc*100:5.1f}% va_acc={va_acc*100:5.1f}% | "
                f"G: kl={gr['mean_kl']:.5f} uni={gr['uniform_flip_pct']:.3f}% mrg={gr['margin_flip_pct']:.2f}% "
                f"st={gr['stall_flip_pct']:.3f}% f80={gr['fill80_flip_pct']:.3f}% "
                f"unsafe={gr['new_unsafe']} pass={gr['passed']}",
                flush=True,
            )
            if not gr["passed"]:
                print(f"  [R{round_idx}] GUARDRAIL TRIPPED at step {step}; restoring step {best_step}!", flush=True)
                raw_student.load_state_dict({k: v.to(device) for k, v in last_good_sd.items()}, strict=True)
                stop_reason = f"guardrail_at_{step}"
                break
            last_good_sd = {k: v.detach().cpu().clone() for k, v in raw_student.state_dict().items()}
            best_step = step
            if tr_acc >= 0.85:
                print(f"  [R{round_idx}] Early stop: train_acc={tr_acc*100:.1f}% >= 85% at step {step}!", flush=True)
                stop_reason = f"early_85_at_{step}"
                break

    raw_student.eval()
    return {
        "best_step": best_step,
        "stop_reason": stop_reason,
        "init_train_acc": round(init_train_acc, 4),
        "init_val_acc": round(init_val_acc, 4),
        "final_train_acc": round(evaluate_label_acceptance(compiled_student, cur_train_labels, device, use_bf16=use_bf16), 4),
        "final_val_acc": round(evaluate_label_acceptance(compiled_student, cur_val_labels, device, use_bf16=use_bf16), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": history_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="tx_v2_natcfpi iterative natural-greedy self-play distillation")
    parser.add_argument("--parent-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--harvest-envs", type=int, default=256)
    parser.add_argument("--harvest-batches", type=int, default=2, help="Batches of harvest-envs per round (2x256=512)")
    parser.add_argument("--val-envs", type=int, default=256)
    parser.add_argument("--max-opt-steps", type=int, default=256)
    parser.add_argument("--val-interval", type=int, default=32)
    parser.add_argument("--min-train-incidents", type=int, default=20)
    parser.add_argument("--kl-beta", type=float, default=20.0)
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--action-readout", action="store_true", help="Attach zero-init destination-token residual action scorer")
    parser.add_argument("--readout-lr", type=float, default=1e-4)
    parser.add_argument("--last-block-lr", type=float, default=0.0)
    parser.add_argument("--r1-cache", type=str, default=None, help="Path to save/load R1 harvest+verify+anchor cache")
    parser.add_argument("--parent-val-cache", type=str, default=None, help="Path to save/load 256-game parent val JSON")
    parser.add_argument("--max-train-minutes", type=float, default=105.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    use_bf16 = (dev.type == "cuda") and (not args.no_bf16)
    rng = np.random.default_rng(args.seed)

    raw_student, parent_ckpt = load_policy_checkpoint(args.parent_ckpt, device=dev)
    if args.action_readout and not raw_student.cfg.action_readout:
        from transformer_snake.model import TransformerConfig
        cfg_ro = TransformerConfig.from_dict(parent_ckpt["model_config"])
        cfg_ro.action_readout = True
        ro_model = SnakeTransformerPolicy(cfg_ro).to(dev)
        incompat = ro_model.load_state_dict(parent_ckpt["model_state_dict"], strict=False)
        allowed = {"action_emb.weight", "boundary_emb", "action_fc1.weight", "action_fc1.bias", "action_fc2.weight", "action_fc2.bias"}
        assert set(incompat.missing_keys) <= allowed and len(incompat.unexpected_keys) == 0, f"Unexpected keys: {incompat}"
        ro_model.eval()
        raw_student = ro_model
        print(f"[INIT] Attached zero-init Action-Conditioned Destination-Token Residual Readout (actor_params={raw_student.count_actor_params():,})", flush=True)
    compiled_student = raw_student if args.no_compile else torch.compile(raw_student, mode="default")

    def _save_ckpt(path: Path, meta: dict) -> None:
        payload = {
            "model_config": raw_student.cfg.to_dict(),
            "model_state_dict": {k: v.detach().cpu() for k, v in raw_student.state_dict().items()},
            "global_step": parent_ckpt.get("global_step", 0),
            "natcfpi_meta": meta,
        }
        torch.save(payload, str(path))

    # 1. Parent baseline on fixed 256-game C training-validation panel (seed_base = 70000001)
    if args.parent_val_cache and Path(args.parent_val_cache).exists():
        parent_val_stats = json.loads(Path(args.parent_val_cache).read_text())
        print(f"[VAL PARENT CACHED] {parent_val_stats}", flush=True)
    else:
        print("=== BASELINE: 256-game C Training-Validation Panel (seed_base=70000001) ===", flush=True)
        parent_val_stats, _, _ = run_natural_c_games(
            compiled_student, [70000001], dev, num_envs=args.val_envs, use_bf16=use_bf16, harvest_roots=False
        )
        print(f"[VAL PARENT] {parent_val_stats}", flush=True)
        if args.parent_val_cache:
            Path(args.parent_val_cache).parent.mkdir(parents=True, exist_ok=True)
            Path(args.parent_val_cache).write_text(json.dumps(parent_val_stats, indent=2) + "\n")

    best_val_wins = parent_val_stats["wins"]
    best_val_win_steps = parent_val_stats["mean_win_steps"] or 1e9
    best_round_tag = "parent"
    best_sd = {k: v.detach().cpu().clone() for k, v in raw_student.state_dict().items()}
    _save_ckpt(out_dir / "best_locked.pt", {"selected": "parent", "val_stats": parent_val_stats})

    anchor_bank = AnchorBank({"uniform": 130_000, "stall": 40_000, "fill80": 40_000, "margin": 40_000})
    guardrail_bank = AnchorBank({"uniform": 16_384, "stall": 5_462, "fill80": 5_461, "margin": 5_461})

    round_seed_bases = {
        1: [71000001, 71001001],
        2: [72000001, 72001001],
        3: [73000001, 73001001],
    }
    extra_seed_base = 74000001

    hist_train_labels: list[VerifiedLabel] = []
    pending_train_labels: list[VerifiedLabel] = []
    pending_val_labels: list[VerifiedLabel] = []
    next_inc_id = 1
    summary_rounds = []

    for r_idx in range(1, args.rounds + 1):
        elapsed_min = (time.time() - t_global) / 60.0
        if r_idx > 1 and elapsed_min >= args.max_train_minutes:
            print(f"\n[TIME GUARD] {elapsed_min:.1f}m >= {args.max_train_minutes:.1f}m; stopping before R{r_idx} to preserve benchmark budget!", flush=True)
            break

        print(f"\n==================== ROUND {r_idx}/{args.rounds} (elapsed={elapsed_min:.1f}m) ====================", flush=True)
        if r_idx == 1 and args.r1_cache and Path(args.r1_cache).exists():
            print(f"[R1 CACHE] Loading cached R1 harvest/verify/anchors from {args.r1_cache} ...", flush=True)
            c_obj = torch.load(args.r1_cache, map_location="cpu", weights_only=False)
            h_stats = c_obj["h_stats"]
            v_labels = c_obj["v_labels"]
            v_stats = c_obj["v_stats"]
            anchor_bank = c_obj["anchor_bank"]
            guardrail_bank = c_obj["guardrail_bank"]
            next_inc_id = c_obj["next_inc_id"]
            print(f"[R1 CACHE] Loaded: {v_stats} | train_bank={anchor_bank.counts()} guardrail_G={guardrail_bank.counts()}", flush=True)
        else:
            bases = round_seed_bases[r_idx][: args.harvest_batches]
            h_stats, h_roots, next_inc_id = run_natural_c_games(
                compiled_student,
                bases,
                dev,
                num_envs=args.harvest_envs,
                use_bf16=use_bf16,
                harvest_roots=True,
                incident_id_start=next_inc_id,
                anchor_bank=(anchor_bank if r_idx == 1 else None),
                guardrail_bank=(guardrail_bank if r_idx == 1 else None),
                rng=rng,
            )
            print(f"[R{r_idx} HARVEST] {h_stats}", flush=True)

            if r_idx == 1:
                anchor_bank.finalize()
                guardrail_bank.finalize()
                print(f"[R1 ANCHOR] train_bank={anchor_bank.counts()} guardrail_G={guardrail_bank.counts()}", flush=True)

            v_labels, v_stats = verify_roots_paired(
                compiled_student, h_roots, dev, horizon=1024, n_fresh_rngs=4, use_bf16=use_bf16, rng=rng
            )
            print(f"[R{r_idx} VERIFY] {v_stats}", flush=True)
            if r_idx == 1 and args.r1_cache:
                Path(args.r1_cache).parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "h_stats": h_stats,
                        "v_labels": v_labels,
                        "v_stats": v_stats,
                        "anchor_bank": anchor_bank,
                        "guardrail_bank": guardrail_bank,
                        "next_inc_id": next_inc_id,
                    },
                    args.r1_cache,
                )
                print(f"[R1 CACHE] Saved to {args.r1_cache}", flush=True)

        # Split accepted incidents 80% train / 20% held-out by incident_id
        inc_ids = sorted({lb.incident_id for lb in v_labels})
        rng.shuffle(inc_ids)
        n_val_inc = max(1, int(round(0.20 * len(inc_ids)))) if len(inc_ids) >= 5 else 0
        val_inc_set = set(inc_ids[:n_val_inc])
        cur_tr = [lb for lb in v_labels if lb.incident_id not in val_inc_set]
        cur_va = [lb for lb in v_labels if lb.incident_id in val_inc_set]

        pending_train_labels.extend(cur_tr)
        pending_val_labels.extend(cur_va)
        n_tr_inc = len({lb.incident_id for lb in pending_train_labels})

        round_rec = {
            "round": r_idx,
            "harvest": h_stats,
            "verify": v_stats,
            "train_incidents_accum": n_tr_inc,
            "val_incidents_accum": len({lb.incident_id for lb in pending_val_labels}),
        }

        if n_tr_inc < args.min_train_incidents:
            print(
                f"[R{r_idx}] Only {n_tr_inc} < {args.min_train_incidents} accepted training incidents; "
                "keeping policy unchanged and accumulating labels for next harvest!",
                flush=True,
            )
            round_rec["fit"] = None
            round_rec["val"] = None
            round_rec["promoted"] = False
            summary_rounds.append(round_rec)
            continue

        pre_fit_sd = {k: v.detach().cpu().clone() for k, v in raw_student.state_dict().items()}
        fit_res = fit_round(
            raw_student=raw_student,
            compiled_student=compiled_student,
            cur_train_labels=pending_train_labels,
            hist_train_labels=hist_train_labels,
            cur_val_labels=pending_val_labels,
            anchor_bank=anchor_bank,
            guardrail_bank=guardrail_bank,
            device=dev,
            round_idx=r_idx,
            max_opt_steps=args.max_opt_steps,
            warmup_steps=20,
            val_interval=args.val_interval,
            kl_beta=args.kl_beta,
            lr_mult=args.lr_mult,
            readout_lr=args.readout_lr,
            last_block_lr=args.last_block_lr,
            repair_margin=0.5,
            use_bf16=use_bf16,
            rng=rng,
        )
        print(f"[R{r_idx} FIT] best_step={fit_res['best_step']} stop={fit_res['stop_reason']} tr_acc={fit_res['init_train_acc']*100:.1f}%->{fit_res['final_train_acc']*100:.1f}% va_acc={fit_res['init_val_acc']*100:.1f}%->{fit_res['final_val_acc']*100:.1f}% ({fit_res['elapsed_s']}s)", flush=True)

        # Save round candidate before validation
        _save_ckpt(out_dir / f"round{r_idx}_cand.pt", {"round": r_idx, "fit": fit_res})

        # Post-round 256-game paired C training-validation gate
        val_stats, _, _ = run_natural_c_games(
            compiled_student, [70000001], dev, num_envs=args.val_envs, use_bf16=use_bf16, harvest_roots=False
        )
        p_mws = parent_val_stats["mean_win_steps"] or 1e9
        p_p95 = parent_val_stats["p95_win_steps"] or 1e9
        v_mws = val_stats["mean_win_steps"] or 1e9
        v_p95 = val_stats["p95_win_steps"] or 1e9
        gate_ok = (
            (val_stats["stalls"] <= parent_val_stats["stalls"])
            and (val_stats["timeouts"] == 0)
            and (v_mws <= 1.01 * p_mws)
            and (v_p95 <= 1.02 * p_p95)
            and (val_stats["wins"] >= parent_val_stats["wins"])
        )
        print(
            f"[R{r_idx} VAL] wins={val_stats['wins']}/{val_stats['games']} (parent={parent_val_stats['wins']}) "
            f"stalls={val_stats['stalls']} mws={v_mws:.1f} (lim={1.01*p_mws:.1f}) p95={v_p95:.1f} (lim={1.02*p_p95:.1f}) "
            f"GATE={'PASS' if gate_ok else 'FAIL'}",
            flush=True,
        )

        round_rec["fit"] = fit_res
        round_rec["val"] = val_stats
        round_rec["gate_ok"] = gate_ok

        if gate_ok:
            hist_train_labels.extend(pending_train_labels)
            pending_train_labels = []
            pending_val_labels = []
            better = (val_stats["wins"] > best_val_wins) or (
                val_stats["wins"] == best_val_wins and v_mws < best_val_win_steps
            )
            if better:
                best_val_wins = val_stats["wins"]
                best_val_win_steps = v_mws
                best_round_tag = f"round{r_idx}"
                best_sd = {k: v.detach().cpu().clone() for k, v in raw_student.state_dict().items()}
                _save_ckpt(out_dir / "best_locked.pt", {"selected": best_round_tag, "val_stats": val_stats})
                print(f"[R{r_idx}] NEW BEST LOCKED CANDIDATE: {best_round_tag} (val_wins={best_val_wins}, mws={best_val_win_steps:.1f})", flush=True)
            round_rec["promoted"] = True
        else:
            print(f"[R{r_idx}] VAL GATE FAILED — rolling back student to pre-fit checkpoint!", flush=True)
            raw_student.load_state_dict({k: v.to(dev) for k, v in pre_fit_sd.items()}, strict=True)
            round_rec["promoted"] = False

        summary_rounds.append(round_rec)
        (out_dir / "natcfpi_summary.json").write_text(
            json.dumps(
                {
                    "parent_ckpt": args.parent_ckpt,
                    "parent_val": parent_val_stats,
                    "selected": best_round_tag,
                    "best_val_wins": best_val_wins,
                    "best_val_win_steps": best_val_win_steps,
                    "elapsed_min": round((time.time() - t_global) / 60.0, 2),
                    "rounds": summary_rounds,
                },
                indent=2,
            )
            + "\n"
        )

    print(
        f"\n=== tx_v2_natcfpi TRAINING COMPLETE in {(time.time()-t_global)/60.0:.1f}m | "
        f"LOCKED={best_round_tag} (val_wins={best_val_wins}/{args.val_envs}, parent={parent_val_stats['wins']}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
