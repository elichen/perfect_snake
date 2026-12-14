"""Training-only Counterfactual Self-Rollout Policy Improvement (CFPI).

Implements exact byte-level state cloning (preserving RNG, body order, food,
orientation, and starvation clock) on training-stream failure predecessors,
batched depth-1 branching + frozen greedy Transformer continuations, strict
convincing-recovery acceptance, and direct root soft-margin ranking + immediate
safety-margin auxiliary supervision.

100% training-only: zero inference changes, zero dev/eval leakage.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from transformer_snake.fast_env import FastSnakeVecEnv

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


def _flip_safe_mask(sm: int) -> int:
    b0 = sm & 1
    b1 = (sm >> 1) & 1
    b2 = (sm >> 2) & 1
    return (b2 << 0) | (b1 << 1) | (b0 << 2)


def _state_hash(board_v2: np.ndarray, head_idx: int, length: int, stall_bucket: int = 0) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(board_v2.tobytes())
    h.update(int(head_idx).to_bytes(2, "little", signed=False))
    h.update(int(length).to_bytes(2, "little", signed=False))
    h.update(int(stall_bucket).to_bytes(2, "little", signed=False))
    return h.digest()


@dataclass
class RootItem:
    state_bytes: np.ndarray
    safe_mask: int
    incident_id: int
    key: bytes
    created_update: int


@dataclass
class PrefItem:
    board_orig: np.ndarray
    head_orig: int
    board_flip: np.ndarray
    head_flip: int
    length: int
    stall_frac: float
    w_orig: int
    b_orig: int
    w_flip: int
    b_flip: int
    category: int  # 0=collision recovery, 1=progress/stall recovery
    key: bytes
    created_update: int
    uses: int = 0


@dataclass
class FatalItem:
    board_orig: np.ndarray
    head_orig: int
    board_flip: np.ndarray
    head_flip: int
    length: int
    stall_frac: float
    sm_orig: int
    sm_flip: int
    key: bytes
    created_update: int
    uses: int = 0


class BoundedRootPool:
    """Bounded deduplicated FIFO pool of raw SnakeState roots."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.items: deque[RootItem] = deque()
        self.keys: set[bytes] = set()
        self.total_inserted = 0

    def push(self, item: RootItem) -> bool:
        if item.key in self.keys:
            return False
        if len(self.items) >= self.capacity:
            old = self.items.popleft()
            self.keys.discard(old.key)
        self.items.append(item)
        self.keys.add(item.key)
        self.total_inserted += 1
        return True

    def sample(self, n: int, rng: np.random.Generator, max_per_incident: int = 2) -> list[RootItem]:
        if n <= 0 or not self.items:
            return []
        arr = list(self.items)
        perm = rng.permutation(len(arr))
        chosen: list[RootItem] = []
        inc_counts: dict[int, int] = {}
        for idx in perm:
            it = arr[int(idx)]
            c = inc_counts.get(it.incident_id, 0)
            if c >= max_per_incident:
                continue
            chosen.append(it)
            inc_counts[it.incident_id] = c + 1
            if len(chosen) >= n:
                break
        return chosen

    def __len__(self) -> int:
        return len(self.items)


class CFPIManager:
    """Manages CFPI root capture pools, counterfactual self-rollouts, and auxiliary FIFOs."""

    def __init__(
        self,
        board_size: int = 20,
        max_roots_per_batch: int = 128,
        trap_roots_target: int = 80,
        prog_roots_target: int = 48,
        rollout_horizon: int = 384,
        rollout_chunk_size: int = 64,
        blunder_cap: int = 2048,
        trap_cap: int = 4096,
        prog_cap: int = 4096,
        pref_cap: int = 2048,
        expire_updates: int = 24,
        max_uses: int = 16,
        seed: int = 101,
    ):
        self.board_size = int(board_size)
        self.area = self.board_size * self.board_size
        self.max_roots_per_batch = int(max_roots_per_batch)
        self.trap_roots_target = int(trap_roots_target)
        self.prog_roots_target = int(prog_roots_target)
        self.rollout_horizon = int(rollout_horizon)
        self.rollout_chunk_size = int(rollout_chunk_size)
        self.pref_cap = int(pref_cap)
        self.blunder_cap = int(blunder_cap)
        self.expire_updates = int(expire_updates)
        self.max_uses = int(max_uses)
        self.rng = np.random.default_rng(seed + 99991)

        # Persistent scratch C env with exact state restore (auto_reset=False, no flood BFS, flip_prob=0)
        self.scratch_slots = max(self.max_roots_per_batch * 3, 512)
        self.scratch_env = FastSnakeVecEnv(
            num_envs=self.scratch_slots,
            board_size=self.board_size,
            auto_reset=False,
            compute_flood=False,
            flip_prob=0.0,
            seed=seed + 77777,
        )

        self.trap_pool = BoundedRootPool(trap_cap)
        self.prog_pool = BoundedRootPool(prog_cap)

        self.pref_fifo: deque[PrefItem] = deque()
        self.pref_keys: set[bytes] = set()
        self.blunder_fifo: deque[FatalItem] = deque()
        self.blunder_keys: set[bytes] = set()

        # Cumulative mechanism-gate counters
        self.stats = {
            "cf_batches": 0,
            "cf_roots_trap": 0,
            "cf_roots_prog": 0,
            "cf_repro_fail_coll": 0,
            "cf_repro_fail_prog": 0,
            "cf_qual_alt_coll": 0,
            "cf_qual_alt_prog": 0,
            "cf_accepted_coll_tot": 0,
            "cf_accepted_prog_tot": 0,
            "cf_blunders_tot": 0,
            "cf_distinct_accepted_keys": 0,
            "cf_total_time_s": 0.0,
            "cf_last_batch_s": 0.0,
            "cf_last_boards_per_s": 0.0,
        }
        self._ever_accepted_keys: set[bytes] = set()

    def close(self) -> None:
        self.scratch_env.close()

    def _extract_orig_and_flip(
        self, states_u8: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract original and mirrored obs_v2 for up to scratch_slots states."""
        n = int(states_u8.shape[0])
        assert n <= self.scratch_slots
        zeros = np.zeros((n,), dtype=np.uint8)
        ones = np.ones((n,), dtype=np.uint8)
        b0, h0, l0, sf0, sm0 = self.scratch_env.restore_states_batch_v2(states_u8, flip_toggle=zeros)
        b1, h1, _, _, _ = self.scratch_env.restore_states_batch_v2(states_u8, flip_toggle=ones)
        return b0, h0, l0, sf0, sm0, b1, h1

    def ingest_captures(
        self,
        states_u8: np.ndarray,
        kinds: np.ndarray,
        safe_masks: np.ndarray,
        incidents: np.ndarray,
        update_idx: int,
    ) -> None:
        n = int(states_u8.shape[0])
        if n == 0:
            return
        # Process in chunks <= scratch_slots so we can hash boards & extract blunder obs cleanly
        for start in range(0, n, self.scratch_slots):
            end = min(n, start + self.scratch_slots)
            st_c = states_u8[start:end]
            kd_c = kinds[start:end]
            sm_c = safe_masks[start:end]
            in_c = incidents[start:end]

            # Extract original obs for deduplication key (and flipped obs for blunder items)
            zeros = np.zeros((end - start,), dtype=np.uint8)
            b0, h0, l0, sf0, sm_chk = self.scratch_env.restore_states_batch_v2(st_c, flip_toggle=zeros)

            blunder_indices = np.flatnonzero(kd_c == 0)
            b1_map = {}
            h1_map = {}
            if len(blunder_indices) > 0:
                ones = np.ones((len(blunder_indices),), dtype=np.uint8)
                b1, h1, _, _, _ = self.scratch_env.restore_states_batch_v2(st_c[blunder_indices], flip_toggle=ones)
                for j, bi in enumerate(blunder_indices):
                    b1_map[int(bi)] = b1[j]
                    h1_map[int(bi)] = int(h1[j])

            for i in range(end - start):
                k = int(kd_c[i])
                sm_val = int(sm_chk[i])
                stall_b = int(round(float(sf0[i]) * 20.0))
                key = _state_hash(b0[i], int(h0[i]), int(l0[i]), stall_b)
                if k == 0:
                    # Immediate blunder or near-miss margin <= 1.0
                    if sm_val == 0 or sm_val == 7:
                        continue
                    if key in self.blunder_keys:
                        continue
                    if len(self.blunder_fifo) >= self.blunder_cap:
                        old = self.blunder_fifo.popleft()
                        self.blunder_keys.discard(old.key)
                    self.blunder_fifo.append(
                        FatalItem(
                            board_orig=b0[i].copy(),
                            head_orig=int(h0[i]),
                            board_flip=b1_map[i].copy(),
                            head_flip=h1_map[i],
                            length=int(l0[i]),
                            stall_frac=float(sf0[i]),
                            sm_orig=sm_val,
                            sm_flip=_flip_safe_mask(sm_val),
                            key=key,
                            created_update=update_idx,
                            uses=0,
                        )
                    )
                    self.blunder_keys.add(key)
                    self.stats["cf_blunders_tot"] += 1
                elif k == 1:
                    if bin(sm_val).count("1") < 2:
                        continue
                    self.trap_pool.push(
                        RootItem(
                            state_bytes=st_c[i].copy(),
                            safe_mask=sm_val,
                            incident_id=int(in_c[i]),
                            key=key,
                            created_update=update_idx,
                        )
                    )
                elif k == 2:
                    if bin(sm_val).count("1") < 2:
                        continue
                    self.prog_pool.push(
                        RootItem(
                            state_bytes=st_c[i].copy(),
                            safe_mask=sm_val,
                            incident_id=int(in_c[i]),
                            key=key,
                            created_update=update_idx,
                        )
                    )

    @torch.no_grad()
    def _eval_greedy_chunked(
        self,
        policy_fn: Callable,
        boards_np: np.ndarray,
        heads_np: np.ndarray,
        lens_np: np.ndarray,
        sf_np: np.ndarray,
        device: torch.device,
        amp_enabled: bool,
        amp_dtype: torch.dtype,
    ) -> np.ndarray:
        """Run frozen greedy policy in fixed rollout_chunk_size padded chunks (zero compile churn)."""
        n = int(boards_np.shape[0])
        if n == 0:
            return np.empty((0,), dtype=np.int32)
        C = self.rollout_chunk_size
        out_acts = np.empty((n,), dtype=np.int32)
        for s in range(0, n, C):
            e = min(n, s + C)
            m = e - s
            if m == C:
                b_t = torch.from_numpy(boards_np[s:e]).to(device, non_blocking=True)
                h_t = torch.from_numpy(heads_np[s:e].astype(np.int64)).to(device, non_blocking=True)
                l_t = torch.from_numpy(lens_np[s:e]).to(device, non_blocking=True)
                sf_t = torch.from_numpy(sf_np[s:e]).to(device, non_blocking=True)
            else:
                # Pad to exact static chunk size C for torch.compile stability
                b_pad = np.zeros((C, self.area), dtype=np.int16)
                h_pad = np.zeros((C,), dtype=np.int64)
                l_pad = np.ones((C,), dtype=np.int16)
                sf_pad = np.zeros((C,), dtype=np.float32)
                b_pad[:m] = boards_np[s:e]
                h_pad[:m] = heads_np[s:e]
                l_pad[:m] = lens_np[s:e]
                sf_pad[:m] = sf_np[s:e]
                b_t = torch.from_numpy(b_pad).to(device, non_blocking=True)
                h_t = torch.from_numpy(h_pad).to(device, non_blocking=True)
                l_t = torch.from_numpy(l_pad).to(device, non_blocking=True)
                sf_t = torch.from_numpy(sf_pad).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, _ = policy_fn(b_t, h_t, l_t, return_flood=False, stall_frac=sf_t)
            acts = torch.argmax(logits[:m], dim=-1).cpu().numpy().astype(np.int32)
            out_acts[s:e] = acts
        return out_acts

    @torch.no_grad()
    def run_counterfactual_batch(
        self,
        policy_fn: Callable,
        update_idx: int,
        device: torch.device,
        amp_enabled: bool,
        amp_dtype: torch.dtype,
    ) -> dict:
        """Sample up to 128 branching roots and run depth-1 counterfactual greedy rollouts."""
        t0 = time.perf_counter()

        trap_roots = self.trap_pool.sample(self.trap_roots_target, self.rng, max_per_incident=2)
        prog_roots = self.prog_pool.sample(self.prog_roots_target, self.rng, max_per_incident=2)
        # Backfill shortages from the other pool
        short_trap = self.trap_roots_target - len(trap_roots)
        short_prog = self.prog_roots_target - len(prog_roots)
        if short_trap > 0 and len(self.prog_pool) > len(prog_roots):
            prog_roots = self.prog_pool.sample(self.prog_roots_target + short_trap, self.rng, max_per_incident=2)
        elif short_prog > 0 and len(self.trap_pool) > len(trap_roots):
            trap_roots = self.trap_pool.sample(self.trap_roots_target + short_prog, self.rng, max_per_incident=2)

        roots = trap_roots + prog_roots
        n_trap = len(trap_roots)
        n_prog = len(prog_roots)
        R = len(roots)
        if R == 0:
            return {"roots": 0, "accepted_coll": 0, "accepted_prog": 0, "elapsed_s": 0.0}

        # 1. Restore root states once to recompute CURRENT frozen greedy action b at labeling time
        root_states = np.stack([it.state_bytes for it in roots], axis=0)
        b_root, h_root, l_root, sf_root, sm_root = self.scratch_env.restore_states_batch_v2(
            root_states, flip_toggle=np.zeros((R,), dtype=np.uint8)
        )
        baseline_b = self._eval_greedy_chunked(
            policy_fn, b_root, h_root, l_root, sf_root, device, amp_enabled, amp_dtype
        )

        # 2. Expand to 3 action slots per root (exact RNG preserved via memcpy!)
        S = 3 * R
        slot_states = np.repeat(root_states, 3, axis=0)
        b_cur, h_cur, l_cur, sf_cur, _ = self.scratch_env.restore_states_batch_v2(
            slot_states, flip_toggle=np.zeros((S,), dtype=np.uint8)
        )

        # Mask active slots strictly to immediately collision-safe actions
        active = np.zeros((S,), dtype=np.uint8)
        first_acts = np.zeros((S,), dtype=np.int32)
        for r in range(R):
            sm_r = int(sm_root[r])
            for a in range(3):
                first_acts[3 * r + a] = a
                if sm_r & (1 << a):
                    active[3 * r + a] = 1

        # Tracking arrays per slot
        alive_steps = np.zeros((S,), dtype=np.int32)
        foods = np.zeros((S,), dtype=np.int32)
        first_food_step = np.full((S,), 10**9, dtype=np.int32)
        term_reason = np.full((S,), REASON_NONE, dtype=np.uint8)
        # Immediately unsafe slots count as colliding at step 1
        for r in range(R):
            sm_r = int(sm_root[r])
            for a in range(3):
                if not (sm_r & (1 << a)):
                    term_reason[3 * r + a] = REASON_SELF
                    alive_steps[3 * r + a] = 1

        total_board_steps = 0

        # Step 0: force action a in {0, 1, 2} for all safe slots
        if active.any():
            total_board_steps += int(active.sum())
            b_cur, h_cur, l_cur, sf_cur, dones, reasons, ate = self.scratch_env.step_masked_v2(first_acts, active)
            act_bool = active.astype(bool)
            alive_steps[act_bool] = 1
            ate_mask = act_bool & (ate > 0)
            foods[ate_mask] += 1
            first_food_step[ate_mask] = 1
            done_mask = act_bool & (dones > 0)
            term_reason[done_mask] = reasons[done_mask]
            active[done_mask] = 0

        # Steps 1..H-1: continue with frozen greedy Transformer using active-lane compaction!
        acts_full = np.zeros((S,), dtype=np.int32)
        for step_idx in range(2, self.rollout_horizon + 1):
            act_ids = np.flatnonzero(active)
            if len(act_ids) == 0:
                break
            total_board_steps += len(act_ids)
            act_greedy = self._eval_greedy_chunked(
                policy_fn,
                b_cur[act_ids],
                h_cur[act_ids],
                l_cur[act_ids],
                sf_cur[act_ids],
                device,
                amp_enabled,
                amp_dtype,
            )
            acts_full[act_ids] = act_greedy
            b_cur, h_cur, l_cur, sf_cur, dones, reasons, ate = self.scratch_env.step_masked_v2(acts_full, active)
            act_bool = active.astype(bool)
            alive_steps[act_bool] = step_idx
            ate_mask = act_bool & (ate > 0)
            if ate_mask.any():
                foods[ate_mask] += 1
                first_mask = ate_mask & (first_food_step > step_idx)
                first_food_step[first_mask] = step_idx
            done_mask = act_bool & (dones > 0)
            if done_mask.any():
                term_reason[done_mask] = reasons[done_mask]
                active[done_mask] = 0

        # 3. Apply strict Astra §4D acceptance rules
        accepted_rows: list[tuple[int, int, int, int]] = []  # (root_idx, w, b, category)
        repro_coll = 0
        repro_prog = 0
        qual_coll = 0
        qual_prog = 0

        H = self.rollout_horizon
        for r in range(R):
            b = int(baseline_b[r])
            sm_r = int(sm_root[r])
            sb = 3 * r + b
            b_rs = int(term_reason[sb])
            b_st = int(alive_steps[sb])
            b_fd = int(foods[sb])

            b_collided_128 = (b_rs in (REASON_WALL, REASON_SELF)) and (b_st <= 128)
            b_stalled_384 = (b_rs == REASON_STALL) or ((b_rs == REASON_NONE) and (b_st >= H) and (b_fd == 0))

            if b_collided_128:
                repro_coll += 1
                best_a = -1
                best_rank = None
                for a in range(3):
                    if a == b or not (sm_r & (1 << a)):
                        continue
                    sa = 3 * r + a
                    a_rs = int(term_reason[sa])
                    a_st = int(alive_steps[sa])
                    a_fd = int(foods[sa])
                    a_ff = int(first_food_step[sa])
                    ok = (a_rs == REASON_WIN) or ((a_rs == REASON_NONE) and (a_st >= H) and (a_fd >= 1))
                    if ok:
                        rank = (1 if a_rs == REASON_WIN else 0, a_fd, -a_ff)
                        if best_rank is None or rank > best_rank:
                            best_rank = rank
                            best_a = a
                if best_a >= 0:
                    qual_coll += 1
                    accepted_rows.append((r, best_a, b, 0))
            elif b_stalled_384:
                repro_prog += 1
                best_a = -1
                best_rank = None
                for a in range(3):
                    if a == b or not (sm_r & (1 << a)):
                        continue
                    sa = 3 * r + a
                    a_rs = int(term_reason[sa])
                    a_st = int(alive_steps[sa])
                    a_fd = int(foods[sa])
                    a_ff = int(first_food_step[sa])
                    ok = (a_rs == REASON_WIN) or ((a_rs == REASON_NONE) and (a_st >= H) and (a_ff <= 192))
                    if ok:
                        rank = (1 if a_rs == REASON_WIN else 0, a_fd, -a_ff)
                        if best_rank is None or rank > best_rank:
                            best_rank = rank
                            best_a = a
                if best_a >= 0:
                    qual_prog += 1
                    accepted_rows.append((r, best_a, b, 1))

        # 4. Pre-extract mirrored twins for accepted preferences and push into FIFO
        n_acc_coll = 0
        n_acc_prog = 0
        if accepted_rows:
            acc_idx = [row[0] for row in accepted_rows]
            acc_states = root_states[acc_idx]
            b_flip, h_flip, _, _, _ = self.scratch_env.restore_states_batch_v2(
                acc_states, flip_toggle=np.ones((len(acc_idx),), dtype=np.uint8)
            )
            for j, (r, w, b, cat) in enumerate(accepted_rows):
                it = roots[r]
                # If already in FIFO, refresh label instead of duplicating
                if it.key in self.pref_keys:
                    for existing in self.pref_fifo:
                        if existing.key == it.key:
                            existing.w_orig = w
                            existing.b_orig = b
                            existing.w_flip = _flip_action(w)
                            existing.b_flip = _flip_action(b)
                            existing.category = cat
                            existing.created_update = update_idx
                            existing.uses = 0
                            break
                else:
                    if len(self.pref_fifo) >= self.pref_cap:
                        old = self.pref_fifo.popleft()
                        self.pref_keys.discard(old.key)
                    self.pref_fifo.append(
                        PrefItem(
                            board_orig=b_root[r].copy(),
                            head_orig=int(h_root[r]),
                            board_flip=b_flip[j].copy(),
                            head_flip=int(h_flip[j]),
                            length=int(l_root[r]),
                            stall_frac=float(sf_root[r]),
                            w_orig=w,
                            b_orig=b,
                            w_flip=_flip_action(w),
                            b_flip=_flip_action(b),
                            category=cat,
                            key=it.key,
                            created_update=update_idx,
                            uses=0,
                        )
                    )
                    self.pref_keys.add(it.key)
                self._ever_accepted_keys.add(it.key)
                if cat == 0:
                    n_acc_coll += 1
                else:
                    n_acc_prog += 1

        elapsed = time.perf_counter() - t0
        self.stats["cf_batches"] += 1
        self.stats["cf_roots_trap"] += n_trap
        self.stats["cf_roots_prog"] += n_prog
        self.stats["cf_repro_fail_coll"] += repro_coll
        self.stats["cf_repro_fail_prog"] += repro_prog
        self.stats["cf_qual_alt_coll"] += qual_coll
        self.stats["cf_qual_alt_prog"] += qual_prog
        self.stats["cf_accepted_coll_tot"] += n_acc_coll
        self.stats["cf_accepted_prog_tot"] += n_acc_prog
        self.stats["cf_distinct_accepted_keys"] = len(self._ever_accepted_keys)
        self.stats["cf_total_time_s"] += elapsed
        self.stats["cf_last_batch_s"] = round(elapsed, 3)
        self.stats["cf_last_boards_per_s"] = round(total_board_steps / max(elapsed, 1e-6), 1)

        return {
            "roots": R,
            "repro_coll": repro_coll,
            "repro_prog": repro_prog,
            "accepted_coll": n_acc_coll,
            "accepted_prog": n_acc_prog,
            "board_steps": total_board_steps,
            "elapsed_s": elapsed,
        }

    def _prune_fifos(self, update_idx: int) -> None:
        if self.pref_fifo:
            kept: deque[PrefItem] = deque()
            for it in self.pref_fifo:
                if (update_idx - it.created_update) <= self.expire_updates and it.uses < self.max_uses:
                    kept.append(it)
                else:
                    self.pref_keys.discard(it.key)
            self.pref_fifo = kept
        if self.blunder_fifo:
            kept_b: deque[FatalItem] = deque()
            for it in self.blunder_fifo:
                if (update_idx - it.created_update) <= self.expire_updates and it.uses < self.max_uses:
                    kept_b.append(it)
                else:
                    self.blunder_keys.discard(it.key)
            self.blunder_fifo = kept_b

    def sample_aux_microbatch(
        self,
        update_idx: int,
        device: torch.device,
        n_coll: int = 24,
        n_prog: int = 24,
        n_fatal: int = 16,
    ) -> Optional[dict[str, torch.Tensor]]:
        """Sample up to 64 auxiliary examples (24 collision + 24 progress + 16 fatal-margin)."""
        self._prune_fifos(update_idx)

        coll_items = [it for it in self.pref_fifo if it.category == 0]
        prog_items = [it for it in self.pref_fifo if it.category == 1]
        fatal_items = list(self.blunder_fifo)

        sel_pref: list[PrefItem] = []
        if coll_items:
            k = min(n_coll, len(coll_items))
            idx = self.rng.choice(len(coll_items), size=k, replace=False)
            for i in idx:
                sel_pref.append(coll_items[int(i)])
        if prog_items:
            k = min(n_prog, len(prog_items))
            idx = self.rng.choice(len(prog_items), size=k, replace=False)
            for i in idx:
                sel_pref.append(prog_items[int(i)])

        sel_fatal: list[FatalItem] = []
        if fatal_items:
            k = min(n_fatal, len(fatal_items))
            idx = self.rng.choice(len(fatal_items), size=k, replace=False)
            for i in idx:
                sel_fatal.append(fatal_items[int(i)])

        total = len(sel_pref) + len(sel_fatal)
        if total == 0:
            return None

        boards = np.empty((total, self.area), dtype=np.int16)
        heads = np.empty((total,), dtype=np.int64)
        lens = np.empty((total,), dtype=np.int16)
        sf = np.empty((total,), dtype=np.float32)

        cf_mask = np.zeros((total,), dtype=np.bool_)
        cf_w = np.zeros((total,), dtype=np.int64)
        cf_b = np.zeros((total,), dtype=np.int64)

        fatal_mask = np.zeros((total,), dtype=np.bool_)
        fatal_sm = np.zeros((total, 3), dtype=np.float32)

        row = 0
        for it in sel_pref:
            flip = bool(self.rng.random() < 0.5)
            boards[row] = it.board_flip if flip else it.board_orig
            heads[row] = it.head_flip if flip else it.head_orig
            lens[row] = it.length
            sf[row] = it.stall_frac
            cf_mask[row] = True
            cf_w[row] = it.w_flip if flip else it.w_orig
            cf_b[row] = it.b_flip if flip else it.b_orig
            it.uses += 1
            row += 1

        for it in sel_fatal:
            flip = bool(self.rng.random() < 0.5)
            boards[row] = it.board_flip if flip else it.board_orig
            heads[row] = it.head_flip if flip else it.head_orig
            lens[row] = it.length
            sf[row] = it.stall_frac
            fatal_mask[row] = True
            sm = it.sm_flip if flip else it.sm_orig
            for a in range(3):
                fatal_sm[row, a] = 1.0 if (sm & (1 << a)) else 0.0
            it.uses += 1
            row += 1

        return {
            "boards": torch.from_numpy(boards).to(device, non_blocking=True),
            "heads": torch.from_numpy(heads).to(device, non_blocking=True),
            "lens": torch.from_numpy(lens).to(device, non_blocking=True),
            "sf": torch.from_numpy(sf).to(device, non_blocking=True),
            "cf_mask": torch.from_numpy(cf_mask).to(device, non_blocking=True),
            "cf_w": torch.from_numpy(cf_w).to(device, non_blocking=True),
            "cf_b": torch.from_numpy(cf_b).to(device, non_blocking=True),
            "fatal_mask": torch.from_numpy(fatal_mask).to(device, non_blocking=True),
            "fatal_sm": torch.from_numpy(fatal_sm).to(device, non_blocking=True),
        }

    def telemetry(self) -> dict:
        repro_tot = self.stats["cf_repro_fail_coll"] + self.stats["cf_repro_fail_prog"]
        qual_tot = self.stats["cf_qual_alt_coll"] + self.stats["cf_qual_alt_prog"]
        return {
            "cf_trap_pool": len(self.trap_pool),
            "cf_prog_pool": len(self.prog_pool),
            "cf_pref_fifo": len(self.pref_fifo),
            "cf_pref_coll_n": sum(1 for it in self.pref_fifo if it.category == 0),
            "cf_pref_prog_n": sum(1 for it in self.pref_fifo if it.category == 1),
            "cf_blunder_fifo": len(self.blunder_fifo),
            "cf_roots_trap": self.stats["cf_roots_trap"],
            "cf_roots_prog": self.stats["cf_roots_prog"],
            "cf_repro_coll": self.stats["cf_repro_fail_coll"],
            "cf_repro_prog": self.stats["cf_repro_fail_prog"],
            "cf_qual_coll": self.stats["cf_qual_alt_coll"],
            "cf_qual_prog": self.stats["cf_qual_alt_prog"],
            "cf_qual_rate": round(qual_tot / float(max(1, repro_tot)), 4) if repro_tot > 0 else 0.0,
            "cf_distinct_acc": self.stats["cf_distinct_accepted_keys"],
            "cf_last_s": self.stats["cf_last_batch_s"],
            "cf_bps": self.stats["cf_last_boards_per_s"],
        }


def compute_cfpi_loss(
    logits_f: torch.Tensor,
    batch: dict[str, torch.Tensor],
    cf_coef: float = 0.05,
    fatal_coef: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, int]:
    """Compute exact Astra §4E soft-margin ranking + immediate safety-margin auxiliary losses."""
    dev = logits_f.device
    cf_mask = batch["cf_mask"]
    fatal_mask = batch["fatal_mask"]

    l_cf = torch.zeros((), device=dev, dtype=torch.float32)
    cf_acc = 0.0
    n_cf = int(cf_mask.sum().item())
    if n_cf > 0:
        z_cf = logits_f[cf_mask]
        w = batch["cf_w"][cf_mask]
        b = batch["cf_b"][cf_mask]
        z_w = z_cf.gather(-1, w.unsqueeze(-1)).squeeze(-1)
        z_b = z_cf.gather(-1, b.unsqueeze(-1)).squeeze(-1)
        l_cf = F.softplus(1.0 + z_b - z_w).mean()
        with torch.no_grad():
            cf_acc = float((z_cf.argmax(dim=-1) == w).float().mean().item())

    l_fatal = torch.zeros((), device=dev, dtype=torch.float32)
    n_fatal_active = 0
    if bool(fatal_mask.any().item()):
        z_f = logits_f[fatal_mask]
        sm = batch["fatal_sm"][fatal_mask]  # (K, 3) in {0, 1}
        n_safe = sm.sum(dim=-1)
        has_both = (n_safe > 0.5) & (n_safe < 2.5)
        if bool(has_both.any().item()):
            z_b2 = z_f[has_both]
            sm2 = sm[has_both]
            neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
            max_safe = torch.where(sm2 > 0.5, z_b2, neg_inf).max(dim=-1).values
            max_fatal = torch.where(sm2 < 0.5, z_b2, neg_inf).max(dim=-1).values
            margin = max_safe - max_fatal
            viol = margin < 2.0
            n_fatal_active = int(viol.sum().item())
            if n_fatal_active > 0:
                l_fatal = F.softplus(2.0 + max_fatal[viol] - max_safe[viol]).mean()

    total = cf_coef * l_cf + fatal_coef * l_fatal
    return total, l_cf.detach(), l_fatal.detach(), cf_acc, n_cf, n_fatal_active
