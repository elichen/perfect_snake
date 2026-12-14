"""Fast C-backed vectorized Snake environment with exact SnakeEnv parity."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REASON_NAMES = {
    0: None,
    1: "wall",
    2: "self",
    3: "stall",
    4: "win",
}


def _compile_or_load_lib() -> ctypes.CDLL:
    src_dir = Path(__file__).resolve().parent
    c_path = src_dir / "_fast_snake.c"
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    arch = platform.machine()
    so_path = src_dir / f"_fast_snake_{platform.system().lower()}_{arch}{ext}"

    need_build = (not so_path.exists()) or (c_path.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        tmp_path = so_path.with_suffix(f".tmp.{os.getpid()}{ext}")
        cc = os.environ.get("CC", "cc")
        base_flags = [cc, "-O3", "-shared", "-fPIC", str(c_path), "-o", str(tmp_path), "-lm"]
        # Try with OpenMP on Linux (Colab), fall back cleanly if unavailable (e.g. Apple clang).
        cmd_candidates = []
        if platform.system() == "Linux":
            cmd_candidates.append([cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(tmp_path), "-lm"])
            cmd_candidates.append([cc, "-O3", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(tmp_path), "-lm"])
        cmd_candidates.append(base_flags)

        last_err = None
        for cmd in cmd_candidates:
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                os.replace(tmp_path, so_path)
                last_err = None
                break
            last_err = res.stderr
        if last_err is not None:
            raise RuntimeError(f"Failed to compile {c_path}:\n{last_err}")

    lib = ctypes.CDLL(str(so_path))

    lib.vec_create.argtypes = [
        ctypes.c_int,      # num_envs
        ctypes.c_int,      # n
        ctypes.c_float,    # gamma
        ctypes.c_float,    # alpha
        ctypes.c_float,    # stall_penalty
        ctypes.c_float,    # curriculum_prob
        ctypes.c_float,    # curriculum_min_fill
        ctypes.c_float,    # curriculum_max_fill
        ctypes.c_float,    # flip_prob
        ctypes.c_int,      # auto_reset
        ctypes.c_int,      # compute_flood
        ctypes.c_int,      # max_no_food_override
        ctypes.c_uint64,   # seed
    ]
    lib.vec_create.restype = ctypes.c_void_p

    lib.vec_destroy.argtypes = [ctypes.c_void_p]
    lib.vec_destroy.restype = None

    lib.vec_set_collision_penalty.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.vec_set_collision_penalty.restype = None

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)

    lib.vec_reset_all.argtypes = [ctypes.c_void_p, u8_p, i32_p, i16_p, u8_p]
    lib.vec_reset_all.restype = None

    lib.vec_step.argtypes = [
        ctypes.c_void_p,
        i32_p,   # actions
        u8_p,    # boards_out
        i32_p,   # head_idx_out
        i16_p,   # length_out
        u8_p,    # flood_out
        f32_p,   # rewards_out
        u8_p,    # dones_out
        u8_p,    # reasons_out
        i32_p,   # ep_scores_out
        i32_p,   # ep_steps_out
        u8_p,    # ep_is_curr_out
        i16_p,   # ep_lens_out
    ]
    lib.vec_step.restype = None

    lib.vec_set_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,   # env_idx
        i16_p,          # snake_r
        i16_p,          # snake_c
        ctypes.c_int,   # length
        ctypes.c_int,   # direction
        ctypes.c_int,   # food_r
        ctypes.c_int,   # food_c
        ctypes.c_int,   # steps_since_food
        ctypes.c_int,   # score
        ctypes.c_int,   # total_steps
        ctypes.c_int,   # flipped
        u8_p,           # board_out
        i32_p,          # head_idx_out
        i16_p,          # length_out
        u8_p,           # flood_out
    ]
    lib.vec_set_state.restype = None

    lib.vec_step_one_forced_food.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,   # env_idx
        ctypes.c_int,   # action
        ctypes.c_int,   # forced_food_r
        ctypes.c_int,   # forced_food_c
        u8_p,           # board_out
        i32_p,          # head_idx_out
        i16_p,          # length_out
        u8_p,           # flood_out
        f32_p,          # reward_out
        u8_p,           # done_out
        u8_p,           # reason_out
        i32_p,          # ep_score_out
        i32_p,          # ep_steps_out
    ]
    lib.vec_step_one_forced_food.restype = None

    lib.vec_get_safe_actions.argtypes = [ctypes.c_void_p, u8_p]
    lib.vec_get_safe_actions.restype = None

    lib.vec_set_tail_safety_pbrs.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.vec_set_tail_safety_pbrs.restype = None

    lib.vec_get_successor_tail_reachable.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.vec_get_successor_tail_reachable.restype = None

    lib.vec_state_bytes.argtypes = []
    lib.vec_state_bytes.restype = ctypes.c_int

    lib.vec_snapshot_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    lib.vec_snapshot_state.restype = None

    lib.vec_restore_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.vec_restore_state.restype = None

    lib.vec_enable_repair_buffer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.vec_enable_repair_buffer.restype = ctypes.c_int

    lib.vec_enable_repair_buffer_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.vec_enable_repair_buffer_ex.restype = ctypes.c_int

    lib.vec_set_repair_choice_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vec_set_repair_choice_mode.restype = None

    lib.vec_set_repair_sampling.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.vec_set_repair_sampling.restype = None

    lib.vec_get_trap_band_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.vec_get_trap_band_stats.restype = None

    lib.vec_enable_opening_lanes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.vec_enable_opening_lanes.restype = ctypes.c_int

    lib.vec_get_opening_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.vec_get_opening_stats.restype = None

    lib.vec_get_raw_heads.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.vec_get_raw_heads.restype = None

    lib.vec_enable_cfpi_capture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vec_enable_cfpi_capture.restype = ctypes.c_int

    lib.vec_drain_cfpi_captures.argtypes = [
        ctypes.c_void_p,
        u8_p,
        u8_p,
        u8_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
    ]
    lib.vec_drain_cfpi_captures.restype = ctypes.c_int

    lib.vec_restore_states_batch_v2.argtypes = [
        ctypes.c_void_p,
        u8_p,
        u8_p,
        ctypes.c_int,
        i16_p,
        i32_p,
        i16_p,
        f32_p,
        u8_p,
    ]
    lib.vec_restore_states_batch_v2.restype = None

    lib.vec_step_masked_v2.argtypes = [
        ctypes.c_void_p,
        i32_p,
        u8_p,
        ctypes.c_int,
        i16_p,
        i32_p,
        i16_p,
        f32_p,
        u8_p,
        u8_p,
        u8_p,
    ]
    lib.vec_step_masked_v2.restype = None

    lib.vec_reseed_state_rng.argtypes = [u8_p, ctypes.c_uint64]
    lib.vec_reseed_state_rng.restype = None

    lib.vec_get_safe_masks_batch.argtypes = [ctypes.c_void_p, u8_p]
    lib.vec_get_safe_masks_batch.restype = None

    lib.vec_enable_harvest_history.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vec_enable_harvest_history.restype = ctypes.c_int

    lib.vec_step_harvest_v2.argtypes = [
        ctypes.c_void_p,
        i32_p,
        u8_p,
        ctypes.c_int,
        i16_p,
        i32_p,
        i16_p,
        f32_p,
        u8_p,
        u8_p,
        u8_p,
        u8_p,
        i32_p,
        i32_p,
    ]
    lib.vec_step_harvest_v2.restype = None

    lib.vec_extract_harvest_roots.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        u8_p,
        i32_p,
        u8_p,
        u8_p,
        ctypes.c_int,
    ]
    lib.vec_extract_harvest_roots.restype = ctypes.c_int

    lib.vec_get_repair_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.vec_get_repair_stats.restype = None

    lib.vec_get_obs_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.vec_get_obs_v2.restype = None

    lib.vec_step_repair.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.vec_step_repair.restype = None

    return lib


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _compile_or_load_lib()
    return _LIB


class FastSnakeVecEnv:
    """High-throughput C-backed vectorized Snake environment.

    Compact observation tuple per step:
      - boards:   uint8 (num_envs, n*n) with codes {0: empty, 1: body, 2: head, 3: food}
                  in the rotated (head facing up) & optionally episode-flipped frame.
      - head_idx: int32 (num_envs,) index in [0, n*n) of the head token.
      - lengths:  int16 (num_envs,) snake length.
      - floods:   uint8 (num_envs, n*n) optional 4-connected reachability map (training target only).
    """

    def __init__(
        self,
        num_envs: int,
        board_size: int = 20,
        gamma: float = 0.999,
        alpha: float = 0.2,
        collision_penalty: float = -1.0,
        stall_penalty: float = -1.0,
        curriculum_prob: float = 0.3,
        curriculum_min_fill: float = 0.5,
        curriculum_max_fill: float = 0.85,
        flip_prob: float = 0.5,
        auto_reset: bool = True,
        compute_flood: bool = True,
        max_no_food_override: int = 0,
        tail_safety_pbrs: float = 0.0,
        tail_safety_pbrs_min_fill: float = 0.0,
        repair_lanes: int = 0,
        repair_stall_lanes: int = 0,
        repair_nearmiss_lanes: int = 0,
        repair_nearmiss_margin: float = 0.0,
        repair_max_steps: int = 128,
        repair_choice_mode: bool = False,
        repair_min_pool_size: int = 0,
        repair_late_weight: float = 0.0,
        opening_lanes: int = 0,
        opening_target_score: int = 10,
        opening_max_steps: int = 256,
        seed: int = 42,
    ):
        self.lib = get_lib()
        self.num_envs = int(num_envs)
        self.board_size = int(board_size)
        self.area = self.board_size * self.board_size
        self.compute_flood = bool(compute_flood)

        self._handle = self.lib.vec_create(
            self.num_envs,
            self.board_size,
            float(gamma),
            float(alpha),
            float(stall_penalty),
            float(curriculum_prob),
            float(curriculum_min_fill),
            float(curriculum_max_fill),
            float(flip_prob),
            1 if auto_reset else 0,
            1 if compute_flood else 0,
            int(max_no_food_override),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
        if not self._handle:
            raise RuntimeError("vec_create failed")
        if collision_penalty != -1.0:
            self.lib.vec_set_collision_penalty(self._handle, float(collision_penalty))
        if tail_safety_pbrs != 0.0:
            self.lib.vec_set_tail_safety_pbrs(
                self._handle, float(tail_safety_pbrs), float(tail_safety_pbrs_min_fill)
            )
        self.repair_lanes = int(repair_lanes)
        self.repair_stall_lanes = int(repair_stall_lanes)
        self.repair_nearmiss_lanes = int(repair_nearmiss_lanes)
        self.repair_nearmiss_margin = float(repair_nearmiss_margin)
        self.repair_max_steps = int(repair_max_steps)
        self.repair_choice_mode = bool(repair_choice_mode)
        if self.repair_lanes > 0:
            if self.repair_stall_lanes > 0 or self.repair_nearmiss_margin > 0.0:
                rem = self.repair_lanes - self.repair_stall_lanes
                n_trap = rem // 2
                n_free = rem - n_trap
                # For 32 total with 10 stall: rem=22 -> 12 free / 10 trap / 10 stall
                if self.repair_lanes == 32 and self.repair_stall_lanes == 10:
                    n_free, n_trap = 12, 10
                rc = self.lib.vec_enable_repair_buffer_ex(
                    self._handle,
                    n_free,
                    n_trap,
                    self.repair_stall_lanes,
                    self.repair_nearmiss_lanes,
                    self.repair_max_steps,
                    float(self.repair_nearmiss_margin),
                )
            else:
                rc = self.lib.vec_enable_repair_buffer(self._handle, self.repair_lanes, self.repair_max_steps)
            if rc != 0:
                raise RuntimeError(f"vec_enable_repair_buffer failed with rc={rc}")
            if self.repair_choice_mode:
                self.lib.vec_set_repair_choice_mode(self._handle, 1)
            if int(repair_min_pool_size) > 0 or float(repair_late_weight) > 0.0:
                self.lib.vec_set_repair_sampling(
                    self._handle, int(repair_min_pool_size), float(repair_late_weight)
                )

        self.opening_lanes = int(opening_lanes)
        self.opening_target_score = int(opening_target_score)
        self.opening_max_steps = int(opening_max_steps)
        if self.opening_lanes > 0:
            rc = self.lib.vec_enable_opening_lanes(
                self._handle,
                self.opening_lanes,
                self.opening_target_score,
                self.opening_max_steps,
            )
            if rc != 0:
                raise RuntimeError(f"vec_enable_opening_lanes failed with rc={rc}")

        # Preallocated contiguous output buffers
        self.boards = np.zeros((self.num_envs, self.area), dtype=np.uint8)
        self.head_idx = np.zeros((self.num_envs,), dtype=np.int32)
        self.raw_heads = np.zeros((self.num_envs,), dtype=np.int32)
        self.lengths = np.zeros((self.num_envs,), dtype=np.int16)
        self.floods = np.zeros((self.num_envs, self.area), dtype=np.uint8) if compute_flood else None
        self.rewards = np.zeros((self.num_envs,), dtype=np.float32)
        self.dones = np.zeros((self.num_envs,), dtype=np.uint8)
        self.reasons = np.zeros((self.num_envs,), dtype=np.uint8)
        self.ep_scores = np.zeros((self.num_envs,), dtype=np.int32)
        self.ep_steps = np.zeros((self.num_envs,), dtype=np.int32)
        self.ep_is_curr = np.zeros((self.num_envs,), dtype=np.uint8)
        self.ep_lens = np.zeros((self.num_envs,), dtype=np.int16)
        self.safe_actions = np.zeros((self.num_envs, 3), dtype=np.uint8)
        self.succ_tail_valid = np.zeros((self.num_envs, 3), dtype=np.uint8)
        self.succ_tail_reach = np.zeros((self.num_envs, 3), dtype=np.uint8)
        self.truncs = np.zeros((self.num_envs,), dtype=np.uint8)
        self.trunc_boards = np.zeros((self.num_envs, self.area), dtype=np.uint8)
        self.trunc_heads = np.zeros((self.num_envs,), dtype=np.int32)
        self.trunc_lens = np.zeros((self.num_envs,), dtype=np.int16)
        self.boards_v2 = np.zeros((self.num_envs, self.area), dtype=np.int16)
        self.stall_frac = np.zeros((self.num_envs,), dtype=np.float32)
        self.trunc_boards_v2 = np.zeros((self.num_envs, self.area), dtype=np.int16)
        self.trunc_stall_frac = np.zeros((self.num_envs,), dtype=np.float32)
        self._repair_stats_buf = np.zeros((20,), dtype=np.uint64)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.vec_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _u8_ptr(self, arr: Optional[np.ndarray]):
        if arr is None:
            return ctypes.POINTER(ctypes.c_uint8)()
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def reset(self):
        self.lib.vec_reset_all(
            self._handle,
            self._u8_ptr(self.boards),
            self.head_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(self.floods),
        )
        return self.boards, self.head_idx, self.lengths, self.floods

    def get_safe_actions(self) -> np.ndarray:
        """Return (num_envs, 3) uint8 mask of 1-step surviving actions in agent action frame."""
        self.lib.vec_get_safe_actions(self._handle, self._u8_ptr(self.safe_actions))
        return self.safe_actions

    def get_successor_tail_reachable(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ((num_envs, 3) valid_mask, (num_envs, 3) tail_reachable) in agent action frame."""
        self.lib.vec_get_successor_tail_reachable(
            self._handle,
            self._u8_ptr(self.succ_tail_valid),
            self._u8_ptr(self.succ_tail_reach),
        )
        return self.succ_tail_valid, self.succ_tail_reach

    def step(self, actions: np.ndarray):
        act = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.vec_step(
            self._handle,
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._u8_ptr(self.boards),
            self.head_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(self.floods),
            self.rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._u8_ptr(self.dones),
            self._u8_ptr(self.reasons),
            self.ep_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.ep_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._u8_ptr(self.ep_is_curr),
            self.ep_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        )
        return (
            self.boards,
            self.head_idx,
            self.lengths,
            self.floods,
            self.rewards,
            self.dones,
            self.reasons,
            self.ep_scores,
            self.ep_steps,
            self.ep_is_curr,
            self.ep_lens,
        )

    def get_obs_v2(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ((num_envs, area) int16 ranked board, (num_envs,) float32 stall_frac)."""
        self.lib.vec_get_obs_v2(
            self._handle,
            self.boards_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self.stall_frac.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.boards_v2, self.stall_frac

    def step_repair(
        self,
        actions: np.ndarray,
        greedy_actions: Optional[np.ndarray] = None,
        logits: Optional[np.ndarray] = None,
    ):
        """Step envs with training-only pre-failure capture & dedicated repair lanes."""
        act = np.ascontiguousarray(actions, dtype=np.int32)
        if greedy_actions is not None:
            gact = np.ascontiguousarray(greedy_actions, dtype=np.int32)
            gptr = gact.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        else:
            gptr = ctypes.POINTER(ctypes.c_int32)()
        if logits is not None:
            larr = np.ascontiguousarray(logits, dtype=np.float32)
            lptr = larr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            lptr = ctypes.POINTER(ctypes.c_float)()
        self.lib.vec_step_repair(
            self._handle,
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            gptr,
            lptr,
            self._u8_ptr(self.boards),
            self.head_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(self.floods),
            self.rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._u8_ptr(self.dones),
            self._u8_ptr(self.truncs),
            self._u8_ptr(self.reasons),
            self.ep_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.ep_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._u8_ptr(self.ep_is_curr),
            self.ep_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(self.trunc_boards),
            self.trunc_heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.trunc_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self.trunc_boards_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self.trunc_stall_frac.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (
            self.boards,
            self.head_idx,
            self.lengths,
            self.floods,
            self.rewards,
            self.dones,
            self.truncs,
            self.reasons,
            self.ep_scores,
            self.ep_steps,
            self.ep_is_curr,
            self.ep_lens,
            self.trunc_boards,
            self.trunc_heads,
            self.trunc_lens,
        )

    def get_repair_stats(self) -> dict[str, int]:
        self.lib.vec_get_repair_stats(
            self._handle,
            self._repair_stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        s = [int(x) for x in self._repair_stats_buf]
        return {
            "free_pool_count": s[0],
            "free_pool_pushed": s[1],
            "trap_pool_count": s[2],
            "trap_pool_pushed": s[3],
            "greedy_fatal_free": s[4],
            "greedy_checked": s[5],
            "repair_segs_done": s[6],
            "repair_segs_survived": s[7],
            "stall_pool_count": s[8],
            "stall_pool_pushed": s[9],
            "stall_events": s[10],
            "nearmiss_pool_count": s[11],
            "nearmiss_pool_pushed": s[12],
            "stall_segs_ate": s[13],
            "stall_segs_stalled": s[14],
            "stall_segs_collided": s[15],
            "stall_segs_cutoff_nofood": s[16],
            "draws_free": s[17],
            "draws_trap": s[18],
            "draws_stall": s[19],
        }

    def get_opening_stats(self) -> dict[str, int]:
        buf = np.zeros((4,), dtype=np.uint64)
        self.lib.vec_get_opening_stats(
            self._handle,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return {
            "opening_segs_done": int(buf[0]),
            "opening_segs_reached": int(buf[1]),
            "opening_segs_collided": int(buf[2]),
            "opening_segs_stalled": int(buf[3]),
        }

    def get_raw_heads(self) -> np.ndarray:
        self.lib.vec_get_raw_heads(
            self._handle,
            self.raw_heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.raw_heads.copy()

    def get_trap_band_stats(self) -> tuple[list[int], list[int]]:
        c_buf = np.zeros((10,), dtype=np.uint64)
        d_buf = np.zeros((10,), dtype=np.uint64)
        self.lib.vec_get_trap_band_stats(
            self._handle,
            c_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            d_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return [int(x) for x in c_buf], [int(x) for x in d_buf]

    def snapshot_state_bytes(self, env_idx: int) -> np.ndarray:
        nbytes = int(self.lib.vec_state_bytes())
        buf = np.zeros((nbytes,), dtype=np.uint8)
        self.lib.vec_snapshot_state(self._handle, int(env_idx), self._u8_ptr(buf))
        return buf

    def restore_state_bytes(self, env_idx: int, state_bytes: np.ndarray):
        buf = np.ascontiguousarray(state_bytes, dtype=np.uint8)
        b = np.zeros((self.area,), dtype=np.uint8)
        h = np.zeros((1,), dtype=np.int32)
        l = np.zeros((1,), dtype=np.int16)
        fl = np.zeros((self.area,), dtype=np.uint8) if self.compute_flood else None
        self.lib.vec_restore_state(
            self._handle,
            int(env_idx),
            self._u8_ptr(buf),
            self._u8_ptr(b),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(fl),
        )
        return b, int(h[0]), int(l[0]), fl

    def state_nbytes(self) -> int:
        return int(self.lib.vec_state_bytes())

    def enable_cfpi_capture(self, cap: int = 4096) -> None:
        rc = self.lib.vec_enable_cfpi_capture(self._handle, int(cap))
        if rc != 0:
            raise RuntimeError(f"vec_enable_cfpi_capture failed rc={rc}")
        self._cfpi_cap = int(cap)
        self._cfpi_nbytes = self.state_nbytes()

    def drain_cfpi_captures(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cap = getattr(self, "_cfpi_cap", 4096)
        nb = getattr(self, "_cfpi_nbytes", self.state_nbytes())
        states = np.empty((cap, nb), dtype=np.uint8)
        kinds = np.empty((cap,), dtype=np.uint8)
        masks = np.empty((cap,), dtype=np.uint8)
        incs = np.empty((cap,), dtype=np.uint64)
        n = int(self.lib.vec_drain_cfpi_captures(
            self._handle,
            self._u8_ptr(states),
            self._u8_ptr(kinds),
            self._u8_ptr(masks),
            incs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            cap,
        ))
        return states[:n].copy(), kinds[:n].copy(), masks[:n].copy(), incs[:n].copy()

    def restore_states_batch_v2(
        self,
        states_u8: np.ndarray,
        flip_toggle: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        states = np.ascontiguousarray(states_u8, dtype=np.uint8)
        count = int(states.shape[0])
        assert count <= self.num_envs, f"count {count} > num_envs {self.num_envs}"
        ft = np.ascontiguousarray(flip_toggle, dtype=np.uint8) if flip_toggle is not None else None
        boards_v2 = np.empty((count, self.area), dtype=np.int16)
        heads = np.empty((count,), dtype=np.int32)
        lens = np.empty((count,), dtype=np.int16)
        sf = np.empty((count,), dtype=np.float32)
        sm = np.empty((count,), dtype=np.uint8)
        self.lib.vec_restore_states_batch_v2(
            self._handle,
            self._u8_ptr(states),
            self._u8_ptr(ft) if ft is not None else None,
            count,
            boards_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._u8_ptr(sm),
        )
        return boards_v2, heads, lens, sf, sm

    def step_masked_v2(
        self,
        actions: np.ndarray,
        active_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.ascontiguousarray(actions, dtype=np.int32)
        am = np.ascontiguousarray(active_mask, dtype=np.uint8)
        count = int(act.shape[0])
        assert count <= self.num_envs
        boards_v2 = np.zeros((count, self.area), dtype=np.int16)
        heads = np.zeros((count,), dtype=np.int32)
        lens = np.ones((count,), dtype=np.int16)
        sf = np.zeros((count,), dtype=np.float32)
        dones = np.zeros((count,), dtype=np.uint8)
        reasons = np.zeros((count,), dtype=np.uint8)
        ate = np.zeros((count,), dtype=np.uint8)
        self.lib.vec_step_masked_v2(
            self._handle,
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._u8_ptr(am),
            count,
            boards_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._u8_ptr(dones),
            self._u8_ptr(reasons),
            self._u8_ptr(ate),
        )
        return boards_v2, heads, lens, sf, dones, reasons, ate

    @staticmethod
    def reseed_state_bytes(state_bytes: np.ndarray, new_seed: int) -> np.ndarray:
        out = np.ascontiguousarray(state_bytes, dtype=np.uint8).copy()
        get_lib().vec_reseed_state_rng(
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(int(new_seed) & 0xFFFFFFFFFFFFFFFF),
        )
        return out

    def get_safe_masks_batch(self) -> np.ndarray:
        out = np.zeros((self.num_envs,), dtype=np.uint8)
        self.lib.vec_get_safe_masks_batch(self._handle, self._u8_ptr(out))
        return out

    def enable_harvest_history(self, hist_len: int = 512) -> None:
        rc = self.lib.vec_enable_harvest_history(self._handle, int(hist_len))
        if rc != 0:
            raise RuntimeError(f"vec_enable_harvest_history failed rc={rc}")

    def step_harvest_v2(
        self,
        actions: np.ndarray,
        active_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.ascontiguousarray(actions, dtype=np.int32)
        am = np.ascontiguousarray(active_mask, dtype=np.uint8)
        count = int(act.shape[0])
        assert count <= self.num_envs
        boards_v2 = np.zeros((count, self.area), dtype=np.int16)
        heads = np.zeros((count,), dtype=np.int32)
        lens = np.ones((count,), dtype=np.int16)
        sf = np.zeros((count,), dtype=np.float32)
        sm = np.zeros((count,), dtype=np.uint8)
        dones = np.zeros((count,), dtype=np.uint8)
        reasons = np.zeros((count,), dtype=np.uint8)
        ate = np.zeros((count,), dtype=np.uint8)
        scores = np.zeros((count,), dtype=np.int32)
        steps = np.zeros((count,), dtype=np.int32)
        self.lib.vec_step_harvest_v2(
            self._handle,
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._u8_ptr(am),
            count,
            boards_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._u8_ptr(sm),
            self._u8_ptr(dones),
            self._u8_ptr(reasons),
            self._u8_ptr(ate),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return boards_v2, heads, lens, sf, sm, dones, reasons, ate, scores, steps

    def extract_harvest_roots(self, env_idx: int, max_out: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nb = self.state_nbytes()
        states = np.empty((max_out, nb), dtype=np.uint8)
        dists = np.empty((max_out,), dtype=np.int32)
        bands = np.empty((max_out,), dtype=np.uint8)
        masks = np.empty((max_out,), dtype=np.uint8)
        n = int(self.lib.vec_extract_harvest_roots(
            self._handle,
            int(env_idx),
            self._u8_ptr(states),
            dists.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._u8_ptr(bands),
            self._u8_ptr(masks),
            int(max_out),
        ))
        return states[:n].copy(), dists[:n].copy(), bands[:n].copy(), masks[:n].copy()

    def set_state_for_test(
        self,
        env_idx: int,
        snake: list[tuple[int, int]],
        direction: int,
        food_pos: tuple[int, int],
        steps_since_food: int = 0,
        score: int = 0,
        total_steps: int = 0,
        flipped: bool = False,
    ):
        sr = np.array([p[0] for p in snake], dtype=np.int16)
        sc = np.array([p[1] for p in snake], dtype=np.int16)
        b = np.zeros((self.area,), dtype=np.uint8)
        h = np.zeros((1,), dtype=np.int32)
        l = np.zeros((1,), dtype=np.int16)
        fl = np.zeros((self.area,), dtype=np.uint8) if self.compute_flood else None
        self.lib.vec_set_state(
            self._handle,
            int(env_idx),
            sr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sc.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            len(snake),
            int(direction),
            int(food_pos[0]),
            int(food_pos[1]),
            int(steps_since_food),
            int(score),
            int(total_steps),
            1 if flipped else 0,
            self._u8_ptr(b),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(fl),
        )
        return b, int(h[0]), int(l[0]), fl

    def step_one_forced_food_for_test(
        self,
        env_idx: int,
        action: int,
        forced_food_pos: tuple[int, int] = (-1, -1),
    ):
        b = np.zeros((self.area,), dtype=np.uint8)
        h = np.zeros((1,), dtype=np.int32)
        l = np.zeros((1,), dtype=np.int16)
        fl = np.zeros((self.area,), dtype=np.uint8) if self.compute_flood else None
        rew = np.zeros((1,), dtype=np.float32)
        done = np.zeros((1,), dtype=np.uint8)
        reason = np.zeros((1,), dtype=np.uint8)
        ep_score = np.zeros((1,), dtype=np.int32)
        ep_steps = np.zeros((1,), dtype=np.int32)
        self.lib.vec_step_one_forced_food(
            self._handle,
            int(env_idx),
            int(action),
            int(forced_food_pos[0]),
            int(forced_food_pos[1]),
            self._u8_ptr(b),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._u8_ptr(fl),
            rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._u8_ptr(done),
            self._u8_ptr(reason),
            ep_score.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ep_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return (
            b,
            int(h[0]),
            int(l[0]),
            fl,
            float(rew[0]),
            bool(done[0]),
            REASON_NAMES[int(reason[0])],
            int(ep_score[0]),
            int(ep_steps[0]),
        )


def extract_compact_obs_from_snake_env(
    env,
    flipped: bool = False,
    include_flood: bool = False,
) -> tuple[np.ndarray, int, int, Optional[np.ndarray]]:
    """Reference converter from `snake_env.SnakeEnv` to compact Transformer obs."""
    n = env.n
    grid = np.zeros((n, n), dtype=np.uint8)
    # Body (including head initially)
    grid[env._occ] = 1
    # Food (only if board is not full and food is valid)
    fr, fc = env.food_pos
    if fr >= 0 and env.snake_length < n * n:
        grid[fr, fc] = 3
    # Head overwrites body/food so head_idx is always uniquely defined
    hr, hc = env.snake_head
    grid[hr, hc] = 2

    if env.direction != 0:
        grid = np.rot90(grid, k=env.direction).copy()
    if flipped:
        grid = np.flip(grid, axis=1).copy()

    flat = grid.reshape(-1)
    head_matches = np.flatnonzero(flat == 2)
    head_idx = int(head_matches[0])

    flood_flat = None
    if include_flood:
        ff = (env._flood_fill() > 0.5).astype(np.uint8)
        if env.direction != 0:
            ff = np.rot90(ff, k=env.direction).copy()
        if flipped:
            ff = np.flip(ff, axis=1).copy()
        flood_flat = ff.reshape(-1)

    return flat, head_idx, int(env.snake_length), flood_flat


def extract_compact_obs_v2_from_snake_env(
    env,
    flipped: bool = False,
    include_flood: bool = False,
) -> tuple[np.ndarray, int, int, float, Optional[np.ndarray]]:
    """Reference converter from `snake_env.SnakeEnv` to v2 full-observability compact obs.

    Returns (board_i16, head_idx, length, stall_frac, flood_flat) where:
      board_i16 codes: -1 = food, 0 = empty, 1..L = tail..head (1=tail, L=head)
      stall_frac = steps_since_food / (max_no_food + 1)
    """
    n = env.n
    area = n * n
    length = int(env.snake_length)
    grid = np.zeros((n, n), dtype=np.int16)

    fr, fc = env.food_pos
    if fr >= 0 and length < area:
        grid[fr, fc] = -1

    # env.snake is head-first deque of (r, c)
    for i, (sr, sc) in enumerate(env.snake):
        grid[sr, sc] = length - i

    if env.direction != 0:
        grid = np.rot90(grid, k=env.direction).copy()
    if flipped:
        grid = np.flip(grid, axis=1).copy()

    flat = grid.reshape(-1)
    head_matches = np.flatnonzero(flat == length)
    head_idx = int(head_matches[0])

    max_nf = max(80 + 4 * length, 2 * area)
    stall_frac = float(env.steps_since_food) / float(max_nf + 1)

    flood_flat = None
    if include_flood:
        ff = (env._flood_fill() > 0.5).astype(np.uint8)
        if env.direction != 0:
            ff = np.rot90(ff, k=env.direction).copy()
        if flipped:
            ff = np.flip(ff, axis=1).copy()
        flood_flat = ff.reshape(-1)

    return flat, head_idx, length, stall_frac, flood_flat
