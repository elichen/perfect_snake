"""Stage 1 local smoke & exact parity tests for Transformer Snake."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from snake_env import SnakeEnv  # noqa: E402
from transformer_snake.fast_env import (  # noqa: E402
    FastSnakeVecEnv,
    extract_compact_obs_from_snake_env,
)
from transformer_snake.model import SnakeTransformerPolicy, TransformerConfig  # noqa: E402


def test_random_trace_parity() -> None:
    """Replay random action traces across orientations & flips against reference SnakeEnv."""
    n = 20
    gamma = 0.999
    alpha = 0.2
    rng = np.random.default_rng(12345)

    vec = FastSnakeVecEnv(
        num_envs=1,
        board_size=n,
        gamma=gamma,
        alpha=alpha,
        curriculum_prob=0.0,
        flip_prob=0.0,
        auto_reset=False,
        compute_flood=True,
        seed=99,
    )

    total_steps_checked = 0
    for ep in range(24):
        flipped = bool(ep % 2 == 1)
        curr = (ep >= 12)
        ref = SnakeEnv(
            n=n,
            gamma=gamma,
            alpha=alpha,
            curriculum_prob=1.0 if curr else 0.0,
            flood_fill_obs=True,
            head_centered=False,
        )
        ref.reset(seed=5000 + ep)

        # Sync C env to exact reference initial state
        c_b, c_h, c_l, c_fl = vec.set_state_for_test(
            env_idx=0,
            snake=ref.snake,
            direction=ref.direction,
            food_pos=ref.food_pos,
            steps_since_food=ref.steps_since_food,
            score=ref.score,
            total_steps=ref.total_steps,
            flipped=flipped,
        )
        r_b, r_h, r_l, r_fl = extract_compact_obs_from_snake_env(ref, flipped=flipped, include_flood=True)
        assert np.array_equal(c_b, r_b), f"init board mismatch ep={ep} flipped={flipped}"
        assert c_h == r_h, f"init head mismatch ep={ep}: {c_h} vs {r_h}"
        assert c_l == r_l, f"init len mismatch ep={ep}: {c_l} vs {r_l}"
        assert np.array_equal(c_fl, r_fl), f"init flood mismatch ep={ep} flipped={flipped}"

        for _ in range(120):
            act = int(rng.integers(0, 3))
            # Apply flip mapping to reference SnakeEnv action (matching SnakeSymmetricAugmentation)
            ref_act = (2 - act) if (flipped and act != 1) else act
            _, ref_rew, ref_term, ref_trunc, ref_info = ref.step(ref_act)
            ref_done = ref_term or ref_trunc
            forced_food = ref.food_pos if ref.food_pos[0] >= 0 else (-1, -1)

            c_b, c_h, c_l, c_fl, c_rew, c_done, c_reason, c_score, c_steps = vec.step_one_forced_food_for_test(
                env_idx=0,
                action=act,
                forced_food_pos=forced_food,
            )
            r_b, r_h, r_l, r_fl = extract_compact_obs_from_snake_env(ref, flipped=flipped, include_flood=True)

            assert abs(c_rew - ref_rew) < 1e-5, f"reward mismatch ep={ep}: {c_rew} vs {ref_rew}"
            assert c_done == ref_done, f"done mismatch ep={ep}: {c_done} vs {ref_done}"
            assert c_reason == ref_info["reason"], f"reason mismatch ep={ep}: {c_reason} vs {ref_info['reason']}"
            assert c_score == ref.score, f"score mismatch ep={ep}: {c_score} vs {ref.score}"
            assert c_steps == ref.total_steps, f"steps mismatch ep={ep}: {c_steps} vs {ref.total_steps}"
            assert np.array_equal(c_b, r_b), f"board mismatch ep={ep}"
            assert c_h == r_h, f"head mismatch ep={ep}"
            assert c_l == r_l, f"len mismatch ep={ep}"
            assert np.array_equal(c_fl, r_fl), f"flood mismatch ep={ep}"
            total_steps_checked += 1
            if ref_done:
                break

    vec.close()
    print(f"[PASS] random/curriculum/flip trace parity ({total_steps_checked} steps exact)")


def test_edge_cases_parity() -> None:
    """Explicitly test vacating tail, enclosed head flood=0, starvation boundary, and full-board win."""
    # Use 4x4 board so full-board win and enclosed head are trivial to construct
    n = 4
    gamma = 0.999
    alpha = 0.2
    vec = FastSnakeVecEnv(num_envs=1, board_size=n, gamma=gamma, alpha=alpha, auto_reset=False, compute_flood=True)

    # 1) Vacating tail move (safe!)
    # 2x2 square snake: head (1,1) -> (1,2) -> (2,2) -> (2,1) (tail), heading left (dir=3), wait:
    # head (1,1), neck (1,2) => heading left (0, -1). Turn left (0) => down (+1, 0) => (2,1) == tail!
    ref = SnakeEnv(n=n, gamma=gamma, alpha=alpha, flood_fill_obs=True)
    ref.reset(seed=1)
    ref.snake = [(1, 1), (1, 2), (2, 2), (2, 1)]
    ref.direction = 3
    ref.food_pos = (0, 0)
    ref.steps_since_food = 0
    ref.score = 1
    ref.total_steps = 5
    ref.prev_phi = ref._compute_phi()

    vec.set_state_for_test(0, ref.snake, ref.direction, ref.food_pos, 0, 1, 5, False)
    _, ref_rew, ref_term, _, ref_info = ref.step(0)  # turn left into vacating tail (2,1)
    c_b, c_h, c_l, c_fl, c_rew, c_done, c_reason, _, _ = vec.step_one_forced_food_for_test(0, 0, ref.food_pos)
    r_b, r_h, r_l, r_fl = extract_compact_obs_from_snake_env(ref, False, True)
    assert not ref_term and not c_done, "vacating tail move must survive!"
    assert abs(c_rew - ref_rew) < 1e-5
    assert np.array_equal(c_b, r_b) and np.array_equal(c_fl, r_fl)

    # 2) Full-board win (length 15 -> 16 on 4x4)
    # Hamiltonian path leaving (0,0) empty for food, head at (0,1) facing left (dir=3)
    ham = [
        (0, 1), (0, 2), (0, 3),
        (1, 3), (1, 2), (1, 1), (1, 0),
        (2, 0), (2, 1), (2, 2), (2, 3),
        (3, 3), (3, 2), (3, 1), (3, 0),
    ]
    ref.snake = list(ham)
    ref.direction = 3
    ref.food_pos = (0, 0)
    ref.steps_since_food = 10
    ref.score = 12
    ref.total_steps = 50
    ref.prev_phi = ref._compute_phi()
    vec.set_state_for_test(0, ref.snake, ref.direction, ref.food_pos, 10, 12, 50, False)
    _, ref_rew, ref_term, _, ref_info = ref.step(1)  # straight into (0,0) = WIN!
    c_b, c_h, c_l, c_fl, c_rew, c_done, c_reason, c_score, _ = vec.step_one_forced_food_for_test(0, 1, (-1, -1))
    r_b, r_h, r_l, r_fl = extract_compact_obs_from_snake_env(ref, False, True)
    assert ref_term and c_done and c_reason == "win" and ref_info["reason"] == "win"
    assert abs(c_rew - 1.0) < 1e-6 and abs(ref_rew - 1.0) < 1e-6
    assert c_l == 16 and c_score == 13
    assert np.array_equal(c_b, r_b) and np.array_equal(c_fl, r_fl)
    # Enclosed head on full board -> flood map must be all zeros!
    assert int(c_fl.sum()) == 0 and int(r_fl.sum()) == 0

    # 3) Starvation exact boundary: steps_since_food > max_no_food
    ref.snake = [(1, 1), (1, 2), (1, 3)]
    ref.direction = 3
    ref.food_pos = (3, 3)
    mnf = ref.max_no_food
    ref.steps_since_food = mnf - 1
    ref.score = 0
    ref.total_steps = mnf - 1
    ref.prev_phi = ref._compute_phi()
    vec.set_state_for_test(0, ref.snake, ref.direction, ref.food_pos, mnf - 1, 0, mnf - 1, False)
    # Step to steps_since_food == mnf -> NOT stalled yet!
    _, r1, t1, _, i1 = ref.step(1)
    _, _, _, _, cr1, cd1, cre1, _, _ = vec.step_one_forced_food_for_test(0, 1, ref.food_pos)
    assert not t1 and not cd1 and abs(r1 - cr1) < 1e-5
    # Next step -> steps_since_food == mnf + 1 -> STALL!
    _, r2, t2, _, i2 = ref.step(0)  # turn left (down) into (2,0)
    _, _, _, _, cr2, cd2, cre2, _, _ = vec.step_one_forced_food_for_test(0, 0, ref.food_pos)
    assert t2 and cd2 and i2["reason"] == "stall" and cre2 == "stall"
    assert abs(r2 - cr2) < 1e-5

    # 4) Curriculum resets validity in C env
    vec20 = FastSnakeVecEnv(num_envs=32, board_size=20, curriculum_prob=1.0, flip_prob=0.5, seed=77)
    b, h, l, fl = vec20.reset()
    assert (l >= 200).all() and (l <= 340).all(), f"curriculum lengths out of range: {l.min()}..{l.max()}"
    assert (b == 2).sum(axis=1).min() == 1 and (b == 2).sum(axis=1).max() == 1
    assert (b == 3).sum(axis=1).min() == 1 and (b == 3).sum(axis=1).max() == 1
    vec20.close()
    vec.close()
    print("[PASS] edge-case parity (vacating tail, win, enclosed flood=0, starvation boundary, curriculum)")


def test_model_invariants_and_flood_overfit() -> None:
    """Test flood-label invariance, SDPA vs head-attn parity, initial PPO ratio=1, and disconnected pocket overfit."""
    torch.manual_seed(0)
    vec = FastSnakeVecEnv(num_envs=32, board_size=20, curriculum_prob=0.8, flip_prob=0.5, compute_flood=True, seed=42)
    b_np, h_np, l_np, fl_np = vec.reset()
    # Step a bit to create interesting disconnected pockets
    for _ in range(10):
        b_np, h_np, l_np, fl_np, *_ = vec.step(np.random.default_rng(1).integers(0, 3, size=32, dtype=np.int32))
    vec.close()

    b_t = torch.from_numpy(b_np.copy())
    h_t = torch.from_numpy(h_np.astype(np.int64))
    l_t = torch.from_numpy(l_np.copy())
    fl_t = torch.from_numpy(fl_np.copy())

    for pos_enc in ("rope", "relbias", "abs2d"):
        cfg = TransformerConfig(board_size=20, n_layers=3, d_model=96, n_heads=3, pos_enc=pos_enc)
        policy = SnakeTransformerPolicy(cfg)
        policy.eval()

        # 1) Flood invariance: actor logits do not depend on flood labels at all
        logits_a, val_a = policy(b_t, h_t, l_t, return_flood=False)
        logits_b, val_b, flood_b, attns = policy(b_t, h_t, l_t, return_flood=True, return_head_attn=True)
        assert torch.allclose(logits_a, logits_b, atol=1e-6), f"{pos_enc}: logits mismatch with/without flood/attn"
        assert torch.allclose(val_a, val_b, atol=1e-6), f"{pos_enc}: value mismatch"
        assert flood_b.shape == (32, 400)
        assert len(attns) == 3 and attns[-1].shape == (32, 3, 400)
        assert torch.allclose(attns[-1].sum(dim=-1), torch.ones(32, 3), atol=1e-5), f"{pos_enc}: attn weights don't sum to 1"

        # 2) Initial PPO ratio == 1.0
        dist_old = Categorical(logits=logits_a)
        acts = dist_old.sample()
        old_lp = dist_old.log_prob(acts)
        logits_new, _ = policy(b_t, h_t, l_t, return_flood=False)
        new_lp = Categorical(logits=logits_new).log_prob(acts)
        ratio = (new_lp - old_lp).exp()
        assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6), f"{pos_enc}: initial PPO ratio != 1"

    print("[PASS] model invariants (rope/relbias/abs2d: flood invariance, head-attn parity, initial PPO ratio=1)")

    # 3) Overfit small batch with disconnected free pockets (RoPE baseline)
    # Explicitly construct boards where a snake wall splits the 20x20 board into 2 disconnected halves!
    boards_list, heads_list, lens_list, floods_list = [], [], [], []
    ref = SnakeEnv(n=20, flood_fill_obs=True)
    for col_wall in range(4, 16, 2):
        # Vertical body wall across column `col_wall` from row 0..19 (length 20), head at (10, col_wall - 1)
        wall = [(10, col_wall - 1), (10, col_wall)] + [(r, col_wall) for r in range(9, -1, -1)]
        # Make a valid contiguous wall splitting left and right halves
        snake = [(r, col_wall) for r in range(20)]  # head at (0, col_wall), splits left [0..col_wall-1] vs right [col_wall+1..19]
        # Wait: from (0, col_wall), head can reach BOTH sides! To create a disconnected pocket,
        # put a horizontal barrier from col 0..col_wall and vertical from row 0..10 enclosing top-left,
        # while head is outside!
        snake = []
        for c in range(0, col_wall + 1):
            snake.append((col_wall, c))
        for r in range(col_wall - 1, -1, -1):
            snake.append((r, col_wall))
        # Reverse so head is at (col_wall, 0) on the outside? Wait: (col_wall, 0) touches row col_wall-1 (inside) AND row col_wall+1 (outside).
        # To truly disconnect top-left [0..col_wall-1, 0..col_wall-1], close row col_wall from col 0..col_wall AND col col_wall from row 0..col_wall,
        # then extend the head 1 step south to (col_wall+1, 0) so head ONLY touches the outside!
        snake = [(col_wall + 1, 0)] + [(col_wall, c) for c in range(0, col_wall + 1)] + [(r, col_wall) for r in range(col_wall - 1, -1, -1)]
        ref.reset(seed=1)
        ref.snake = snake
        ref.direction = 2  # facing down
        ref.food_pos = (19, 19)
        rb, rh, rl, rfl = extract_compact_obs_from_snake_env(ref, False, True)
        # Verify there ARE disconnected free cells
        free = (rb == 0) | (rb == 3)
        disconn = free & (rfl == 0)
        assert int(disconn.sum()) > 10, "expected disconnected pocket"
        boards_list.append(rb)
        heads_list.append(rh)
        lens_list.append(rl)
        floods_list.append(rfl)

    bb = torch.from_numpy(np.stack(boards_list))
    hh = torch.tensor(heads_list, dtype=torch.int64)
    ll = torch.tensor(lens_list, dtype=torch.int16)
    ff = torch.from_numpy(np.stack(floods_list)).float()

    cfg = TransformerConfig(board_size=20, n_layers=3, d_model=96, n_heads=3, pos_enc="rope")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    policy = SnakeTransformerPolicy(cfg).to(dev)
    bb, hh, ll, ff = bb.to(dev), hh.to(dev), ll.to(dev), ff.to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        _, _, fl_logits, _ = policy(bb, hh, ll, return_flood=True)
        loss = F.binary_cross_entropy_with_logits(fl_logits, ff)
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, _, fl_logits, _ = policy(bb, hh, ll, return_flood=True)
        free_mask = (bb == 0) | (bb == 3)
        pred = fl_logits > 0.0
        true = ff > 0.5
        inter = (pred & true & free_mask).sum().float()
        union = ((pred | true) & free_mask).sum().float()
        iou = float((inter / union).item())
        disconn_true = (~true) & free_mask
        drec = float(((~pred) & disconn_true).sum().float() / disconn_true.sum().float())
    assert iou > 0.95 and drec > 0.95, f"flood overfit failed: iou={iou:.3f}, drec={drec:.3f}"
    print(f"[PASS] disconnected-pocket flood overfit (loss={loss.item():.4f}, free_IoU={iou:.3f}, disconn_recall={drec:.3f})")


def test_c_env_speed() -> None:
    vec = FastSnakeVecEnv(num_envs=256, board_size=20, curriculum_prob=0.3, flip_prob=0.5, compute_flood=True, seed=1)
    vec.reset()
    acts = np.ones((256,), dtype=np.int32)
    t0 = time.perf_counter()
    steps = 256
    for _ in range(steps):
        vec.step(acts)
    dt = time.perf_counter() - t0
    sps = (256 * steps) / dt
    vec.close()
    print(f"[BENCH] FastSnakeVecEnv (256 envs, 20x20 + BFS flood): {sps:,.0f} env steps/s ({dt*1000:.1f} ms per 65,536 rollout)")


if __name__ == "__main__":
    test_random_trace_parity()
    test_edge_cases_parity()
    test_model_invariants_and_flood_overfit()
    test_c_env_speed()
    print("ALL STAGE-1 LOCAL PARITY & SMOKE CHECKS PASSED!")
