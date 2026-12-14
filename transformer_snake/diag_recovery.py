"""Frozen-parent Recovery-Depth & Autonomous-Handoff Diagnostic (Read-Only).

Tests Astra's Q3 decision matrix on the exact 17 failed dev seeds of difflr_135M
(strictly read-only diagnosis, never used for training):
  - D0: exact reproduction (compiled BF16, batch_envs=64 padded)
  - D1-terminal: single safe-action fix at terminal blunder step (8 immediate blunders)
  - D1-late: last 8 branching decisions (matching CFPI capture window)
  - D1-wide: earlier branching decisions across 1..256 steps
  - D2 / D4: policy-guided limited-discrepancy beam search (K<=2, K<=4, beam=8, H_int=64)
             followed by FULL autonomous greedy Transformer continuation to WIN or DEATH!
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

from snake_env import SnakeEnv
from transformer_snake.eval_transformer import load_policy_checkpoint, _adjacent_hazards
from transformer_snake.fast_env import extract_compact_obs_v2_from_snake_env


def _safe_mask_snake_env(env: SnakeEnv) -> int:
    haz = _adjacent_hazards(env)
    sm = 0
    for a, h in enumerate(haz):
        if h in ("safe_free", "safe_tail"):
            sm |= (1 << a)
    return sm


def _popcount3(m: int) -> int:
    return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1)


@torch.no_grad()
def _forward_chunked(
    policy_fn,
    envs: list[SnakeEnv],
    device: torch.device,
    batch_size: int = 64,
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (logits [N,3], greedy [N]) in fixed batch_size padded chunks."""
    n = len(envs)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
    area = envs[0].n * envs[0].n
    out_logits = np.empty((n, 3), dtype=np.float32)
    out_acts = np.empty((n,), dtype=np.int32)

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        m = e - s
        b_arr = np.zeros((batch_size, area), dtype=np.int16)
        h_arr = np.zeros((batch_size,), dtype=np.int64)
        l_arr = np.ones((batch_size,), dtype=np.int16)
        sf_arr = np.zeros((batch_size,), dtype=np.float32)
        for j in range(m):
            b, h, l, sf = extract_compact_obs_v2_from_snake_env(envs[s + j])[:4]
            b_arr[j] = b
            h_arr[j] = h
            l_arr[j] = l
            sf_arr[j] = sf
        b_t = torch.from_numpy(b_arr).to(device, non_blocking=True)
        h_t = torch.from_numpy(h_arr).to(device, non_blocking=True)
        l_t = torch.from_numpy(l_arr).to(device, non_blocking=True)
        sf_t = torch.from_numpy(sf_arr).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg, _ = policy_fn(b_t, h_t, l_t, return_flood=False, stall_frac=sf_t)
        lg_np = lg[:m].float().cpu().numpy()
        out_logits[s:e] = lg_np
        out_acts[s:e] = np.argmax(lg_np, axis=-1).astype(np.int32)
    return out_logits, out_acts


@torch.no_grad()
def rollout_greedy_batch(
    policy_fn,
    snapshots: list[tuple],
    forced_first_actions: list[int] | None,
    device: torch.device,
    batch_size: int = 64,
    use_bf16: bool = True,
    max_steps: int = 30_000,
    board_size: int = 20,
) -> list[dict]:
    """Roll out a batch of cloned SnakeEnv states autonomously under frozen greedy policy."""
    n = len(snapshots)
    if n == 0:
        return []
    envs = [SnakeEnv(n=board_size) for _ in range(n)]
    start_scores = []
    active = []
    steps_taken = [0] * n
    foods_eaten = [0] * n
    first_food_step = [10**9] * n
    reasons = ["running"] * n
    final_scores = [0] * n
    for i, snap in enumerate(snapshots):
        envs[i]._restore_state(snap)
        start_scores.append(envs[i].score)
        final_scores[i] = envs[i].score
        if envs[i].snake_length >= board_size * board_size:
            reasons[i] = "win"
        else:
            active.append(i)

    # Optional forced first action
    if forced_first_actions is not None:
        next_active = []
        for idx in active:
            a = int(forced_first_actions[idx])
            old_sc = envs[idx].score
            _, _, term, trunc, info = envs[idx].step(a)
            steps_taken[idx] += 1
            if envs[idx].score > old_sc:
                foods_eaten[idx] += 1
                first_food_step[idx] = 1
            if term or trunc:
                reasons[idx] = info.get("reason", "done")
                final_scores[idx] = envs[idx].score
            else:
                next_active.append(idx)
        active = next_active

    step_num = 1 if forced_first_actions is not None else 0
    while active and step_num < max_steps:
        step_num += 1
        act_envs = [envs[i] for i in active]
        _, acts = _forward_chunked(policy_fn, act_envs, device, batch_size=batch_size, use_bf16=use_bf16)
        next_active = []
        for j, idx in enumerate(active):
            old_sc = envs[idx].score
            _, _, term, trunc, info = envs[idx].step(int(acts[j]))
            steps_taken[idx] += 1
            if envs[idx].score > old_sc:
                foods_eaten[idx] += 1
                if first_food_step[idx] > steps_taken[idx]:
                    first_food_step[idx] = steps_taken[idx]
            if term or trunc:
                reasons[idx] = info.get("reason", "done")
                final_scores[idx] = envs[idx].score
            else:
                next_active.append(idx)
        active = next_active

    for idx in active:
        reasons[idx] = "horizon"
        final_scores[idx] = envs[idx].score

    out = []
    for i in range(n):
        won = reasons[i] == "win"
        surv384 = won or (steps_taken[i] >= 384 and foods_eaten[i] >= 1)
        surv1024 = won or (steps_taken[i] >= 1024 and foods_eaten[i] >= 1)
        out.append({
            "steps": steps_taken[i],
            "foods": foods_eaten[i],
            "first_food": first_food_step[i] if first_food_step[i] < 10**8 else None,
            "reason": reasons[i],
            "start_score": start_scores[i],
            "final_score": final_scores[i],
            "won": won,
            "surv384_food": surv384,
            "surv1024_food": surv1024,
        })
    return out


@torch.no_grad()
def run_lds_beam_on_roots(
    policy_fn,
    root_snapshots: list[tuple],
    max_k: int,
    beam_width: int,
    int_horizon: int,
    device: torch.device,
    batch_size: int = 64,
    use_bf16: bool = True,
    board_size: int = 20,
) -> list[tuple[int, int, tuple]]:
    """Run policy-guided Limited-Discrepancy Beam Search from a list of root snapshots.

    Returns candidate handoff states as (root_idx, discrepancies_used, post_search_snapshot).
    """
    # Beam entry: (root_idx, env, disc_used, foods, sum_logprob, steps)
    beam = []
    for r_idx, snap in enumerate(root_snapshots):
        e = SnakeEnv(n=board_size)
        e._restore_state(snap)
        beam.append((r_idx, e, 0, 0, 0.0))

    # Group per root so each root keeps its own beam of width beam_width
    by_root: dict[int, list] = {r: [beam[r]] for r in range(len(root_snapshots))}
    handoff_cands: list[tuple[int, int, tuple]] = []

    for t in range(int_horizon):
        flat = [item for lst in by_root.values() for item in lst]
        if not flat:
            break
        envs = [it[1] for it in flat]
        logits, greedy = _forward_chunked(policy_fn, envs, device, batch_size=batch_size, use_bf16=use_bf16)

        next_by_root: dict[int, list] = {r: [] for r in range(len(root_snapshots))}
        for idx, (r_idx, env, disc, fds, slp) in enumerate(flat):
            sm = _safe_mask_snake_env(env)
            if sm == 0:
                continue
            ga = int(greedy[idx])
            lg = logits[idx]
            lg_shift = lg - lg.max()
            lse = float(np.log(np.exp(lg_shift).sum()))
            lps = lg_shift - lse

            cand_actions = []
            if sm & (1 << ga):
                cand_actions.append((ga, 0))
            if disc < max_k:
                # Non-greedy safe actions ordered by logit descending
                alts = [a for a in range(3) if a != ga and (sm & (1 << a))]
                alts.sort(key=lambda a: float(lg[a]), reverse=True)
                for a in alts:
                    cand_actions.append((a, 1))

            base_snap = env._snapshot_state()
            for ai, (a, d_inc) in enumerate(cand_actions):
                if ai == 0:
                    ce = env
                else:
                    ce = SnakeEnv(n=board_size)
                    ce._restore_state(base_snap)
                old_sc = ce.score
                _, _, term, trunc, info = ce.step(a)
                new_fds = fds + (1 if ce.score > old_sc else 0)
                new_disc = disc + d_inc
                new_slp = slp + float(lps[a])
                if term or trunc:
                    if info.get("reason") == "win":
                        handoff_cands.append((r_idx, new_disc, ce._snapshot_state()))
                    continue
                next_by_root[r_idx].append((r_idx, ce, new_disc, new_fds, new_slp))

        # Prune each root's beam to beam_width; prefer foods, fewer discrepancies, higher policy logprob
        for r_idx in range(len(root_snapshots)):
            lst = next_by_root[r_idx]
            if not lst:
                by_root[r_idx] = []
                continue
            # Deduplicate by (head, length, score, disc)
            seen = set()
            uniq = []
            lst.sort(key=lambda x: (x[3], -x[2], x[4]), reverse=True)
            for it in lst:
                k_sig = (it[1].snake_head, it[1].snake_length, it[1].score, it[2])
                if k_sig in seen:
                    continue
                seen.add(k_sig)
                uniq.append(it)
                if len(uniq) >= beam_width:
                    break
            by_root[r_idx] = uniq
            # Also collect mid-horizon handoff candidates at t==15 and t==31 for disc>=1!
            if t in (15, 31):
                for it in uniq[:4]:
                    if it[2] >= 1:
                        handoff_cands.append((r_idx, it[2], it[1]._snapshot_state()))

    # Collect final beam states at t == int_horizon
    for r_idx, lst in by_root.items():
        for it in lst:
            if it[2] >= 1:
                handoff_cands.append((r_idx, it[2], it[1]._snapshot_state()))
    return handoff_cands


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--audit-json", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-envs", type=int, default=64)
    args = parser.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    policy, ckpt = load_policy_checkpoint(args.checkpoint, device=dev)
    policy_fn = torch.compile(policy, mode="default")

    audit = json.loads(Path(args.audit_json).read_text())
    failed_seeds = list(audit["failed_seeds"])
    sample_by_seed = {f["seed"]: f for f in audit.get("sample_failures", [])}
    print(f"=== PHASE A: Reproducing {len(failed_seeds)} failed seeds in BF16 compiled B={args.batch_envs} ===", flush=True)

    envs = [SnakeEnv(n=20) for _ in failed_seeds]
    for e, s in zip(envs, failed_seeds):
        e.reset(seed=int(s))

    hist: list[deque] = [deque(maxlen=260) for _ in failed_seeds]
    active = list(range(len(failed_seeds)))
    term_info = [None] * len(failed_seeds)

    while active:
        act_envs = [envs[i] for i in active]
        logits, acts = _forward_chunked(policy_fn, act_envs, dev, batch_size=args.batch_envs, use_bf16=True)
        next_active = []
        for j, idx in enumerate(active):
            e = envs[idx]
            sm = _safe_mask_snake_env(e)
            ga = int(acts[j])
            lg = logits[j]
            hist[idx].append({
                "step": e.total_steps,
                "score": e.score,
                "snap": e._snapshot_state(),
                "sm": sm,
                "ga": ga,
                "lg": lg.tolist(),
            })
            _, _, term, trunc, info = e.step(ga)
            if term or trunc:
                term_info[idx] = {
                    "seed": failed_seeds[idx],
                    "score": e.score,
                    "steps": e.total_steps,
                    "reason": info.get("reason"),
                    "terminal_sm": sm,
                    "terminal_ga": ga,
                    "immediate_blunder": (sm != 0),
                }
            else:
                next_active.append(idx)
        active = next_active

    n_repro_exact = 0
    n_imm = 0
    n_trap = 0
    for ti in term_info:
        if ti["immediate_blunder"]:
            n_imm += 1
        else:
            n_trap += 1
        ref = sample_by_seed.get(ti["seed"])
        if ref is not None:
            ok = (ti["score"] == ref["score"] and ti["steps"] == ref["steps"] and ti["reason"] == ref["reason"])
            if ok:
                n_repro_exact += 1
            else:
                print(f"  [DIFF] seed={ti['seed']} got=({ti['score']},{ti['steps']},{ti['reason']}) ref=({ref['score']},{ref['steps']},{ref['reason']})", flush=True)
    print(
        f"Phase A done in {time.time()-t0:.1f}s: {len(term_info)} failures "
        f"(immediate_blunder={n_imm}, trapped={n_trap}), exact match vs sample_failures={n_repro_exact}/{len(sample_by_seed)}",
        flush=True,
    )

    # ==================== PHASE B: D1-terminal, D1-late, D1-wide ====================
    print("\n=== PHASE B: D1-terminal, D1-late (last 8 branching), D1-wide (up to 256 steps) ===", flush=True)
    t_b = time.time()
    d1_tasks = []  # (inc_idx, arm, dist_to_death, alt_a, snap)
    wide_roots_by_inc: list[list[tuple[int, tuple]]] = [[] for _ in failed_seeds]

    ranges = [(9, 16), (17, 32), (33, 64), (65, 128), (129, 256)]
    for i, ti in enumerate(term_info):
        h_list = list(hist[i])
        L = len(h_list)
        # Terminal state (d=0)
        term_entry = h_list[-1]
        if term_entry["sm"] != 0:
            for a in range(3):
                if a != term_entry["ga"] and (term_entry["sm"] & (1 << a)):
                    d1_tasks.append((i, "D1-terminal", 0, a, term_entry["snap"]))
            wide_roots_by_inc[i].append((0, term_entry["snap"]))

        # D1-late: last 8 branching decisions (d >= 1)
        late_ds = set()
        for d in range(1, L):
            entry = h_list[L - 1 - d]
            if _popcount3(entry["sm"]) >= 2:
                late_ds.add(d)
                for a in range(3):
                    if a != entry["ga"] and (entry["sm"] & (1 << a)):
                        d1_tasks.append((i, "D1-late", d, a, entry["snap"]))
                if len(late_ds) <= 2:
                    wide_roots_by_inc[i].append((d, entry["snap"]))
                if len(late_ds) >= 8:
                    break

        # D1-wide: up to 2 branching states per distance band beyond late_ds
        for lo, hi in ranges:
            picked = 0
            for d in range(lo, min(hi + 1, L)):
                if d in late_ds:
                    continue
                entry = h_list[L - 1 - d]
                if _popcount3(entry["sm"]) >= 2:
                    for a in range(3):
                        if a != entry["ga"] and (entry["sm"] & (1 << a)):
                            d1_tasks.append((i, "D1-wide", d, a, entry["snap"]))
                    if picked == 0:
                        wide_roots_by_inc[i].append((d, entry["snap"]))
                    picked += 1
                    if picked >= 2:
                        break

    print(f"Running {len(d1_tasks)} D1 counterfactual autonomous continuations to FULL GAME END...", flush=True)
    d1_res = rollout_greedy_batch(
        policy_fn,
        [x[4] for x in d1_tasks],
        [x[3] for x in d1_tasks],
        dev,
        batch_size=args.batch_envs,
        use_bf16=True,
        max_steps=30_000,
    )
    print(f"Phase B done in {time.time()-t_b:.1f}s!", flush=True)

    # Aggregate D1 results per incident and arm
    inc_report = []
    for i, ti in enumerate(term_info):
        inc_report.append({
            **ti,
            "D1_terminal": {"tried": 0, "surv384": 0, "surv1024": 0, "wins": 0},
            "D1_late": {"tried": 0, "surv384": 0, "surv1024": 0, "wins": 0},
            "D1_wide": {"tried": 0, "surv384": 0, "surv1024": 0, "wins": 0},
            "D2": {"cands": 0, "surv384": 0, "surv1024": 0, "wins": 0, "min_k_win": None},
            "D4": {"cands": 0, "surv384": 0, "surv1024": 0, "wins": 0, "min_k_win": None},
            "min_k_win": None,
            "min_k_1024": None,
        })

    for (inc_i, arm, dist, alt_a, _), r in zip(d1_tasks, d1_res):
        key = arm.replace("-", "_")
        slot = inc_report[inc_i][key]
        slot["tried"] += 1
        if r["surv384_food"]:
            slot["surv384"] += 1
        if r["surv1024_food"]:
            slot["surv1024"] += 1
            if inc_report[inc_i]["min_k_1024"] is None:
                inc_report[inc_i]["min_k_1024"] = 1
        if r["won"]:
            slot["wins"] += 1
            inc_report[inc_i]["min_k_win"] = 1

    def _summarize_arm(arm_key: str):
        w_tot = sum(1 for x in inc_report if x[arm_key]["wins"] > 0)
        s1024 = sum(1 for x in inc_report if x[arm_key]["surv1024"] > 0)
        s384 = sum(1 for x in inc_report if x[arm_key]["surv384"] > 0)
        w_imm = sum(1 for x in inc_report if x["immediate_blunder"] and x[arm_key]["wins"] > 0)
        w_trap = sum(1 for x in inc_report if (not x["immediate_blunder"]) and x[arm_key]["wins"] > 0)
        print(f"  {arm_key:12s}: full_WIN={w_tot:2d}/{len(inc_report)} (imm={w_imm}/{n_imm}, trap={w_trap}/{n_trap}) | surv1024+food={s1024:2d} | surv384+food={s384:2d}", flush=True)

    _summarize_arm("D1_terminal")
    _summarize_arm("D1_late")
    _summarize_arm("D1_wide")
    d1_any_win = sum(1 for x in inc_report if x["min_k_win"] == 1)
    d1_any_1024 = sum(1 for x in inc_report if x["min_k_1024"] == 1)
    print(f"  D1_COMBINED : full_WIN={d1_any_win:2d}/{len(inc_report)} | surv1024+food={d1_any_1024:2d}/{len(inc_report)}", flush=True)

    # ==================== PHASE C: D2 and D4 LDS Beam + Full Autonomous Handoff ====================
    for max_k, arm_key in ((2, "D2"), (4, "D4")):
        unsolved = [i for i, x in enumerate(inc_report) if x["min_k_win"] is None]
        if not unsolved:
            print(f"\n=== PHASE C ({arm_key}): ALL 17 ALREADY WON AT LOWER K! ===", flush=True)
            break
        print(f"\n=== PHASE C ({arm_key}, K<={max_k}, beam=8, H_int=64) on {len(unsolved)} unsolved incidents ===", flush=True)
        t_c = time.time()
        all_roots = []
        root_to_inc = []
        for inc_i in unsolved:
            # Up to 5 diverse roots per unsolved incident
            for dist, snap in wide_roots_by_inc[inc_i][:5]:
                all_roots.append(snap)
                root_to_inc.append(inc_i)

        cands = run_lds_beam_on_roots(
            policy_fn, all_roots, max_k=max_k, beam_width=8, int_horizon=64,
            device=dev, batch_size=args.batch_envs, use_bf16=True,
        )
        print(f"  {arm_key} beam generated {len(cands)} handoff candidates in {time.time()-t_c:.1f}s; rolling out autonomous continuations...", flush=True)
        t_r = time.time()
        h_res = rollout_greedy_batch(
            policy_fn,
            [c[2] for c in cands],
            None,
            dev,
            batch_size=args.batch_envs,
            use_bf16=True,
            max_steps=30_000,
        )
        for (r_idx, disc_used, _), res in zip(cands, h_res):
            inc_i = root_to_inc[r_idx]
            slot = inc_report[inc_i][arm_key]
            slot["cands"] += 1
            if res["surv384_food"]:
                slot["surv384"] += 1
            if res["surv1024_food"]:
                slot["surv1024"] += 1
                if inc_report[inc_i]["min_k_1024"] is None or disc_used < inc_report[inc_i]["min_k_1024"]:
                    inc_report[inc_i]["min_k_1024"] = disc_used
            if res["won"]:
                slot["wins"] += 1
                if slot["min_k_win"] is None or disc_used < slot["min_k_win"]:
                    slot["min_k_win"] = disc_used
                if inc_report[inc_i]["min_k_win"] is None or disc_used < inc_report[inc_i]["min_k_win"]:
                    inc_report[inc_i]["min_k_win"] = disc_used

        cum_win = sum(1 for x in inc_report if x["min_k_win"] is not None)
        cum_1024 = sum(1 for x in inc_report if x["min_k_1024"] is not None)
        print(f"  {arm_key} handoff done in {time.time()-t_r:.1f}s -> CUMULATIVE full_WIN={cum_win}/{len(inc_report)}, surv1024+food={cum_1024}/{len(inc_report)}", flush=True)

    print("\n=== PER-INCIDENT SUMMARY ===", flush=True)
    for x in inc_report:
        kind = "IMM " if x["immediate_blunder"] else "TRAP"
        print(
            f"  seed={x['seed']} score={x['score']:3d} {kind} reason={x['reason']:4s} | "
            f"D1_term={x['D1_terminal']['wins']} D1_late={x['D1_late']['wins']} D1_wide={x['D1_wide']['wins']} "
            f"D2={x['D2']['wins']} D4={x['D4']['wins']} | min_K_win={x['min_k_win']} min_K_1024={x['min_k_1024']}",
            flush=True,
        )

    summary = {
        "checkpoint": args.checkpoint,
        "total_incidents": len(inc_report),
        "immediate_blunders": n_imm,
        "trapped": n_trap,
        "exact_repro_count": n_repro_exact,
        "d1_terminal_wins": sum(1 for x in inc_report if x["D1_terminal"]["wins"] > 0),
        "d1_late_wins": sum(1 for x in inc_report if x["D1_late"]["wins"] > 0),
        "d1_wide_wins": sum(1 for x in inc_report if x["D1_wide"]["wins"] > 0),
        "d1_combined_wins": sum(1 for x in inc_report if x["min_k_win"] == 1),
        "d2_cum_wins": sum(1 for x in inc_report if x["min_k_win"] is not None and x["min_k_win"] <= 2),
        "d4_cum_wins": sum(1 for x in inc_report if x["min_k_win"] is not None and x["min_k_win"] <= 4),
        "d4_cum_1024": sum(1 for x in inc_report if x["min_k_1024"] is not None),
        "elapsed_s": round(time.time() - t0, 1),
        "incidents": inc_report,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDIAGNOSTIC COMPLETE in {summary['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
