"""Full-episode Monte Carlo critic calibration with PopArt for long-horizon PPO.

Collects completed natural trajectories from the frozen stochastic training
policy, computes exact backward discounted MC returns G_t = r_t + gamma * G_{t+1},
trains only (value_fc1, value_fc2) on detached pooled embeddings, and enforces a
hard held-out calibration gate before unfreezing the actor.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from transformer_snake.fast_env import FastSnakeVecEnv
from transformer_snake.model import SnakeTransformerPolicy


def run_popart_mc_calibration(
    raw_model: SnakeTransformerPolicy,
    *,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    gamma: float,
    alpha: float,
    collision_penalty: float,
    stall_penalty: float,
    flip_prob: float,
    n_episodes: int = 160,
    num_envs: int = 128,
    stride: int = 4,
    epochs: int = 20,
    lr: float = 3e-4,
    minibatch_size: int = 2048,
    seed: int = 77701,
    out_json: Path | None = None,
    enforce_gate: bool = True,
) -> dict:
    assert raw_model.cfg.popart, "PopArt must be enabled on model before MC calibration"
    t0 = time.time()
    obs_v2 = raw_model.cfg.obs_version >= 2
    area = raw_model.board_size * raw_model.board_size

    # 1. Snapshot frozen-policy logits on a fixed 128-board probe batch
    probe_env = FastSnakeVecEnv(
        num_envs=128,
        board_size=raw_model.board_size,
        gamma=gamma,
        alpha=alpha,
        collision_penalty=collision_penalty,
        stall_penalty=stall_penalty,
        curriculum_prob=0.5,
        curriculum_min_fill=0.40,
        curriculum_max_fill=0.90,
        flip_prob=0.0,
        auto_reset=False,
        compute_flood=False,
        seed=seed + 17,
    )
    pb_v1, ph, pl, _ = probe_env.reset()
    if obs_v2:
        pb, psf = probe_env.get_obs_v2()
        pb_t = torch.from_numpy(pb.copy()).to(device)
        psf_t = torch.from_numpy(psf.copy()).to(device)
    else:
        pb_t = torch.from_numpy(pb_v1.copy()).to(device)
        psf_t = None
    ph_t = torch.from_numpy(ph.astype(np.int64).copy()).to(device)
    pl_t = torch.from_numpy(pl.copy()).to(device)
    probe_env.close()

    raw_model.eval()
    with torch.no_grad():
        pre_logits, _ = raw_model(pb_t, ph_t, pl_t, return_flood=False, stall_frac=psf_t)
        pre_logits = pre_logits.float().cpu()

    # 2. Collect exactly ONE completed natural episode per lane (100% unbiased i.i.d., zero survivorship bias!)
    n_lanes = int(n_episodes)
    fwd_chunk = min(128, n_lanes)
    env = FastSnakeVecEnv(
        num_envs=n_lanes,
        board_size=raw_model.board_size,
        gamma=gamma,
        alpha=alpha,
        collision_penalty=collision_penalty,
        stall_penalty=stall_penalty,
        curriculum_prob=0.0,
        flip_prob=flip_prob,
        auto_reset=True,
        compute_flood=False,
        seed=seed,
    )
    b_v1, h_np, l_np, _ = env.reset()
    if obs_v2:
        b_np, sf_np = env.get_obs_v2()
    else:
        b_np, sf_np = b_v1, None

    lane_rewards: list[list[float]] = [[] for _ in range(n_lanes)]
    lane_samples: list[list[tuple[int, np.ndarray, int]]] = [[] for _ in range(n_lanes)]
    lane_steps = [0] * n_lanes
    lane_finished = [False] * n_lanes

    ep_pooled: list[np.ndarray | None] = [None] * n_lanes
    ep_returns: list[np.ndarray | None] = [None] * n_lanes
    ep_lens: list[np.ndarray | None] = [None] * n_lanes
    ep_scores = [0] * n_lanes
    ep_wins = [0] * n_lanes
    n_finished = 0
    total_env_steps = 0

    print(
        f"[PopArt-MC] Collecting {n_lanes} i.i.d. 1-per-lane natural episodes "
        f"(gamma={gamma}, coll={collision_penalty}, stall={stall_penalty}, stride={stride})...",
        flush=True,
    )

    with torch.no_grad():
        while n_finished < n_lanes:
            active_idx = [i for i in range(n_lanes) if not lane_finished[i]]
            acts = np.ones((n_lanes,), dtype=np.int32)
            # Only run forward pass on still-active lanes (fast as early/mid episodes finish!)
            for s_off in range(0, len(active_idx), fwd_chunk):
                sub = active_idx[s_off : s_off + fwd_chunk]
                m_sub = len(sub)
                bt = torch.from_numpy(b_np[sub]).to(device, non_blocking=True)
                ht = torch.from_numpy(h_np[sub].astype(np.int64)).to(device, non_blocking=True)
                lt = torch.from_numpy(l_np[sub]).to(device, non_blocking=True)
                sft = torch.from_numpy(sf_np[sub]).to(device, non_blocking=True) if obs_v2 else None
                bar_sub = torch.arange(m_sub, device=device)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    tokens, _ = raw_model.encode_tokens(bt, ht, lt, return_head_attn=False, stall_frac=sft)
                    head_emb = tokens[bar_sub, ht]
                    mean_emb = tokens.mean(dim=1)
                    pooled = torch.cat([head_emb, mean_emb], dim=-1)
                    logits = raw_model.actor_fc2(torch.nn.functional.gelu(raw_model.actor_fc1(pooled))).float()
                    if raw_model.action_fc2 is not None:
                        logits, _ = raw_model(bt, ht, lt, return_flood=False, stall_frac=sft)

                probs = torch.softmax(logits.float(), dim=-1)
                sub_acts = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy().astype(np.int32)
                pooled_fp16 = pooled.detach().to(torch.float16).cpu().numpy()

                for k, i in enumerate(sub):
                    acts[i] = sub_acts[k]
                    t_i = lane_steps[i]
                    if (t_i % stride) == 0:
                        lane_samples[i].append((t_i, pooled_fp16[k].copy(), int(l_np[i])))

            b_v1, h_np, l_np, _, rew_np, done_np, reason_np, ep_sc_np, _, _, _ = env.step(acts)
            if obs_v2:
                b_np, sf_np = env.get_obs_v2()
            else:
                b_np = b_v1
            total_env_steps += len(active_idx)

            for i in active_idx:
                lane_rewards[i].append(float(rew_np[i]))
                lane_steps[i] += 1
                if done_np[i]:
                    rews = lane_rewards[i]
                    T_ep = len(rews)
                    mc = np.empty((T_ep,), dtype=np.float32)
                    g = 0.0
                    for t_k in range(T_ep - 1, -1, -1):
                        g = rews[t_k] + gamma * g
                        mc[t_k] = g
                    s_idx = [x[0] for x in lane_samples[i]]
                    ep_pooled[i] = np.stack([x[1] for x in lane_samples[i]], axis=0)
                    ep_returns[i] = mc[s_idx]
                    ep_lens[i] = np.array([x[2] for x in lane_samples[i]], dtype=np.int16)
                    ep_scores[i] = int(ep_sc_np[i])
                    ep_wins[i] = 1 if int(reason_np[i]) == 4 else 0
                    lane_finished[i] = True
                    n_finished += 1
                    lane_rewards[i].clear()
                    lane_samples[i].clear()

    env.close()
    t_col = time.time() - t0
    n_done = n_lanes
    n_train_ep = max(1, int(round(0.75 * n_done)))
    if n_done - n_train_ep < 10 and n_done >= 20:
        n_train_ep = n_done - 10

    X_tr = torch.from_numpy(np.concatenate(ep_pooled[:n_train_ep], axis=0))
    y_tr = torch.from_numpy(np.concatenate(ep_returns[:n_train_ep], axis=0))
    l_tr = np.concatenate(ep_lens[:n_train_ep], axis=0)
    X_va = torch.from_numpy(np.concatenate(ep_pooled[n_train_ep:], axis=0))
    y_va = torch.from_numpy(np.concatenate(ep_returns[n_train_ep:], axis=0))
    l_va = np.concatenate(ep_lens[n_train_ep:], axis=0)
    completed_scores = ep_scores
    completed_wins = ep_wins

    print(
        f"[PopArt-MC] Collected {n_done} i.i.d. eps ({total_env_steps:,} active steps in {t_col:.1f}s): "
        f"train_wins={sum(ep_wins[:n_train_ep])}/{n_train_ep} ({100*np.mean(ep_wins[:n_train_ep]):.1f}%) "
        f"val_wins={sum(ep_wins[n_train_ep:])}/{n_done-n_train_ep} ({100*np.mean(ep_wins[n_train_ep:]):.1f}%) "
        f"mean_sc={np.mean(completed_scores):.1f} | "
        f"train_states={len(y_tr):,} val_states={len(y_va):,} "
        f"y_tr={y_tr.mean():.2f}±{y_tr.std():.2f} y_va={y_va.mean():.2f}±{y_va.std():.2f}",
        flush=True,
    )

    # 3. Exact PopArt init on train MC returns (output-preserving)
    mu0, sig0 = raw_model.update_popart(y_tr.to(device), exact_init=True)
    print(f"[PopArt-MC] Initialized PopArt stats: mu={mu0:.3f} sigma={sig0:.3f}", flush=True)

    # 4. Freeze everything except value_fc1 and value_fc2 and fit unclipped normalized MSE
    orig_req_grad = {n: p.requires_grad for n, p in raw_model.named_parameters()}
    critic_params = []
    for n, p in raw_model.named_parameters():
        is_c = n.startswith(("value_fc1.", "value_fc2."))
        p.requires_grad_(is_c)
        if is_c:
            critic_params.append(p)

    # Reset value_fc2 bias/weights cleanly or fine-tune from rescaled weights? Fine-tune from rescaled weights with fresh Adam!
    cal_opt = torch.optim.Adam(critic_params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    mu_t = raw_model.popart_mu.float()
    sig_t = raw_model.popart_sigma.float()
    N_tr = len(y_tr)

    raw_model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N_tr)
        loss_sum = 0.0
        n_b = 0
        for s in range(0, N_tr, minibatch_size):
            idx = perm[s : s + minibatch_size]
            xb = X_tr[idx].to(device=device, dtype=torch.float32)
            yb = y_tr[idx].to(device=device, dtype=torch.float32)
            ret_z = (yb - mu_t) / sig_t
            _, pred_z = raw_model.value_from_pooled(xb)
            loss = 0.5 * (pred_z - ret_z).square().mean()
            cal_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            cal_opt.step()
            loss_sum += float(loss.item())
            n_b += 1
        if ep in (1, 5, 10, epochs):
            print(f"  [PopArt-MC ep {ep:2d}/{epochs}] norm_mse={loss_sum/max(1,n_b):.5f}", flush=True)

    # Restore requires_grad
    for n, p in raw_model.named_parameters():
        p.requires_grad_(orig_req_grad[n])

    # 5. Evaluate on held-out completed natural episodes + frozen-policy parity
    raw_model.eval()
    preds_va_list = []
    with torch.no_grad():
        for s in range(0, len(y_va), 4096):
            xb = X_va[s : s + 4096].to(device=device, dtype=torch.float32)
            raw_v, _ = raw_model.value_from_pooled(xb)
            preds_va_list.append(raw_v.cpu())
        post_logits, _ = raw_model(pb_t, ph_t, pl_t, return_flood=False, stall_frac=psf_t)
        post_logits = post_logits.float().cpu()

    pred_va = torch.cat(preds_va_list, dim=0)
    y_va_f = y_va.float()
    diff_va = pred_va - y_va_f
    val_std = float(y_va_f.std().item())
    val_var = float(y_va_f.var().item())
    mc_ev = float(1.0 - float(diff_va.var().item()) / max(1e-8, val_var))
    mean_bias = float(diff_va.mean().item())
    abs_bias_sig = abs(mean_bias) / max(1e-8, val_std)
    logit_max_diff = float((pre_logits - post_logits).abs().max().item())
    greedy_flips = int((pre_logits.argmax(-1) != post_logits.argmax(-1)).sum().item())
    has_nan = bool(
        torch.isnan(pred_va).any().item()
        or torch.isnan(raw_model.popart_mu).item()
        or torch.isnan(raw_model.popart_sigma).item()
    )

    # Fill-decile bias check
    decile_report = {}
    max_decile_bias_sig = 0.0
    for dec in range(10):
        lo_l = int(dec * 0.1 * area)
        hi_l = int((dec + 1) * 0.1 * area) if dec < 9 else area + 1
        m = (l_va >= lo_l) & (l_va < hi_l)
        cnt = int(m.sum())
        if cnt > 0:
            db = float(diff_va.numpy()[m].mean())
            dbs = abs(db) / max(1e-8, val_std)
            decile_report[f"{dec*10}-{(dec+1)*10}%"] = {"n": cnt, "bias": round(db, 3), "abs_bias_sigma": round(dbs, 4)}
            if cnt >= 500:
                max_decile_bias_sig = max(max_decile_bias_sig, dbs)

    # Length-bin lookup baseline on held-out episodes (measures length-predictable EV floor)
    y_tr_np = y_tr.numpy()
    y_va_np = y_va_f.numpy()
    n_len_bins = area // 10 + 1
    tr_bins = np.clip(l_tr // 10, 0, n_len_bins - 1)
    va_bins = np.clip(l_va // 10, 0, n_len_bins - 1)
    bin_means = np.full(n_len_bins, float(y_tr_np.mean()), dtype=np.float32)
    for b in range(n_len_bins):
        mb = tr_bins == b
        if mb.any():
            bin_means[b] = float(y_tr_np[mb].mean())
    len_base_pred = bin_means[va_bins]
    len_base_ev = float(1.0 - float(np.var(len_base_pred - y_va_np)) / max(1e-8, val_var))
    ev_req = max(0.60, len_base_ev - 0.02)

    passed = (
        (n_done >= 100)
        and (mc_ev >= ev_req)
        and (abs_bias_sig <= 0.10)
        and (max_decile_bias_sig <= 0.30)
        and (not has_nan)
        and (logit_max_diff == 0.0)
        and (greedy_flips == 0)
    )

    report = {
        "passed": passed,
        "n_episodes": n_done,
        "n_train_episodes": n_train_ep,
        "n_val_episodes": n_done - n_train_ep,
        "total_env_steps": total_env_steps,
        "train_states": int(len(y_tr)),
        "val_states": int(len(y_va)),
        "policy_mc_wins": int(sum(completed_wins)),
        "policy_mc_mean_score": round(float(np.mean(completed_scores)), 2),
        "popart_mu": round(float(raw_model.popart_mu.item()), 4),
        "popart_sigma": round(float(raw_model.popart_sigma.item()), 4),
        "val_return_mean": round(float(y_va_f.mean().item()), 4),
        "val_return_std": round(val_std, 4),
        "val_mc_ev": round(mc_ev, 4),
        "val_len_baseline_ev": round(len_base_ev, 4),
        "val_ev_req": round(ev_req, 4),
        "val_mean_bias": round(mean_bias, 4),
        "val_abs_bias_sigma": round(abs_bias_sig, 4),
        "val_max_decile_bias_sigma": round(max_decile_bias_sig, 4),
        "frozen_logit_max_diff": logit_max_diff,
        "frozen_greedy_flips": greedy_flips,
        "has_nan": has_nan,
        "deciles": decile_report,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[PopArt-MC GATE] passed={passed} val_mc_ev={mc_ev:.4f} (len_base={len_base_ev:.4f}, req>={ev_req:.4f}) "
        f"abs_bias={abs_bias_sig:.4f}sig (req<=0.10) max_dec_bias={max_decile_bias_sig:.4f}sig (req<=0.30) "
        f"logit_diff={logit_max_diff:.1e} ({report['elapsed_s']}s)",
        flush=True,
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n")

    if enforce_gate and not passed:
        raise RuntimeError(f"PopArt MC calibration gate FAILED: {json.dumps(report)}")
    return report
