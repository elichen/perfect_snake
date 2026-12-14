"""Standalone high-throughput PyTorch PPO trainer for Board-Attention Transformer Snake.

Implements Astra's recommended recipe:
- 400-token rotated 20x20 board with 8 pure per-cell features
- Axial 2D RoPE (or optional 2D relbias / abs2d)
- Training-only per-cell flood-fill auxiliary head (discarded at inference)
- Fast C-backed vectorized SnakeEnv with exact snake_env.py parity
- Synchronous uniform-shuffled PPO with microbatch gradient accumulation,
  BF16 trunk autocast + FP32 master weights/losses/reductions
- Linear warmup + cosine decay, plus exact Adam-preserving constant-LR continuation
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn.attention import SDPBackend, sdpa_kernel

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from transformer_snake.eval_transformer import evaluate_policy_on_seeds  # noqa: E402
from transformer_snake.fast_env import FastSnakeVecEnv  # noqa: E402
from transformer_snake.model import SnakeTransformerPolicy, TransformerConfig  # noqa: E402


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_lr(
    step: int,
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
    anneal: bool,
) -> float:
    if not anneal:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (float(step) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return base_lr * min_lr_ratio
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def _compute_flood_diagnostics(
    flood_logits: torch.Tensor,
    flood_targets: torch.Tensor,
    boards_u8: torch.Tensor,
    obs_version: int = 1,
) -> dict[str, float]:
    """Astra risk #2 detector: free-cell IoU and disconnected-free-cell recall."""
    free_mask = (boards_u8 <= 0) if obs_version >= 2 else ((boards_u8 == 0) | (boards_u8 == 3))
    pred_reach = flood_logits > 0.0
    true_reach = flood_targets > 0.5

    free_pred = pred_reach & free_mask
    free_true = true_reach & free_mask
    inter = (free_pred & free_true).sum().float()
    union = (free_pred | free_true).sum().float()
    free_iou = float((inter / union).item()) if union.item() > 0 else 1.0

    # Disconnected free cells: free AND unreachable (true_reach == False)
    disconn_true = (~true_reach) & free_mask
    disconn_cnt = disconn_true.sum().float()
    if disconn_cnt.item() > 0:
        disconn_correct = ((~pred_reach) & disconn_true).sum().float()
        disconn_recall = float((disconn_correct / disconn_cnt).item())
    else:
        disconn_recall = 1.0

    return {
        "flood_free_iou": round(free_iou, 4),
        "flood_disconn_recall": round(disconn_recall, 4),
    }


@torch.no_grad()
def _compute_tail_diagnostics(
    tail_logits: torch.Tensor,
    tail_valid: torch.Tensor,
    tail_reach: torch.Tensor,
) -> dict:
    """Compute successor-tail auxiliary metrics on a diagnostic microbatch."""
    valid = tail_valid > 0
    reach = tail_reach > 0
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return {}
    unreach_valid = valid & (~reach)
    n_unreach = int(unreach_valid.sum().item())
    neg_rate = n_unreach / float(n_valid)
    if n_unreach > 0:
        pred_unreach = tail_logits < 0.0
        unreach_rec = float((pred_unreach & unreach_valid).sum().item() / float(n_unreach))
    else:
        unreach_rec = 1.0

    # States that have BOTH a reachable valid action and an unreachable valid action
    has_reach = (valid & reach).any(dim=-1)
    has_unreach = unreach_valid.any(dim=-1)
    disagree = has_reach & has_unreach
    n_disagree = int(disagree.sum().item())
    out = {
        "tail_neg_rate": round(neg_rate, 4),
        "tail_unreach_rec": round(unreach_rec, 4),
        "tail_disagree_n": n_disagree,
    }
    if n_disagree > 0:
        tl = tail_logits[disagree]
        vr = (valid & reach)[disagree]
        vu = unreach_valid[disagree]
        max_r = tl.masked_fill(~vr, -1e9).max(dim=-1).values
        max_u = tl.masked_fill(~vu, -1e9).max(dim=-1).values
        out["tail_disagree_acc"] = round(float((max_r > max_u).float().mean().item()), 4)
    return out


def _measure_grad_norms_diagnostic(
    model: nn.Module,
    raw_model: SnakeTransformerPolicy,
    boards: torch.Tensor,
    heads: torch.Tensor,
    lens: torch.Tensor,
    actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    old_values: torch.Tensor,
    adv: torch.Tensor,
    returns: torch.Tensor,
    floods: torch.Tensor,
    clip_coef: float,
    vf_coef: float,
    vf_clip_coef: float,
    ent_coef: float,
    aux_flood_coef: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    dev_type: str,
    stall_frac: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Measure trunk gradient norms from PPO vs aux flood on one diagnostic microbatch."""
    trunk_params = [
        p for n, p in raw_model.named_parameters()
        if not n.startswith(("actor_fc", "value_fc", "flood_head", "aux_tail_head")) and p.requires_grad
    ]

    def _norm(grads) -> float:
        sq = 0.0
        for g in grads:
            if g is not None:
                sq += float(g.detach().float().pow(2).sum().item())
        return math.sqrt(sq)

    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
        logits, new_val, flood_logits, _ = model(boards, heads, lens, return_flood=True, stall_frac=stall_frac)

    logits_f = logits.float()
    new_val_f = new_val.float()
    dist = Categorical(logits=logits_f)
    new_lp = dist.log_prob(actions)
    ratio = (new_lp - old_logprobs).exp()
    pg_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
    v_clip = old_values + torch.clamp(new_val_f - old_values, -vf_clip_coef, vf_clip_coef)
    v_loss = 0.5 * torch.max((new_val_f - returns) ** 2, (v_clip - returns) ** 2).mean()
    ppo_loss = pg_loss + vf_coef * v_loss - ent_coef * dist.entropy().mean()
    aux_loss = aux_flood_coef * F.binary_cross_entropy_with_logits(flood_logits.float(), floods.float())

    g_ppo = torch.autograd.grad(ppo_loss, trunk_params, retain_graph=True, allow_unused=True)
    g_aux = torch.autograd.grad(aux_loss, trunk_params, retain_graph=False, allow_unused=True)
    return round(_norm(g_ppo), 4), round(_norm(g_aux), 4)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Board-Attention Transformer Snake via PPO")
    # Environment
    p.add_argument("--board-size", type=int, default=20)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--collision-penalty", type=float, default=-1.0)
    p.add_argument("--stall-penalty", type=float, default=-1.0)
    p.add_argument("--tail-safety-pbrs", type=float, default=0.0, help="Negative PBRS potential while tail unreachable (e.g. -0.3)")
    p.add_argument("--tail-safety-pbrs-min-fill", type=float, default=0.0, help="Min board fill fraction for tail-safety PBRS")
    p.add_argument("--curriculum-prob", type=float, default=0.30)
    p.add_argument("--curriculum-min-fill", type=float, default=0.50)
    p.add_argument("--curriculum-max-fill", type=float, default=0.85)
    p.add_argument("--flip-prob", type=float, default=0.50)
    p.add_argument(
        "--repair-lanes",
        type=int,
        default=0,
        help="Training-only dedicated lanes resetting to online-mined pre-failure states (0=off; e.g. 32 of 256)",
    )
    p.add_argument(
        "--repair-stall-lanes",
        type=int,
        default=0,
        help="Subset of --repair-lanes dedicated to terminal-confirmed stall recovery (e.g. 10 of 32 -> 12/10/10)",
    )
    p.add_argument(
        "--repair-nearmiss-lanes",
        type=int,
        default=0,
        help="Subset of free repair lanes dedicated to low-margin near-miss capture (e.g. 3 of 12)",
    )
    p.add_argument(
        "--repair-nearmiss-margin",
        type=float,
        default=0.0,
        help="Logit margin threshold max(safe)-max(fatal)<=M for near-miss free capture (0=off; e.g. 2.0)",
    )
    p.add_argument(
        "--repair-max-steps",
        type=int,
        default=128,
        help="Max steps per repair segment before artificial truncation + value bootstrap",
    )
    p.add_argument(
        "--repair-choice-mode",
        action="store_true",
        help="Decision-focused repair capture: push last-K branching (popcount>=2) predecessors for free & trap pools",
    )
    p.add_argument(
        "--repair-min-pool-size",
        type=int,
        default=0,
        help="Minimum distinct states required in a repair pool before sampling (prevents 1-state starvation poisoning, e.g. 32)",
    )
    p.add_argument(
        "--repair-late-weight",
        type=float,
        default=0.0,
        help="Mixture weight for Band 8/9 (30%/70%) trap sampling vs uniform bands (0.0=uniform, e.g. 0.5)",
    )
    # Dedicated natural opening lanes & targeted opening step penalty (training-only)
    p.add_argument("--opening-lanes", type=int, default=0, help="Dedicated natural length-3 opening lanes (default 0)")
    p.add_argument("--opening-target-score", type=int, default=10, help="Artificial cutoff score for opening lanes")
    p.add_argument("--opening-max-steps", type=int, default=256, help="Max steps per opening segment before bootstrap cutoff")
    p.add_argument(
        "--opening-step-penalty",
        type=float,
        default=0.0,
        help="Training-only per-step penalty deducted when pre-action length <= opening-max-len (e.g. 0.02)",
    )
    p.add_argument("--opening-max-len", type=int, default=4, help="Max pre-action length for opening-step-penalty (4 => score 0..1)")
    p.add_argument("--stall-pressure-after", type=int, default=120, help="Consecutive foodless steps threshold for training-only stall pressure")
    p.add_argument("--stall-pressure-penalty", type=float, default=0.0, help="Training-only per-step penalty when steps_since_food >= stall-pressure-after (e.g. 0.005)")
    p.add_argument("--opening-cycle-penalty", type=float, default=0.0, help="Training-only 4-step revisit penalty for pre-action len <= opening-max-len (e.g. 0.20)")
    p.add_argument("--opening-cycle-max-charges", type=int, default=8, help="Max 4-step revisit charges per food gap (default 8)")
    p.add_argument("--checkpoint-add-steps", type=str, default="", help="Comma-separated added-step milestones to save continuous ckpts (e.g. '524288,1048576,2490368')")
    # Counterfactual Self-Rollout Policy Improvement (CFPI, training-only)
    p.add_argument("--cfpi", action="store_true", help="Enable training-only Counterfactual Policy Improvement (obs_v2 + repair)")
    p.add_argument("--cfpi-every-updates", type=int, default=3)
    p.add_argument("--cfpi-roots", type=int, default=128)
    p.add_argument("--cfpi-horizon", type=int, default=384)
    p.add_argument("--cfpi-coef", type=float, default=0.05)
    p.add_argument("--cfpi-fatal-coef", type=float, default=0.02)
    p.add_argument("--cfpi-aux-every-opt-steps", type=int, default=4)

    # Model
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-heads", type=int, default=3)
    p.add_argument("--mlp-ratio", type=int, default=2)
    p.add_argument("--pos-enc", type=str, default="rope", choices=["rope", "relbias", "abs2d"])
    p.add_argument("--rope-base", type=float, default=100.0)
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--conv-stem", action="store_true")
    p.add_argument("--action-readout", action="store_true", help="Enable zero-init pure action-conditioned destination-token residual readout")
    p.add_argument("--obs-version", type=int, default=1, choices=[1, 2], help="1=8 legacy features, 2=11 full-observability features")
    p.add_argument("--no-aux-flood", action="store_true")
    p.add_argument("--aux-flood-coef", type=float, default=0.05)
    p.add_argument(
        "--aux-tail-coef",
        type=float,
        default=0.0,
        help="Training-only 3-logit successor-tail-reachability BCE loss weight (0=off; discarded at inference)",
    )
    p.add_argument(
        "--safe-action-coef",
        type=float,
        default=0.0,
        help="Training-only dense safe-action loss -log P(safe|s) over 1-step surviving moves incl. vacating tail (0=off)",
    )

    # PPO
    p.add_argument("--timesteps", type=int, default=150_000_000)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=8192)
    p.add_argument("--microbatch-size", type=int, default=256)
    p.add_argument(
        "--rollout-microbatch-size",
        type=int,
        default=0,
        help="Optional chunk size for rollout forward (0 = full num_envs; e.g. 64 for L4 L2 cache fit)",
    )
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--actor-lr", type=float, default=0.0, help="Optional separate LR for actor head params (0=use --lr)")
    p.add_argument("--value-lr", type=float, default=0.0, help="Optional separate LR for value head params (0=use --lr)")
    p.add_argument(
        "--new-feat-lr",
        type=float,
        default=0.0,
        help="If >0 with obs_version>=2, split input_proj into 8+3 weights and train the 3 new features at this LR",
    )
    p.add_argument("--popart", action="store_true", help="Enable PopArt output-preserving value normalization")
    p.add_argument("--popart-beta", type=float, default=0.02, help="PopArt EMA rate per rollout")
    p.add_argument("--reset-critic-optimizer", action="store_true", help="Use fresh Adam moments for value_fc1/value_fc2 on resume")
    p.add_argument(
        "--popart-mc-calibrate-episodes",
        type=int,
        default=0,
        help="If >0 with --popart, collect N completed natural episodes on frozen policy and calibrate critic on exact MC returns before PPO",
    )
    p.add_argument("--popart-mc-epochs", type=int, default=20)
    p.add_argument("--popart-mc-lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=1_000_000)
    p.add_argument("--min-lr-ratio", type=float, default=0.0)
    p.add_argument("--no-anneal-lr", action="store_true")
    p.add_argument("--gae-lambda", type=float, default=0.90)
    p.add_argument("--clip-coef", type=float, default=0.10)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--vf-clip-coef", type=float, default=1.0)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--max-grad-norm", type=float, default=0.5)

    # System / precision
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bf16", action="store_true", help="Enable BF16 autocast for trunk matmuls on CUDA (Ampere+)")
    p.add_argument("--fp16", action="store_true", help="Enable FP16 autocast + GradScaler on CUDA (e.g. T4)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on policy + PPO loss")
    p.add_argument("--compile-mode", type=str, default="default", choices=["default", "reduce-overhead"])
    p.add_argument("--sdpa-backend", type=str, default="auto", choices=["auto", "flash", "cudnn", "efficient"])
    p.add_argument("--seed", type=int, default=101)

    # Logging, eval, checkpointing, resume
    p.add_argument("--exp-name", type=str, default="tx_snake_20x20")
    p.add_argument("--out-dir", type=str, default="experiments_tx")
    p.add_argument("--log-every-updates", type=int, default=10)
    p.add_argument("--eval-every-steps", type=int, default=5_000_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-seed-start", type=int, default=100001)
    p.add_argument("--eval-batch-envs", type=int, default=20)
    p.add_argument("--save-every-steps", type=int, default=5_000_000)
    p.add_argument("--benchmark-updates", type=int, default=0, help="If >0, stop after N updates for profiling")

    # Resume / continuation
    p.add_argument("--resume-state", type=str, default=None)
    p.add_argument("--add-steps", action="store_true", help="Add --timesteps to resumed global_step")
    p.add_argument("--override-lr", action="store_true", help="Override resumed optimizer LR with --lr")
    p.add_argument("--fresh-optimizer", action="store_true", help="Ignore resumed optimizer state (fresh Adam moments)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _set_seed(args.seed)

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.float32
    amp_enabled = False
    use_scaler = False
    if dev.type == "cuda":
        if args.bf16:
            amp_dtype = torch.bfloat16
            amp_enabled = True
        elif args.fp16:
            amp_dtype = torch.float16
            amp_enabled = True
            use_scaler = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    batch_size = args.num_envs * args.horizon
    assert batch_size % args.minibatch_size == 0, f"batch_size {batch_size} must be divisible by minibatch_size {args.minibatch_size}"
    assert args.minibatch_size % args.microbatch_size == 0, (
        f"minibatch_size {args.minibatch_size} must be divisible by microbatch_size {args.microbatch_size}"
    )
    n_micro = args.minibatch_size // args.microbatch_size
    aux_active = (not args.no_aux_flood) and (args.aux_flood_coef > 0.0)
    aux_tail_active = args.aux_tail_coef > 0.0
    safe_active = args.safe_action_coef > 0.0

    run_dir = Path(args.out_dir) / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    resume_payload = None
    added_aux_tail_on_resume = False
    added_popart_on_resume = False
    upgraded_obs_v1_to_v2 = False
    split_converted_on_resume = False
    if args.resume_state:
        resume_payload = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        cfg = TransformerConfig.from_dict(resume_payload["model_config"])
        if args.obs_version >= 2 and cfg.obs_version < 2:
            cfg.obs_version = 2
            upgraded_obs_v1_to_v2 = True
        if args.new_feat_lr > 0.0:
            assert cfg.obs_version >= 2 and not cfg.conv_stem, "--new-feat-lr requires obs_version>=2 and no conv_stem"
            if not cfg.split_input_proj_v2:
                cfg.split_input_proj_v2 = True
                split_converted_on_resume = True
        if aux_tail_active and not cfg.aux_tail_reach:
            cfg.aux_tail_reach = True
            added_aux_tail_on_resume = True
        if args.popart and not cfg.popart:
            cfg.popart = True
            added_popart_on_resume = True
    else:
        if args.new_feat_lr > 0.0:
            assert args.obs_version >= 2 and not args.conv_stem, "--new-feat-lr requires obs_version>=2 and no conv_stem"
        cfg = TransformerConfig(
            board_size=args.board_size,
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio,
            pos_enc=args.pos_enc,
            rope_base=args.rope_base,
            qk_norm=args.qk_norm,
            conv_stem=args.conv_stem,
            aux_flood_fill=aux_active,
            aux_tail_reach=aux_tail_active,
            obs_version=args.obs_version,
            split_input_proj_v2=(args.new_feat_lr > 0.0),
            action_readout=args.action_readout,
            popart=args.popart,
        )

    obs_v2 = cfg.obs_version >= 2
    raw_model = SnakeTransformerPolicy(cfg).to(dev)
    if resume_payload is not None:
        sd_to_load = dict(resume_payload["model_state_dict"])
        if cfg.split_input_proj_v2 and "input_proj_v2_extra" not in sd_to_load:
            old_w = sd_to_load["input_proj.weight"]
            if old_w.shape[1] == 8:
                sd_to_load["input_proj_v2_extra"] = torch.zeros(
                    (old_w.shape[0], 3), dtype=old_w.dtype, device=old_w.device
                )
            elif old_w.shape[1] == 11:
                sd_to_load["input_proj.weight"] = old_w[:, :8].clone()
                sd_to_load["input_proj_v2_extra"] = old_w[:, 8:11].clone()
            else:
                raise AssertionError(f"Unexpected input_proj.weight shape for split v2: {old_w.shape}")
        elif upgraded_obs_v1_to_v2:
            old_w = sd_to_load["input_proj.weight"]
            assert old_w.shape[1] == 8 and raw_model.input_proj.weight.shape[1] == 11, (
                f"Unexpected input_proj shapes on v1->v2 upgrade: {old_w.shape} vs {raw_model.input_proj.weight.shape}"
            )
            new_w = torch.zeros((old_w.shape[0], 11), dtype=old_w.dtype, device=old_w.device)
            new_w[:, :8] = old_w
            sd_to_load["input_proj.weight"] = new_w
        if added_aux_tail_on_resume or added_popart_on_resume:
            incompat = raw_model.load_state_dict(sd_to_load, strict=False)
            allowed_missing = set()
            if added_aux_tail_on_resume:
                allowed_missing |= {"aux_tail_head.weight", "aux_tail_head.bias"}
            if added_popart_on_resume:
                allowed_missing |= {"popart_mu", "popart_sigma", "popart_nu"}
            assert set(incompat.missing_keys) <= allowed_missing, f"Unexpected missing keys: {incompat.missing_keys}"
            assert len(incompat.unexpected_keys) == 0, f"Unexpected keys: {incompat.unexpected_keys}"
        else:
            raw_model.load_state_dict(sd_to_load, strict=True)

    adam_kwargs = dict(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    if dev.type == "cuda":
        adam_kwargs["fused"] = True
    _ACTOR_PARAM_NAMES = {
        "actor_fc1.weight", "actor_fc1.bias", "actor_fc2.weight", "actor_fc2.bias",
        "action_emb.weight", "boundary_emb",
        "action_fc1.weight", "action_fc1.bias", "action_fc2.weight", "action_fc2.bias",
    }
    _CRITIC_PARAM_NAMES = {"value_fc1.weight", "value_fc1.bias", "value_fc2.weight", "value_fc2.bias"}
    use_multi_group = (args.actor_lr > 0.0) or (args.value_lr > 0.0) or cfg.popart
    if use_multi_group:
        trunk_named, actor_named, v2_named, critic_named = [], [], [], []
        for n, p in raw_model.named_parameters():
            if n == "input_proj_v2_extra":
                v2_named.append((n, p))
            elif n in _ACTOR_PARAM_NAMES:
                actor_named.append((n, p))
            elif n in _CRITIC_PARAM_NAMES:
                critic_named.append((n, p))
            else:
                trunk_named.append((n, p))
        trunk_lr = float(args.lr)
        actor_lr = float(args.actor_lr) if args.actor_lr > 0.0 else trunk_lr
        v2_lr = float(args.new_feat_lr) if args.new_feat_lr > 0.0 else trunk_lr
        critic_lr = float(args.value_lr) if args.value_lr > 0.0 else trunk_lr
        param_groups_spec = []
        group_base_lrs = []
        ordered_param_names = []
        for g_named, g_lr in (
            (trunk_named, trunk_lr),
            (actor_named, actor_lr),
            (v2_named, v2_lr),
            (critic_named, critic_lr),
        ):
            if g_named:
                param_groups_spec.append({"params": [p for _, p in g_named], "lr": g_lr})
                group_base_lrs.append(g_lr)
                ordered_param_names.extend([n for n, _ in g_named])
        optimizer = torch.optim.Adam(param_groups_spec, **adam_kwargs)
    elif raw_model.input_proj_v2_extra is not None:
        trunk_named = [(n, p) for n, p in raw_model.named_parameters() if n != "input_proj_v2_extra"]
        trunk_params = [p for _, p in trunk_named]
        new_feat_base_lr = float(args.new_feat_lr) if args.new_feat_lr > 0.0 else float(args.lr)
        group_base_lrs = [float(args.lr), new_feat_base_lr]
        optimizer = torch.optim.Adam(
            [
                {"params": trunk_params, "lr": group_base_lrs[0]},
                {"params": [raw_model.input_proj_v2_extra], "lr": group_base_lrs[1]},
            ],
            **adam_kwargs,
        )
        ordered_param_names = [n for n, _ in trunk_named] + ["input_proj_v2_extra"]
    else:
        group_base_lrs = [float(args.lr)]
        optimizer = torch.optim.Adam(raw_model.parameters(), lr=group_base_lrs[0], **adam_kwargs)
        ordered_param_names = [n for n, _ in raw_model.named_parameters()]

    global_step = 0
    update_idx = 0
    best_eval_win = -1.0
    best_eval_score = -1.0
    best_eval_win_steps = float("inf")

    if resume_payload is not None:
        if ("optimizer_state_dict" in resume_payload) and (not args.fresh_optimizer):
            old_opt_sd = resume_payload["optimizer_state_dict"]
            need_remap = (
                added_aux_tail_on_resume
                or upgraded_obs_v1_to_v2
                or split_converted_on_resume
                or use_multi_group
                or args.reset_critic_optimizer
                or (args.popart_mc_calibrate_episodes > 0)
            )
            if need_remap:
                # Reconstruct exact parameter-name order of the checkpoint's optimizer state.
                old_cfg = TransformerConfig.from_dict(resume_payload["model_config"])
                old_tmp = SnakeTransformerPolicy(old_cfg)
                old_all_names = [n for n, _ in old_tmp.named_parameters()]
                old_group_params = [idx for g in old_opt_sd["param_groups"] for idx in g["params"]]
                if len(old_opt_sd["param_groups"]) == 2 and "input_proj_v2_extra" in old_all_names and len(old_opt_sd["param_groups"][1]["params"]) == 1:
                    old_trainable = [n for n in old_all_names if n != "input_proj_v2_extra"] + ["input_proj_v2_extra"]
                elif len(old_opt_sd["param_groups"]) >= 3:
                    # Multi-group checkpoint saved by this trainer
                    t_n, a_n, v2_n, c_n = [], [], [], []
                    for n in old_all_names:
                        if n == "input_proj_v2_extra":
                            v2_n.append(n)
                        elif n in _ACTOR_PARAM_NAMES:
                            a_n.append(n)
                        elif n in _CRITIC_PARAM_NAMES:
                            c_n.append(n)
                        else:
                            t_n.append(n)
                    old_trainable = t_n + a_n + v2_n + c_n
                else:
                    old_trainable = list(old_all_names)
                del old_tmp
                assert len(old_trainable) == len(old_group_params), (
                    f"Adam param count mismatch on remap: {len(old_trainable)} vs {len(old_group_params)}"
                )
                reset_critic = args.reset_critic_optimizer or (args.popart_mc_calibrate_episodes > 0)
                new_name_to_idx = {name: idx for idx, name in enumerate(ordered_param_names)}
                new_shapes = {name: tuple(p.shape) for name, p in raw_model.named_parameters()}
                remapped_state = {}
                for old_idx, pname in zip(old_group_params, old_trainable):
                    if pname not in new_name_to_idx:
                        continue
                    if reset_critic and pname in _CRITIC_PARAM_NAMES:
                        continue
                    if old_idx in old_opt_sd["state"]:
                        st_copy = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in old_opt_sd["state"][old_idx].items()}
                        if pname == "input_proj.weight":
                            if cfg.split_input_proj_v2:
                                extra_st = None
                                for mkey in ("exp_avg", "exp_avg_sq"):
                                    if mkey in st_copy and torch.is_tensor(st_copy[mkey]) and st_copy[mkey].shape[1] == 11:
                                        old_m = st_copy[mkey]
                                        st_copy[mkey] = old_m[:, :8].clone()
                                        if extra_st is None:
                                            extra_st = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st_copy.items()}
                                        extra_st[mkey] = old_m[:, 8:11].clone()
                                if extra_st is not None and "input_proj_v2_extra" in new_name_to_idx:
                                    remapped_state[new_name_to_idx["input_proj_v2_extra"]] = extra_st
                            elif upgraded_obs_v1_to_v2:
                                for mkey in ("exp_avg", "exp_avg_sq"):
                                    if mkey in st_copy and torch.is_tensor(st_copy[mkey]) and st_copy[mkey].shape[1] == 8:
                                        old_m = st_copy[mkey]
                                        new_m = torch.zeros((old_m.shape[0], 11), dtype=old_m.dtype, device=old_m.device)
                                        new_m[:, :8] = old_m
                                        st_copy[mkey] = new_m
                        if "exp_avg" in st_copy and torch.is_tensor(st_copy["exp_avg"]):
                            assert tuple(st_copy["exp_avg"].shape) == new_shapes[pname], (
                                f"Adam state shape mismatch for {pname}: {tuple(st_copy['exp_avg'].shape)} vs {new_shapes[pname]}"
                            )
                        remapped_state[new_name_to_idx[pname]] = st_copy
                base_group_tmpl = dict(old_opt_sd["param_groups"][0])
                new_groups = []
                offset = 0
                for g_spec, g_lr in zip(optimizer.param_groups, group_base_lrs):
                    n_g = len(g_spec["params"])
                    g_new = dict(base_group_tmpl)
                    g_new["params"] = list(range(offset, offset + n_g))
                    g_new["lr"] = float(g_lr)
                    new_groups.append(g_new)
                    offset += n_g
                optimizer.load_state_dict({"state": remapped_state, "param_groups": new_groups})
            else:
                optimizer.load_state_dict(old_opt_sd)
            if dev.type == "cuda":
                for g in optimizer.param_groups:
                    g["fused"] = True
                for st in optimizer.state.values():
                    if "step" in st and torch.is_tensor(st["step"]):
                        st["step"] = st["step"].to(dev)
            else:
                for g in optimizer.param_groups:
                    g["fused"] = False
        global_step = int(resume_payload.get("global_step", 0))
        update_idx = int(resume_payload.get("update_idx", 0))
        best_eval_win = float(resume_payload.get("best_eval_win", -1.0))
        best_eval_score = float(resume_payload.get("best_eval_score", -1.0))
        best_eval_win_steps = float(resume_payload.get("best_eval_win_steps", float("inf")))
        if args.override_lr:
            for g, g_lr in zip(optimizer.param_groups, group_base_lrs):
                g["lr"] = float(g_lr)

    total_timesteps = (global_step + args.timesteps) if (resume_payload is not None and args.add_steps) else args.timesteps

    sdpa_map = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
    }
    def _sdpa_ctx():
        if dev.type == "cuda" and args.sdpa_backend in sdpa_map:
            return sdpa_kernel(sdpa_map[args.sdpa_backend])
        return nullcontext()

    def _compute_microbatch_loss(b_b, b_h, b_l, b_sf, b_a, b_olp, b_ov, b_ret, b_adv, b_fl, b_sm, b_tv, b_tr):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            if aux_tail_active:
                logits, new_val, flood_logits, _, tail_logits = raw_model(
                    b_b, b_h, b_l, return_flood=aux_active, return_tail=True, stall_frac=b_sf
                )
            elif aux_active:
                logits, new_val, flood_logits, _ = raw_model(b_b, b_h, b_l, return_flood=True, stall_frac=b_sf)
                tail_logits = None
            else:
                logits, new_val = raw_model(b_b, b_h, b_l, return_flood=False, stall_frac=b_sf)
                flood_logits = None
                tail_logits = None

        logits_f = logits.float()
        new_val_f = new_val.float()
        log_probs = F.log_softmax(logits_f, dim=-1)
        probs = log_probs.exp()
        new_lp = log_probs.gather(-1, b_a.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()

        logratio = new_lp - b_olp
        ratio = logratio.exp()

        pg1 = -b_adv * ratio
        pg2 = -b_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
        pg_loss = torch.max(pg1, pg2).mean()

        if cfg.popart:
            mu = raw_model.popart_mu.float()
            sigma = raw_model.popart_sigma.float()
            pred_z = (new_val_f - mu) / sigma
            ret_z = (b_ret - mu) / sigma
            old_z = (b_ov - mu) / sigma
            v_unclipped = (pred_z - ret_z) ** 2
            v_clipped_z = old_z + torch.clamp(pred_z - old_z, -args.vf_clip_coef, args.vf_clip_coef)
            v_loss = 0.5 * torch.max(v_unclipped, (v_clipped_z - ret_z) ** 2).mean()
        else:
            v_unclipped = (new_val_f - b_ret) ** 2
            v_clipped = b_ov + torch.clamp(new_val_f - b_ov, -args.vf_clip_coef, args.vf_clip_coef)
            v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - b_ret) ** 2).mean()

        loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy
        if aux_active:
            aux_loss = F.binary_cross_entropy_with_logits(flood_logits.float(), b_fl.float())
            loss = loss + args.aux_flood_coef * aux_loss
        else:
            aux_loss = torch.zeros((), device=logits_f.device, dtype=torch.float32)

        if aux_tail_active:
            tv_f = b_tv.float()
            raw_bce = F.binary_cross_entropy_with_logits(tail_logits.float(), b_tr.float(), reduction="none")
            denom = tv_f.sum()
            tail_loss = torch.where(denom > 0.0, (raw_bce * tv_f).sum() / denom.clamp_min(1.0), torch.zeros_like(denom))
            loss = loss + args.aux_tail_coef * tail_loss
        else:
            tail_loss = torch.zeros((), device=logits_f.device, dtype=torch.float32)

        if safe_active:
            has_safe = (b_sm.sum(dim=-1) > 0).float()
            safe_logits = logits_f.masked_fill(b_sm == 0, -1e9)
            log_p_safe = torch.logsumexp(safe_logits, dim=-1) - torch.logsumexp(logits_f, dim=-1)
            safe_loss = -(log_p_safe * has_safe).sum() / has_safe.sum().clamp_min(1.0)
            loss = loss + args.safe_action_coef * safe_loss
        else:
            safe_loss = torch.zeros((), device=logits_f.device, dtype=torch.float32)

        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
        return (
            loss,
            pg_loss.detach(),
            v_loss.detach(),
            entropy.detach(),
            aux_loss.detach(),
            tail_loss.detach(),
            safe_loss.detach(),
            approx_kl.detach(),
            clipfrac.detach(),
            (flood_logits.detach() if aux_active else None),
            (tail_logits.detach() if aux_tail_active else None),
        )

    if cfg.popart and args.popart_mc_calibrate_episodes > 0:
        from transformer_snake.popart_calibrate import run_popart_mc_calibration

        run_popart_mc_calibration(
            raw_model,
            device=dev,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            gamma=args.gamma,
            alpha=args.alpha,
            collision_penalty=args.collision_penalty,
            stall_penalty=args.stall_penalty,
            flip_prob=args.flip_prob,
            n_episodes=args.popart_mc_calibrate_episodes,
            num_envs=min(128, args.num_envs),
            stride=4,
            epochs=args.popart_mc_epochs,
            lr=args.popart_mc_lr,
            minibatch_size=min(2048, args.minibatch_size),
            seed=args.seed + 70001,
            out_json=run_dir / "popart_calibration.json",
            enforce_gate=True,
        )
        _atomic_torch_save(
            {
                "model_config": cfg.to_dict(),
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "update_idx": update_idx,
                "best_eval_win": best_eval_win,
                "best_eval_score": best_eval_score,
                "best_eval_win_steps": best_eval_win_steps,
                "args": vars(args),
            },
            run_dir / "calibrated_resume.pt",
        )

    rollout_model: nn.Module = raw_model
    train_loss_fn = _compute_microbatch_loss
    if args.compile:
        rollout_model = torch.compile(raw_model, mode=args.compile_mode)
        train_loss_fn = torch.compile(_compute_microbatch_loss, mode=args.compile_mode)

    # Save run config
    run_meta = {
        "args": vars(args),
        "model_config": cfg.to_dict(),
        "actor_params": raw_model.count_actor_params(),
        "total_params": raw_model.count_total_params(),
        "device": str(dev),
        "amp_dtype": str(amp_dtype) if amp_enabled else "float32",
        "sdpa_backend": args.sdpa_backend,
        "adam_fused": bool(optimizer.param_groups[0].get("fused", False)),
        "resumed_from": args.resume_state,
        "start_global_step": global_step,
        "target_timesteps": total_timesteps,
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")

    print(
        f"[init] exp={args.exp_name} device={dev} amp={amp_dtype if amp_enabled else 'fp32'} "
        f"compile={args.compile}({args.compile_mode}) sdpa={args.sdpa_backend} fused_adam={run_meta['adam_fused']} "
        f"pos_enc={cfg.pos_enc} arch={cfg.n_layers}x{cfg.d_model}x{cfg.n_heads} "
        f"ep={args.update_epochs} mb={args.minibatch_size} micro={args.microbatch_size} "
        f"actor_params={raw_model.count_actor_params():,} total_params={raw_model.count_total_params():,} "
        f"start_step={global_step:,} target={total_timesteps:,} live_lr={optimizer.param_groups[0]['lr']:.2e}",
        flush=True,
    )

    env = FastSnakeVecEnv(
        num_envs=args.num_envs,
        board_size=cfg.board_size,
        gamma=args.gamma,
        alpha=args.alpha,
        collision_penalty=args.collision_penalty,
        stall_penalty=args.stall_penalty,
        curriculum_prob=args.curriculum_prob,
        curriculum_min_fill=args.curriculum_min_fill,
        curriculum_max_fill=args.curriculum_max_fill,
        flip_prob=args.flip_prob,
        auto_reset=True,
        compute_flood=aux_active,
        tail_safety_pbrs=args.tail_safety_pbrs,
        tail_safety_pbrs_min_fill=args.tail_safety_pbrs_min_fill,
        repair_lanes=args.repair_lanes,
        repair_stall_lanes=args.repair_stall_lanes,
        repair_nearmiss_lanes=args.repair_nearmiss_lanes,
        repair_nearmiss_margin=args.repair_nearmiss_margin,
        repair_max_steps=args.repair_max_steps,
        repair_choice_mode=args.repair_choice_mode,
        repair_min_pool_size=args.repair_min_pool_size,
        repair_late_weight=args.repair_late_weight,
        opening_lanes=args.opening_lanes,
        opening_target_score=args.opening_target_score,
        opening_max_steps=args.opening_max_steps,
        seed=args.seed,
    )
    repair_active = (args.repair_lanes > 0) or (args.opening_lanes > 0)
    num_normal_envs = args.num_envs - args.repair_lanes - args.opening_lanes

    area = cfg.board_size * cfg.board_size
    T, E = args.horizon, args.num_envs
    rollout_mb = args.rollout_microbatch_size if args.rollout_microbatch_size > 0 else E
    assert E % rollout_mb == 0, f"num_envs ({E}) must be divisible by rollout_microbatch_size ({rollout_mb})"
    rollout_logits_buf = torch.empty((E, 3), dtype=torch.float32, device=dev)
    rollout_values_buf = torch.empty((E,), dtype=torch.float32, device=dev)

    def _rollout_forward(b_in: torch.Tensor, h_in: torch.Tensor, l_in: torch.Tensor, sf_in: torch.Tensor | None = None):
        if rollout_mb == E:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                lo, val = rollout_model(b_in, h_in, l_in, return_flood=False, stall_frac=sf_in)
            return lo.float(), val.float()
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            for s in range(0, E, rollout_mb):
                e = s + rollout_mb
                sf_s = sf_in[s:e] if sf_in is not None else None
                lo_s, val_s = rollout_model(b_in[s:e], h_in[s:e], l_in[s:e], return_flood=False, stall_frac=sf_s)
                rollout_logits_buf[s:e].copy_(lo_s)
                rollout_values_buf[s:e].copy_(val_s)
        return rollout_logits_buf, rollout_values_buf

    # Compact rollout buffers directly on device (~52 MB for v1, ~77 MB for v2 int16)
    buf_boards = torch.zeros((T, E, area), dtype=torch.int16 if obs_v2 else torch.uint8, device=dev)
    buf_heads = torch.zeros((T, E), dtype=torch.int64, device=dev)
    buf_lens = torch.zeros((T, E), dtype=torch.int16, device=dev)
    buf_stall = torch.zeros((T, E), dtype=torch.float32, device=dev) if obs_v2 else None
    buf_floods = torch.zeros((T, E, area), dtype=torch.uint8, device=dev) if aux_active else None
    buf_safe = torch.zeros((T, E, 3), dtype=torch.uint8, device=dev) if safe_active else None
    buf_tail_valid = torch.zeros((T, E, 3), dtype=torch.uint8, device=dev) if aux_tail_active else None
    buf_tail_reach = torch.zeros((T, E, 3), dtype=torch.uint8, device=dev) if aux_tail_active else None
    buf_actions = torch.zeros((T, E), dtype=torch.int64, device=dev)
    buf_logprobs = torch.zeros((T, E), dtype=torch.float32, device=dev)
    buf_values = torch.zeros((T, E), dtype=torch.float32, device=dev)
    buf_rewards = torch.zeros((T, E), dtype=torch.float32, device=dev)
    buf_dones = torch.zeros((T, E), dtype=torch.float32, device=dev)
    buf_truncs = torch.zeros((T, E), dtype=torch.float32, device=dev) if repair_active else None
    buf_trunc_vals = torch.zeros((T, E), dtype=torch.float32, device=dev) if repair_active else None
    prev_repair_stats = env.get_repair_stats() if args.repair_lanes > 0 else None
    prev_trap_band_draws = [0] * 10
    prev_opening_stats = env.get_opening_stats() if args.opening_lanes > 0 else None
    cfpi_mgr = None
    if args.cfpi:
        assert obs_v2 and repair_active, "--cfpi requires --obs-version 2 and --repair-lanes > 0"
        from transformer_snake.cfpi import CFPIManager, compute_cfpi_loss
        env.enable_cfpi_capture(cap=4096)
        cfpi_mgr = CFPIManager(
            board_size=cfg.board_size,
            max_roots_per_batch=args.cfpi_roots,
            rollout_horizon=args.cfpi_horizon,
            rollout_chunk_size=(args.rollout_microbatch_size if args.rollout_microbatch_size > 0 else 64),
            seed=args.seed,
        )
    opt_step_counter = 0

    boards_np, head_np, len_np, flood_np = env.reset()
    if obs_v2:
        b_v2_np, sf_np = env.get_obs_v2()
        obs_boards = torch.from_numpy(b_v2_np).to(dev)
        obs_stall = torch.from_numpy(sf_np).to(dev)
    else:
        obs_boards = torch.from_numpy(boards_np).to(dev)
        obs_stall = None
    obs_heads = torch.from_numpy(head_np.astype(np.int64)).to(dev)
    obs_lens = torch.from_numpy(len_np).to(dev)
    obs_floods = torch.from_numpy(flood_np).to(dev) if aux_active else None
    obs_safe = torch.from_numpy(env.get_safe_actions()).to(dev) if safe_active else None
    if aux_tail_active:
        tv_np, tr_np = env.get_successor_tail_reachable()
        obs_tail_valid = torch.from_numpy(tv_np).to(dev)
        obs_tail_reach = torch.from_numpy(tr_np).to(dev)
    else:
        obs_tail_valid = None
        obs_tail_reach = None

    # Rolling episode trackers (separate natural vs curriculum!)
    nat_scores: deque[int] = deque(maxlen=500)
    nat_steps: deque[int] = deque(maxlen=500)
    nat_wins: deque[int] = deque(maxlen=500)
    nat_reasons: deque[int] = deque(maxlen=500)
    curr_scores: deque[int] = deque(maxlen=500)
    curr_wins: deque[int] = deque(maxlen=500)
    best_nat_score_seen = 0

    next_eval_step = ((global_step // args.eval_every_steps) + 1) * args.eval_every_steps if args.eval_every_steps > 0 else 10**18
    next_save_step = ((global_step // args.save_every_steps) + 1) * args.save_every_steps if args.save_every_steps > 0 else 10**18
    start_global_step = global_step
    ckpt_milestones = sorted(
        int(x.strip()) for x in args.checkpoint_add_steps.split(",") if x.strip()
    ) if args.checkpoint_add_steps.strip() else []
    ckpt_milestone_idx = 0

    cyc_active = args.opening_cycle_penalty > 0.0
    cyc_hist = np.full((E, 4), -1, dtype=np.int32)
    cyc_valid = np.zeros((E,), dtype=np.int32)
    cyc_charges = np.zeros((E,), dtype=np.int32)
    cur_raw_heads = env.get_raw_heads() if cyc_active else None
    cur_lens_np = len_np.copy()
    buf_cyc_raw = np.zeros((T, E), dtype=np.bool_)
    buf_cyc_chg = np.zeros((T, E), dtype=np.bool_)

    eval_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes))
    t_train_start = time.time()
    bench_count = 0

    def _save_resume(path: Path) -> None:
        payload = {
            "model_config": cfg.to_dict(),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "update_idx": update_idx,
            "best_eval_win": best_eval_win,
            "best_eval_score": best_eval_score,
            "best_eval_win_steps": best_eval_win_steps,
            "args": vars(args),
        }
        _atomic_torch_save(payload, path)

    def _save_actor_only(path: Path) -> None:
        payload = {
            "model_config": cfg.to_dict(),
            "model_state_dict": raw_model.state_dict(),
            "global_step": global_step,
            "update_idx": update_idx,
        }
        _atomic_torch_save(payload, path)

    while global_step < total_timesteps:
        update_idx += 1
        bench_count += 1

        # Update LR before step (use post-step count so update 1 isn't 0.0 LR; supports per-group differential LR)
        for g, g_base_lr in zip(optimizer.param_groups, group_base_lrs):
            g["lr"] = _compute_lr(
                step=global_step + batch_size,
                base_lr=g_base_lr,
                warmup_steps=args.warmup_steps,
                total_steps=total_timesteps,
                min_lr_ratio=args.min_lr_ratio,
                anneal=not args.no_anneal_lr,
            )
        live_lr = float(optimizer.param_groups[0]["lr"])
        live_new_feat_lr = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else None

        # ==================== 1. Rollout collection ====================
        t_col0 = time.perf_counter()
        raw_model.eval()
        with torch.no_grad(), _sdpa_ctx():
            for t in range(T):
                buf_boards[t].copy_(obs_boards)
                buf_heads[t].copy_(obs_heads)
                buf_lens[t].copy_(obs_lens)
                if obs_v2:
                    buf_stall[t].copy_(obs_stall)
                if aux_active:
                    buf_floods[t].copy_(obs_floods)
                if safe_active:
                    buf_safe[t].copy_(obs_safe)
                if aux_tail_active:
                    buf_tail_valid[t].copy_(obs_tail_valid)
                    buf_tail_reach[t].copy_(obs_tail_reach)

                logits, values = _rollout_forward(obs_boards, obs_heads, obs_lens, obs_stall)

                dist = Categorical(logits=logits, validate_args=False)
                actions = dist.sample()
                logprobs = dist.log_prob(actions)

                buf_actions[t].copy_(actions)
                buf_logprobs[t].copy_(logprobs)
                buf_values[t].copy_(values)

                act_np = actions.cpu().numpy().astype(np.int32)
                if repair_active:
                    if args.repair_nearmiss_margin > 0.0 or args.cfpi:
                        logits_np = logits.cpu().numpy().astype(np.float32)
                        greedy_np = np.argmax(logits_np, axis=-1).astype(np.int32)
                    else:
                        logits_np = None
                        greedy_np = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int32)
                    (
                        boards_np,
                        head_np,
                        len_np,
                        flood_np,
                        rew_np,
                        done_np,
                        trunc_np,
                        reason_np,
                        ep_score_np,
                        ep_steps_np,
                        ep_curr_np,
                        _ep_len_np,
                        trunc_boards_np,
                        trunc_heads_np,
                        trunc_lens_np,
                    ) = env.step_repair(act_np, greedy_np, logits_np)
                    buf_truncs[t].copy_(torch.from_numpy(trunc_np.astype(np.float32)), non_blocking=True)
                    if trunc_np.any():
                        t_ids = np.flatnonzero(trunc_np)
                        if obs_v2:
                            tb = torch.from_numpy(env.trunc_boards_v2[t_ids]).to(dev)
                            tsf = torch.from_numpy(env.trunc_stall_frac[t_ids]).to(dev)
                        else:
                            tb = torch.from_numpy(trunc_boards_np[t_ids]).to(dev)
                            tsf = None
                        th = torch.from_numpy(trunc_heads_np[t_ids].astype(np.int64)).to(dev)
                        tl = torch.from_numpy(trunc_lens_np[t_ids]).to(dev)
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                            _, t_val = raw_model(tb, th, tl, return_flood=False, stall_frac=tsf)
                        buf_trunc_vals[t].zero_()
                        buf_trunc_vals[t, torch.from_numpy(t_ids).to(dev)] = t_val.float()
                    else:
                        buf_trunc_vals[t].zero_()
                else:
                    (
                        boards_np,
                        head_np,
                        len_np,
                        flood_np,
                        rew_np,
                        done_np,
                        reason_np,
                        ep_score_np,
                        ep_steps_np,
                        ep_curr_np,
                        _ep_len_np,
                    ) = env.step(act_np)

                if cyc_active:
                    post_raw_heads = env.get_raw_heads()
                    pre_len_np = cur_lens_np
                    tr_mask = trunc_np.astype(np.bool_) if repair_active else np.zeros((E,), dtype=np.bool_)
                    dn_mask = done_np.astype(np.bool_)
                    ate_mask = (~dn_mask) & (~tr_mask) & (len_np > pre_len_np)
                    cyc_hist[:, 1:] = cyc_hist[:, :3]
                    cyc_hist[:, 0] = cur_raw_heads
                    cyc_valid = np.minimum(cyc_valid + 1, 4)
                    elig = (pre_len_np <= args.opening_max_len) & (cyc_valid >= 4) & (~ate_mask) & (~dn_mask) & (~tr_mask)
                    revisit = elig & (post_raw_heads == cyc_hist[:, 3])
                    charge = revisit & (cyc_charges < args.opening_cycle_max_charges)
                    if charge.any():
                        rew_np = rew_np.copy()
                        rew_np[charge] -= args.opening_cycle_penalty
                        cyc_charges[charge] += 1
                    buf_cyc_raw[t] = revisit
                    buf_cyc_chg[t] = charge
                    reset_m = ate_mask | dn_mask | tr_mask
                    if reset_m.any():
                        cyc_valid[reset_m] = 0
                        cyc_charges[reset_m] = 0
                        cyc_hist[reset_m] = -1
                    cur_raw_heads = post_raw_heads
                cur_lens_np = len_np.copy()

                buf_rewards[t].copy_(torch.from_numpy(rew_np), non_blocking=True)
                buf_dones[t].copy_(torch.from_numpy(done_np.astype(np.float32)), non_blocking=True)

                if obs_v2:
                    b_v2_np, sf_np = env.get_obs_v2()
                    obs_boards.copy_(torch.from_numpy(b_v2_np), non_blocking=True)
                    obs_stall.copy_(torch.from_numpy(sf_np), non_blocking=True)
                else:
                    obs_boards.copy_(torch.from_numpy(boards_np), non_blocking=True)
                obs_heads.copy_(torch.from_numpy(head_np.astype(np.int64)), non_blocking=True)
                obs_lens.copy_(torch.from_numpy(len_np), non_blocking=True)
                if aux_active:
                    obs_floods.copy_(torch.from_numpy(flood_np), non_blocking=True)
                if safe_active:
                    obs_safe.copy_(torch.from_numpy(env.get_safe_actions()), non_blocking=True)
                if aux_tail_active:
                    tv_np, tr_np = env.get_successor_tail_reachable()
                    obs_tail_valid.copy_(torch.from_numpy(tv_np), non_blocking=True)
                    obs_tail_reach.copy_(torch.from_numpy(tr_np), non_blocking=True)

                # Record completed episodes (exclude dedicated repair lanes from natural-win telemetry)
                if done_np.any():
                    done_ids = np.flatnonzero(done_np)
                    for ei in done_ids:
                        if repair_active and int(ei) >= num_normal_envs:
                            continue
                        sc = int(ep_score_np[ei])
                        st = int(ep_steps_np[ei])
                        rs = int(reason_np[ei])
                        is_win = 1 if rs == 4 else 0
                        if ep_curr_np[ei]:
                            curr_scores.append(sc)
                            curr_wins.append(is_win)
                        else:
                            nat_scores.append(sc)
                            nat_steps.append(st)
                            nat_wins.append(is_win)
                            nat_reasons.append(rs)
                            if sc > best_nat_score_seen:
                                best_nat_score_seen = sc

            # Bootstrap final value
            _, next_value = _rollout_forward(obs_boards, obs_heads, obs_lens, obs_stall)
            next_value = next_value.clone()

            # Optional training-only targeted opening step penalty (pre-action length <= opening_max_len)
            if args.opening_step_penalty != 0.0:
                buf_rewards.sub_(args.opening_step_penalty * (buf_lens <= args.opening_max_len).float())

            # Optional training-only conditional progress pressure after K consecutive foodless steps
            press_diag = {}
            if args.stall_pressure_penalty > 0.0:
                assert buf_stall is not None, "--stall-pressure-penalty requires obs_version=2"
                stall_limit = (80.0 + 4.0 * buf_lens.float()).clamp_min(2.0 * float(area))
                steps_since_food = torch.round(buf_stall * (stall_limit + 1.0))
                pressure_active = steps_since_food >= float(args.stall_pressure_after)
                buf_rewards.sub_(args.stall_pressure_penalty * pressure_active.float())
                press_diag = {
                    "press_frac": round(float(pressure_active.float().mean().item()), 5),
                    "press_open": round(float((pressure_active & (buf_lens <= 4)).float().mean().item()), 5),
                    "press_mid": round(float((pressure_active & (buf_lens >= 200) & (buf_lens < 320)).float().mean().item()), 5),
                    "press_late": round(float((pressure_active & (buf_lens >= 320)).float().mean().item()), 5),
                    "press_late250": round(float((pressure_active & (buf_lens >= 253)).float().mean().item()), 5),
                    "gap_ge256": round(float((steps_since_food >= 256.0).float().mean().item()), 5),
                }

            # GAE in FP32 (with exact truncation bootstrap + GAE cut across repair/opening resets)
            advantages = torch.zeros_like(buf_rewards)
            last_gae = torch.zeros((E,), dtype=torch.float32, device=dev)
            for t in reversed(range(T)):
                next_nonterm = 1.0 - buf_dones[t]
                next_val = next_value if t == T - 1 else buf_values[t + 1]
                if repair_active:
                    tr_t = buf_truncs[t]
                    next_val = torch.where(tr_t > 0.5, buf_trunc_vals[t], next_val)
                    gae_cont = next_nonterm * (1.0 - tr_t)
                else:
                    gae_cont = next_nonterm
                delta = buf_rewards[t] + args.gamma * next_val * next_nonterm - buf_values[t]
                last_gae = delta + args.gamma * args.gae_lambda * gae_cont * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_values

            cyc_diag = {}
            if cyc_active:
                open_mask_t = buf_lens <= args.opening_max_len
                open_n = int(open_mask_t.sum().item())
                raw_n = int(buf_cyc_raw.sum())
                chg_n = int(buf_cyc_chg.sum())
                cyc_diag = {
                    "open_eligible_steps": open_n,
                    "cycle4_open_raw": raw_n,
                    "cycle4_open_charged": chg_n,
                    "cycle4_open_frac": round(raw_n / max(1, open_n), 5),
                    "cycle4_open_cap_hits": raw_n - chg_n,
                    "cycle4_penalty_mean": round((chg_n * args.opening_cycle_penalty) / max(1, open_n), 5),
                    "global_adv_std_raw": round(float(advantages.std().item()), 4),
                    "open_adv_std_raw": round(float(advantages[open_mask_t].std().item()), 4) if open_n > 1 else 0.0,
                }
                if chg_n > 0:
                    chg_t = torch.from_numpy(buf_cyc_chg).to(dev)
                    c_adv = advantages[chg_t]
                    cyc_diag["cycle4_adv_mean"] = round(float(c_adv.mean().item()), 4)
                    cyc_diag["cycle4_adv_std"] = round(float(c_adv.std().item()), 4) if chg_n > 1 else 0.0
                else:
                    cyc_diag["cycle4_adv_mean"] = 0.0
                    cyc_diag["cycle4_adv_std"] = 0.0

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_col = time.perf_counter() - t_col0

        # ==================== 1b. Training-Only CFPI Capture & Counterfactual Rollout ====================
        t_cfpi = 0.0
        if cfpi_mgr is not None:
            t_cf0 = time.perf_counter()
            c_st, c_kd, c_sm, c_in = env.drain_cfpi_captures()
            if len(c_kd) > 0:
                cfpi_mgr.ingest_captures(c_st, c_kd, c_sm, c_in, update_idx)
            if (update_idx % args.cfpi_every_updates == 0):
                raw_model.eval()
                with _sdpa_ctx():
                    cfpi_mgr.run_counterfactual_batch(
                        rollout_model, update_idx, dev, amp_enabled, amp_dtype
                    )
                if dev.type == "cuda":
                    torch.cuda.synchronize()
            t_cfpi = time.perf_counter() - t_cf0

        # ==================== 2. PPO + Aux Update ====================
        t_upd0 = time.perf_counter()
        raw_model.train()

        flat_boards = buf_boards.reshape(batch_size, area)
        flat_heads = buf_heads.reshape(batch_size)
        flat_lens = buf_lens.reshape(batch_size)
        flat_stall = buf_stall.reshape(batch_size) if obs_v2 else None
        flat_floods = buf_floods.reshape(batch_size, area) if aux_active else None
        flat_safe = buf_safe.reshape(batch_size, 3) if safe_active else None
        flat_tail_valid = buf_tail_valid.reshape(batch_size, 3) if aux_tail_active else None
        flat_tail_reach = buf_tail_reach.reshape(batch_size, 3) if aux_tail_active else None
        flat_actions = buf_actions.reshape(batch_size)
        flat_logprobs = buf_logprobs.reshape(batch_size)
        flat_values = buf_values.reshape(batch_size)
        flat_returns = returns.reshape(batch_size)
        flat_adv = advantages.reshape(batch_size)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        # Explained variance before update (stay on device until do_log)
        y_var = torch.var(flat_returns)
        ev_tensor = 1.0 - torch.var(flat_returns - flat_values) / (y_var + 1e-8)

        popart_mu_val, popart_sigma_val = None, None
        if cfg.popart:
            popart_mu_val, popart_sigma_val = raw_model.update_popart(flat_returns, beta=args.popart_beta)

        do_log = (
            (update_idx % args.log_every_updates == 0)
            or (update_idx == 1)
            or (args.benchmark_updates > 0 and bench_count >= args.benchmark_updates)
        )

        # On-device detached metric accumulators (ZERO host .item() syncs inside accumulation!)
        n_mb_per_ep = batch_size // args.minibatch_size
        n_total_micro = args.update_epochs * n_mb_per_ep * n_micro
        n_total_steps = args.update_epochs * n_mb_per_ep
        pg_sum = torch.zeros((), device=dev, dtype=torch.float32)
        v_sum = torch.zeros((), device=dev, dtype=torch.float32)
        ent_sum = torch.zeros((), device=dev, dtype=torch.float32)
        aux_sum = torch.zeros((), device=dev, dtype=torch.float32)
        tail_sum = torch.zeros((), device=dev, dtype=torch.float32)
        safe_sum = torch.zeros((), device=dev, dtype=torch.float32)
        kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
        cf_sum = torch.zeros((), device=dev, dtype=torch.float32)
        gn_sum = torch.zeros((), device=dev, dtype=torch.float32)
        ep_kl_sums = torch.zeros((args.update_epochs,), device=dev, dtype=torch.float32)
        ep_cf_sums = torch.zeros((args.update_epochs,), device=dev, dtype=torch.float32)
        diag_flood_logits = None
        diag_flood_targets = None
        diag_boards = None
        diag_tail_logits = None
        diag_tail_valid = None
        diag_tail_reach = None
        inv_n_micro = 1.0 / float(n_micro)
        cf_loss_sum = 0.0
        cf_fatal_sum = 0.0
        cf_acc_sum = 0.0
        cf_aux_steps = 0
        cf_aux_gn = 0.0
        cf_gn_measured = False

        with _sdpa_ctx():
            for ep in range(args.update_epochs):
                perm = torch.randperm(batch_size, device=dev)
                ep_kl = torch.zeros((), device=dev, dtype=torch.float32)
                ep_cf = torch.zeros((), device=dev, dtype=torch.float32)
                for start in range(0, batch_size, args.minibatch_size):
                    mb_idx = perm[start:start + args.minibatch_size]
                    mb_b = flat_boards[mb_idx]
                    mb_h = flat_heads[mb_idx]
                    mb_l = flat_lens[mb_idx]
                    mb_sf = flat_stall[mb_idx] if obs_v2 else None
                    mb_a = flat_actions[mb_idx]
                    mb_olp = flat_logprobs[mb_idx]
                    mb_ov = flat_values[mb_idx]
                    mb_ret = flat_returns[mb_idx]
                    mb_adv = flat_adv[mb_idx]
                    mb_fl = flat_floods[mb_idx] if aux_active else None
                    mb_sm = flat_safe[mb_idx] if safe_active else None
                    mb_tv = flat_tail_valid[mb_idx] if aux_tail_active else None
                    mb_tr = flat_tail_reach[mb_idx] if aux_tail_active else None
                    optimizer.zero_grad(set_to_none=True)

                    for m_start in range(0, args.minibatch_size, args.microbatch_size):
                        m_end = m_start + args.microbatch_size
                        b_b = mb_b[m_start:m_end]
                        b_h = mb_h[m_start:m_end]
                        b_l = mb_l[m_start:m_end]
                        b_sf = mb_sf[m_start:m_end] if obs_v2 else None
                        b_a = mb_a[m_start:m_end]
                        b_olp = mb_olp[m_start:m_end]
                        b_ov = mb_ov[m_start:m_end]
                        b_ret = mb_ret[m_start:m_end]
                        b_adv = mb_adv[m_start:m_end]
                        b_fl = mb_fl[m_start:m_end] if aux_active else None
                        b_sm = mb_sm[m_start:m_end] if safe_active else None
                        b_tv = mb_tv[m_start:m_end] if aux_tail_active else None
                        b_tr = mb_tr[m_start:m_end] if aux_tail_active else None

                        loss, pg_d, v_d, ent_d, aux_d, tail_d, safe_d, kl_d, cf_d, fl_det, tl_det = train_loss_fn(
                            b_b, b_h, b_l, b_sf, b_a, b_olp, b_ov, b_ret, b_adv, b_fl, b_sm, b_tv, b_tr
                        )
                        scaler.scale(loss * inv_n_micro).backward()

                        if do_log:
                            pg_sum += pg_d
                            v_sum += v_d
                            ent_sum += ent_d
                            aux_sum += aux_d
                            tail_sum += tail_d
                            safe_sum += safe_d
                            kl_sum += kl_d
                            cf_sum += cf_d
                            ep_kl += kl_d
                            ep_cf += cf_d
                            if aux_active and ep == args.update_epochs - 1 and start == 0 and m_start == 0:
                                diag_flood_logits = fl_det
                                diag_flood_targets = b_fl
                                diag_boards = b_b
                            if aux_tail_active and ep == args.update_epochs - 1 and start == 0 and m_start == 0:
                                diag_tail_logits = tl_det
                                diag_tail_valid = b_tv
                                diag_tail_reach = b_tr

                    opt_step_counter += 1
                    if cfpi_mgr is not None and (opt_step_counter % args.cfpi_aux_every_opt_steps == 0):
                        cf_batch = cfpi_mgr.sample_aux_microbatch(update_idx, dev)
                        if cf_batch is not None:
                            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                                cf_logits, _ = raw_model(
                                    cf_batch["boards"],
                                    cf_batch["heads"],
                                    cf_batch["lens"],
                                    return_flood=False,
                                    stall_frac=cf_batch["sf"],
                                )
                            cf_tot, l_cf_d, l_fat_d, cf_acc_val, n_cf_ex, n_fat_act = compute_cfpi_loss(
                                cf_logits.float(), cf_batch, args.cfpi_coef, args.cfpi_fatal_coef
                            )
                            if n_cf_ex > 0 or n_fat_act > 0:
                                if do_log and not cf_gn_measured:
                                    req_params = [p for p in raw_model.parameters() if p.requires_grad]
                                    cf_grads = torch.autograd.grad(
                                        scaler.scale(cf_tot), req_params, allow_unused=True
                                    )
                                    gn_sq = 0.0
                                    inv_sc = 1.0 / max(float(scaler.get_scale()), 1e-12) if use_scaler else 1.0
                                    for p_ref, g_ref in zip(req_params, cf_grads):
                                        if g_ref is None:
                                            continue
                                        gn_sq += float((g_ref.detach().float() * inv_sc).pow(2).sum().item())
                                        if p_ref.grad is None:
                                            p_ref.grad = g_ref.detach().clone()
                                        else:
                                            p_ref.grad.add_(g_ref.detach())
                                    cf_aux_gn = math.sqrt(gn_sq)
                                    cf_gn_measured = True
                                else:
                                    scaler.scale(cf_tot).backward()
                                cf_loss_sum += float(l_cf_d.item())
                                cf_fatal_sum += float(l_fat_d.item())
                                cf_acc_sum += cf_acc_val
                                cf_aux_steps += 1

                    scaler.unscale_(optimizer)
                    gn_t = nn.utils.clip_grad_norm_(raw_model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    if do_log:
                        gn_sum += gn_t.detach().float()

                if do_log:
                    ep_kl_sums[ep] = ep_kl / float(n_mb_per_ep * n_micro)
                    ep_cf_sums[ep] = ep_cf / float(n_mb_per_ep * n_micro)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_upd = time.perf_counter() - t_upd0
        global_step += batch_size

        # ==================== 3. Logging ====================
        if do_log:
            # Single batched GPU -> CPU scalar transfer
            scalars = torch.stack([
                pg_sum / n_total_micro,
                v_sum / n_total_micro,
                ent_sum / n_total_micro,
                aux_sum / n_total_micro,
                tail_sum / n_total_micro,
                safe_sum / n_total_micro,
                kl_sum / n_total_micro,
                cf_sum / n_total_micro,
                gn_sum / n_total_steps,
                ev_tensor.float(),
            ]).cpu().tolist()
            pg_mean, v_mean, ent_mean, aux_mean, tail_mean, safe_mean, kl_mean, cf_mean, gn_mean, explained_var = scalars
            kl_ep_list = [round(x, 5) for x in ep_kl_sums.cpu().tolist()]
            cf_ep_list = [round(x, 4) for x in ep_cf_sums.cpu().tolist()]
            last_flood_diag = (
                _compute_flood_diagnostics(diag_flood_logits, diag_flood_targets, diag_boards, obs_version=cfg.obs_version)
                if (aux_active and diag_flood_logits is not None)
                else {}
            )
            last_tail_diag = (
                _compute_tail_diagnostics(diag_tail_logits, diag_tail_valid, diag_tail_reach)
                if (aux_tail_active and diag_tail_logits is not None)
                else {}
            )
            repair_diag = {}
            if args.repair_lanes > 0:
                cur_rs = env.get_repair_stats()
                d_chk = max(1, cur_rs["greedy_checked"] - prev_repair_stats["greedy_checked"])
                d_fat = cur_rs["greedy_fatal_free"] - prev_repair_stats["greedy_fatal_free"]
                d_seg = cur_rs["repair_segs_done"] - prev_repair_stats["repair_segs_done"]
                d_srv = cur_rs["repair_segs_survived"] - prev_repair_stats["repair_segs_survived"]
                repair_diag = {
                    "rep_free_n": cur_rs["free_pool_count"],
                    "rep_free_tot": cur_rs["free_pool_pushed"],
                    "rep_trap_n": cur_rs["trap_pool_count"],
                    "rep_trap_tot": cur_rs["trap_pool_pushed"],
                    "rep_stall_n": cur_rs["stall_pool_count"],
                    "rep_stall_tot": cur_rs["stall_pool_pushed"],
                    "rep_stall_ev": cur_rs["stall_events"],
                    "rep_nm_n": cur_rs["nearmiss_pool_count"],
                    "rep_nm_tot": cur_rs["nearmiss_pool_pushed"],
                    "stall_ate": cur_rs["stall_segs_ate"] - prev_repair_stats["stall_segs_ate"],
                    "stall_stalled": cur_rs["stall_segs_stalled"] - prev_repair_stats["stall_segs_stalled"],
                    "stall_coll": cur_rs["stall_segs_collided"] - prev_repair_stats["stall_segs_collided"],
                    "stall_nofood": cur_rs["stall_segs_cutoff_nofood"] - prev_repair_stats["stall_segs_cutoff_nofood"],
                    "draws_f": cur_rs["draws_free"] - prev_repair_stats["draws_free"],
                    "draws_t": cur_rs["draws_trap"] - prev_repair_stats["draws_trap"],
                    "draws_s": cur_rs["draws_stall"] - prev_repair_stats["draws_stall"],
                    "greedy_fatal_100k": round(100000.0 * d_fat / float(d_chk), 2),
                    "rep_surv": round(d_srv / float(max(1, d_seg)), 4) if d_seg > 0 else 0.0,
                }
                tb_counts, tb_draws = env.get_trap_band_stats()
                d_tb = [tb_draws[b] - prev_trap_band_draws[b] for b in range(10)]
                tot_tb = sum(d_tb)
                repair_diag["trap_band_counts"] = tb_counts
                repair_diag["trap_b89_draw_frac"] = round((d_tb[8] + d_tb[9]) / float(max(1, tot_tb)), 4) if tot_tb > 0 else 0.0
                prev_trap_band_draws = tb_draws
                prev_repair_stats = cur_rs
            if args.opening_lanes > 0:
                cur_os = env.get_opening_stats()
                repair_diag.update({
                    "open_done": cur_os["opening_segs_done"] - prev_opening_stats["opening_segs_done"],
                    "open_reach": cur_os["opening_segs_reached"] - prev_opening_stats["opening_segs_reached"],
                    "open_coll": cur_os["opening_segs_collided"] - prev_opening_stats["opening_segs_collided"],
                    "open_stall": cur_os["opening_segs_stalled"] - prev_opening_stats["opening_segs_stalled"],
                })
                prev_opening_stats = cur_os

            tot_t = t_col + t_upd
            sps = batch_size / max(tot_t, 1e-6)
            col_sps = batch_size / max(t_col, 1e-6)

            nat_mean_score = float(np.mean(nat_scores)) if nat_scores else 0.0
            nat_max_score = int(max(nat_scores)) if nat_scores else 0
            nat_win_rate = float(np.mean(nat_wins)) if nat_wins else 0.0
            nat_spf = (sum(nat_steps) / sum(nat_scores)) if sum(nat_scores) > 0 else 0.0
            curr_mean_score = float(np.mean(curr_scores)) if curr_scores else 0.0
            curr_win_rate = float(np.mean(curr_wins)) if curr_wins else 0.0

            rec = {
                "type": "train",
                "step": global_step,
                "update": update_idx,
                "lr": round(live_lr, 8),
                "sps": round(sps, 1),
                "col_sps": round(col_sps, 1),
                "t_col": round(t_col, 3),
                "t_upd": round(t_upd, 3),
                "nat_score": round(nat_mean_score, 2),
                "nat_max": nat_max_score,
                "nat_best_max": best_nat_score_seen,
                "nat_win": round(nat_win_rate, 4),
                "nat_spf": round(nat_spf, 2),
                "curr_score": round(curr_mean_score, 2),
                "curr_win": round(curr_win_rate, 4),
                "pg_loss": round(pg_mean, 5),
                "v_loss": round(v_mean, 5),
                "ent": round(ent_mean, 4),
                "aux_flood": round(aux_mean, 5),
                "aux_tail": round(tail_mean, 5),
                "safe_loss": round(safe_mean, 6),
                "kl": round(kl_mean, 5),
                "kl_ep": kl_ep_list,
                "clipfrac": round(cf_mean, 4),
                "cf_ep": cf_ep_list,
                "ev": round(explained_var, 4),
                "gn": round(gn_mean, 3),
                **last_flood_diag,
                **last_tail_diag,
                **repair_diag,
                **press_diag,
                **cyc_diag,
                "elapsed_min": round((time.time() - t_train_start) / 60.0, 2),
            }
            if cfpi_mgr is not None:
                rec.update(cfpi_mgr.telemetry())
                rec["t_cfpi"] = round(t_cfpi, 3)
                rec["cf_aux_steps"] = cf_aux_steps
                rec["cf_loss"] = round(cf_loss_sum / max(1, cf_aux_steps), 5)
                rec["cf_fatal_loss"] = round(cf_fatal_sum / max(1, cf_aux_steps), 5)
                rec["cf_acc"] = round(cf_acc_sum / max(1, cf_aux_steps), 4)
                rec["cf_gn"] = round(cf_aux_gn, 4)
            if live_new_feat_lr is not None:
                rec["new_feat_lr"] = round(live_new_feat_lr, 8)
            if cfg.popart and popart_mu_val is not None:
                rec["popart_mu"] = round(popart_mu_val, 3)
                rec["popart_sigma"] = round(popart_sigma_val, 3)
            if obs_v2 and not cfg.conv_stem:
                with torch.no_grad():
                    w_in = raw_model.get_input_proj_weight().detach().float()
                    rec["inproj_old_norm"] = round(float(w_in[:, :8].norm().item()), 4)
                    rec["inproj_new_norm"] = round(float(w_in[:, 8:11].norm().item()), 4)
            # Periodic trunk grad norm comparison (PPO vs aux)
            if aux_active and (update_idx % (args.log_every_updates * 5) == 0 or update_idx == 1):
                d_idx = torch.arange(min(args.microbatch_size, batch_size), device=dev)
                gn_ppo, gn_aux = _measure_grad_norms_diagnostic(
                    raw_model, raw_model,
                    flat_boards[d_idx], flat_heads[d_idx], flat_lens[d_idx],
                    flat_actions[d_idx], flat_logprobs[d_idx], flat_values[d_idx],
                    flat_adv[d_idx], flat_returns[d_idx], flat_floods[d_idx],
                    args.clip_coef, args.vf_coef, args.vf_clip_coef, args.ent_coef,
                    args.aux_flood_coef, amp_enabled, amp_dtype, dev.type,
                    stall_frac=(flat_stall[d_idx] if obs_v2 else None),
                )
                rec["gn_trunk_ppo"] = gn_ppo
                rec["gn_trunk_aux"] = gn_aux

            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            print(
                f"[step {global_step/1e6:6.2f}M | u={update_idx:4d}] "
                f"sps={sps:6.0f} (col={t_col:.2f}s upd={t_upd:.2f}s) "
                f"nat={nat_mean_score:5.1f} max={nat_max_score:3d} (best={best_nat_score_seen:3d} w={nat_win_rate*100:4.1f}% spf={nat_spf:4.1f}) "
                f"curr={curr_mean_score:5.1f} "
                f"kl={rec['kl']:.4f} cf={rec['clipfrac']:.3f} ent={rec['ent']:.3f} ev={rec['ev']:.3f} "
                f"fl={rec['aux_flood']:.4f} iou={rec.get('flood_free_iou',0):.3f} drec={rec.get('flood_disconn_recall',0):.3f} "
                f"lr={live_lr:.2e}",
                flush=True,
            )

            if cfpi_mgr is not None:
                print(
                    f"  [CFPI] pools=({rec['cf_trap_pool']}/{rec['cf_prog_pool']}) "
                    f"fifo={rec['cf_pref_fifo']}(c={rec['cf_pref_coll_n']},p={rec['cf_pref_prog_n']}) "
                    f"blun={rec['cf_blunder_fifo']} repro=({rec['cf_repro_coll']}/{rec['cf_repro_prog']}) "
                    f"qual=({rec['cf_qual_coll']}/{rec['cf_qual_prog']} rate={rec['cf_qual_rate']*100:.1f}%) "
                    f"dist={rec['cf_distinct_acc']} l_cf={rec['cf_loss']:.4f} l_fat={rec['cf_fatal_loss']:.4f} "
                    f"acc={rec['cf_acc']*100:.1f}% cf_gn={rec['cf_gn']:.3f} t={rec['cf_last_s']:.2f}s({rec['cf_bps']:.0f}bps)",
                    flush=True,
                )

        # ==================== 4. Periodic Deterministic Eval ====================
        if global_step >= next_eval_step:
            next_eval_step += args.eval_every_steps
            ev = evaluate_policy_on_seeds(
                policy=raw_model,
                seeds=eval_seeds,
                board_size=cfg.board_size,
                device=dev,
                batch_envs=args.eval_batch_envs,
                use_bf16=(amp_dtype == torch.bfloat16),
                use_fp16=(amp_dtype == torch.float16),
            )
            ev_rec = {"type": "eval", "step": global_step, "update": update_idx, **ev}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(ev_rec) + "\n")

            print(
                f"[EVAL {global_step/1e6:6.2f}M] "
                f"wins={ev['wins']}/{ev['episodes']} ({ev['win_rate']*100:.1f}%) "
                f"mean={ev['mean_score']:.1f} med={ev['median_score']:.1f} max={ev['max_score']} "
                f"spf={ev['steps_per_food']} buckets={ev['steps_per_food_by_fill']} "
                f"deaths={ev['death_reasons']} blunders={ev['avoidable_adjacent_blunders']} "
                f"({ev['elapsed_s']:.1f}s)",
                flush=True,
            )

            ev_win_steps = float(ev["mean_win_steps"]) if ev.get("mean_win_steps") is not None else float("inf")
            improved = (
                (ev["win_rate"] > best_eval_win)
                or (ev["win_rate"] == best_eval_win and ev["mean_score"] > best_eval_score)
                or (ev["win_rate"] == best_eval_win and ev["win_rate"] == 1.0 and ev_win_steps < best_eval_win_steps)
            )
            if improved:
                best_eval_win = ev["win_rate"]
                best_eval_score = ev["mean_score"]
                best_eval_win_steps = ev_win_steps
                _save_actor_only(run_dir / "best_eval.pt")
                _save_resume(run_dir / "best_eval_resume.pt")
                print(
                    f"[SAVE BEST] step={global_step:,} win={best_eval_win*100:.1f}% mean={best_eval_score:.1f}",
                    flush=True,
                )

        # ==================== 5. Periodic Checkpoint ====================
        while ckpt_milestone_idx < len(ckpt_milestones) and (global_step - start_global_step) >= ckpt_milestones[ckpt_milestone_idx]:
            ms = ckpt_milestones[ckpt_milestone_idx]
            ckpt_milestone_idx += 1
            ms_label = f"{ms / 1e6:.2f}M".replace(".", "_")
            _save_actor_only(run_dir / f"ckpt_add_{ms_label}.pt")
            _save_resume(run_dir / f"ckpt_add_{ms_label}_resume.pt")
            print(f"[MILESTONE SAVE] added={global_step - start_global_step:,} (target {ms:,}) -> ckpt_add_{ms_label}.pt", flush=True)

        if global_step >= next_save_step:
            next_save_step += args.save_every_steps
            _save_resume(run_dir / "latest_resume.pt")
            if args.save_every_steps % 1_000_000 != 0:
                tag = f"ckpt_{global_step / 1e6:05.1f}M_resume.pt"
            else:
                tag = f"ckpt_{int(round(global_step / 1e6)):03d}M_resume.pt"
            _save_resume(run_dir / tag)

        if args.benchmark_updates > 0 and bench_count >= args.benchmark_updates:
            print(f"[benchmark] Completed {bench_count} updates; exiting.", flush=True)
            break

    if args.benchmark_updates == 0:
        _save_resume(run_dir / "final_resume.pt")
        _save_actor_only(run_dir / "final.pt")
        print(f"[DONE] step={global_step:,} best_win={best_eval_win*100:.1f}% best_mean={best_eval_score:.1f}", flush=True)

    if cfpi_mgr is not None:
        cfpi_mgr.close()
    env.close()


if __name__ == "__main__":
    main()
