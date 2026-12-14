"""Pure-input board-position Transformer policy for 20x20 Snake.

Every board cell (20x20 = 400 tokens) is a token with 8 strictly non-privileged
scalars in the rotated (head-facing-up) frame:
  [is_head, is_occupied, is_food, fill_frac, board_r, board_c, rel_r, rel_c]

Flood-fill reachability is ONLY a training-time per-token auxiliary head and is
never an input to the network.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    board_size: int = 20
    n_layers: int = 3
    d_model: int = 96
    n_heads: int = 3
    mlp_ratio: int = 2
    pos_enc: str = "rope"       # "rope" | "relbias" | "abs2d"
    rope_base: float = 100.0    # compact base suited to 0..19 grid coordinates
    qk_norm: bool = False
    conv_stem: bool = False     # optional 3x3 conv stem (Astra risk #1 fallback)
    aux_flood_fill: bool = True
    aux_tail_reach: bool = False  # training-only 3-logit successor-tail reachability head
    obs_version: int = 1        # 1 = legacy 8 pure features, 2 = 11 full-observability human features
    split_input_proj_v2: bool = False  # if True with obs_version>=2, separate 8-feat + 3-feat weights for differential LR
    action_readout: bool = False  # if True, zero-init residual action scorer over [x_head, x_dest(a), x_tail, x_food, mean_x, e_a]
    popart: bool = False  # if True, PopArt output-preserving value normalization buffers (mu, sigma, nu)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TransformerConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _build_axial_2d_rope_cache(
    board_size: int,
    head_dim: int,
    base: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute axial 2D RoPE cos/sin tables of shape (N, head_dim // 2).

    First half of head_dim encodes row r in [0, board_size-1],
    second half encodes col c in [0, board_size-1].
    """
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for axial 2D RoPE"
    half = head_dim // 2  # per-axis dim (e.g. 16 for head_dim=32)
    quarter = half // 2   # number of frequency pairs per axis (e.g. 8)

    inv_freq = 1.0 / (base ** (torch.arange(0, quarter, dtype=torch.float32) / quarter))
    coords = torch.arange(board_size, dtype=torch.float32)
    r_grid, c_grid = torch.meshgrid(coords, coords, indexing="ij")
    r_flat = r_grid.reshape(-1)  # (N,)
    c_flat = c_grid.reshape(-1)  # (N,)

    r_angles = torch.outer(r_flat, inv_freq)  # (N, quarter)
    c_angles = torch.outer(c_flat, inv_freq)  # (N, quarter)
    angles = torch.cat([r_angles, c_angles], dim=-1)  # (N, half)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to x of shape (B, H, N, D).

    cos, sin have shape (N, D // 2). Uses adjacent-pair rotation (x_even, x_odd)
    so browser export is identical and trivial.
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class BoardTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: int,
        board_size: int,
        pos_enc: str,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.pos_enc = pos_enc
        self.qk_norm = qk_norm

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        if qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)

        if pos_enc == "relbias":
            span = 2 * board_size - 1
            self.rel_bias_table = nn.Parameter(torch.zeros(n_heads, span * span))

        self.ln2 = nn.LayerNorm(d_model)
        hidden = d_model * mlp_ratio
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def _compute_qkv(
        self,
        x_norm: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = x_norm.shape
        qkv = self.qkv(x_norm).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.pos_enc == "rope":
            q = _apply_rope(q, rope_cos, rope_sin)
            k = _apply_rope(k, rope_cos, rope_sin)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        rel_index: Optional[torch.Tensor] = None,
        head_idx: Optional[torch.Tensor] = None,
        return_head_attn: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        x_norm = self.ln1(x)
        q, k, v = self._compute_qkv(x_norm, rope_cos, rope_sin)

        attn_bias = None
        if self.pos_enc == "relbias":
            # (H, N, N) broadcast across batch
            attn_bias = self.rel_bias_table[:, rel_index].unsqueeze(0)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)

        head_attn = None
        if return_head_attn:
            assert head_idx is not None
            B = x.shape[0]
            batch_ar = torch.arange(B, device=x.device)
            # Head query per batch element: (B, H, 1, Dh)
            q_head = q[batch_ar, :, head_idx, :].unsqueeze(2).float()
            scores = torch.matmul(q_head, k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if attn_bias is not None:
                # Select row head_idx from rel bias: (B, H, 1, N)
                bias_row = attn_bias[0][:, head_idx, :].transpose(0, 1).unsqueeze(2).float()
                scores = scores + bias_row
            head_attn = F.softmax(scores.squeeze(2), dim=-1)  # (B, H, N)

        out = out.transpose(1, 2).reshape(x.shape)
        x = x + self.proj(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x, head_attn


class SnakeTransformerPolicy(nn.Module):
    """Pure-observation 400-token Transformer policy for 20x20 Snake."""

    N_INPUT_FEATURES = 8

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        n = cfg.board_size
        self.board_size = n
        self.n_tokens = n * n
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_input_features = 11 if cfg.obs_version >= 2 else 8

        # Precompute static board coordinates in [-1, 1] and integer (r, c)
        coords = torch.arange(n, dtype=torch.float32)
        r_grid, c_grid = torch.meshgrid(coords, coords, indexing="ij")
        r_flat = r_grid.reshape(-1)  # (N,)
        c_flat = c_grid.reshape(-1)  # (N,)
        denom = float(max(1, n - 1))
        self.register_buffer("coord_r", r_flat, persistent=False)
        self.register_buffer("coord_c", c_flat, persistent=False)
        self.register_buffer("board_r_norm", 2.0 * r_flat / denom - 1.0, persistent=False)
        self.register_buffer("board_c_norm", 2.0 * c_flat / denom - 1.0, persistent=False)
        self.register_buffer("dest_dr", torch.tensor([0, -1, 0], dtype=torch.long), persistent=False)
        self.register_buffer("dest_dc", torch.tensor([-1, 0, 1], dtype=torch.long), persistent=False)

        if cfg.pos_enc == "rope":
            cos, sin = _build_axial_2d_rope_cache(n, self.head_dim, base=cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
            self.register_buffer("rel_index", None, persistent=False)
        elif cfg.pos_enc == "relbias":
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
            dr = r_flat.long().unsqueeze(1) - r_flat.long().unsqueeze(0) + (n - 1)
            dc = c_flat.long().unsqueeze(1) - c_flat.long().unsqueeze(0) + (n - 1)
            span = 2 * n - 1
            self.register_buffer("rel_index", dr * span + dc, persistent=False)
        elif cfg.pos_enc == "abs2d":
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
            self.register_buffer("rel_index", None, persistent=False)
            self.row_embed = nn.Embedding(n, cfg.d_model)
            self.col_embed = nn.Embedding(n, cfg.d_model)
        else:
            raise ValueError(f"Unknown pos_enc: {cfg.pos_enc}")

        if cfg.conv_stem:
            self.input_conv = nn.Conv2d(self.n_input_features, cfg.d_model, kernel_size=3, padding=1)
            self.input_proj_v2_extra = None
        elif cfg.obs_version >= 2 and cfg.split_input_proj_v2:
            # Separate trainable 128x8 inherited weight and 128x3 new-feature weight,
            # concatenated into one F.linear with the inherited bias so Adam has two real parameters.
            self.input_proj = nn.Linear(8, cfg.d_model)
            self.input_proj_v2_extra = nn.Parameter(torch.zeros(cfg.d_model, 3))
        else:
            self.input_proj = nn.Linear(self.n_input_features, cfg.d_model)
            self.input_proj_v2_extra = None

        self.blocks = nn.ModuleList([
            BoardTransformerBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                mlp_ratio=cfg.mlp_ratio,
                board_size=n,
                pos_enc=cfg.pos_enc,
                qk_norm=cfg.qk_norm,
            )
            for _ in range(cfg.n_layers)
        ])
        self.final_ln = nn.LayerNorm(cfg.d_model)

        # Separate actor & value heads over concat([head_emb, mean_emb]) -> (B, 2*d)
        self.actor_fc1 = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.actor_fc2 = nn.Linear(cfg.d_model, 3)

        if cfg.action_readout:
            # Pure neural action-conditioned destination-token residual scorer:
            # [x_head, x_dest(a), x_tail, x_food, mean_x, e_a] -> (B, 3) zero-init residual
            self.action_emb = nn.Embedding(3, 16)
            self.boundary_emb = nn.Parameter(torch.zeros(cfg.d_model))
            self.action_fc1 = nn.Linear(5 * cfg.d_model + 16, cfg.d_model)
            self.action_fc2 = nn.Linear(cfg.d_model, 1)
        else:
            self.action_emb = None
            self.boundary_emb = None
            self.action_fc1 = None
            self.action_fc2 = None

        self.value_fc1 = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.value_fc2 = nn.Linear(cfg.d_model, 1)
        if cfg.popart:
            self.register_buffer("popart_mu", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("popart_sigma", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("popart_nu", torch.tensor(1.0, dtype=torch.float32))
        else:
            self.popart_mu = None
            self.popart_sigma = None
            self.popart_nu = None

        # Training-only auxiliary heads (never called at inference)
        if cfg.aux_flood_fill:
            self.flood_head = nn.Linear(cfg.d_model, 1)
        else:
            self.flood_head = None

        if cfg.aux_tail_reach:
            self.aux_tail_head = nn.Linear(2 * cfg.d_model, 3)
        else:
            self.aux_tail_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        # Xavier uniform for trunk linears, zero biases, LN gain=1
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        # Orthogonal final projections: actor gain=0.01, critic gain=1.0
        nn.init.orthogonal_(self.actor_fc2.weight, gain=0.01)
        nn.init.zeros_(self.actor_fc2.bias)
        nn.init.orthogonal_(self.value_fc2.weight, gain=1.0)
        nn.init.zeros_(self.value_fc2.bias)
        if self.input_proj_v2_extra is not None:
            nn.init.zeros_(self.input_proj_v2_extra)
        if self.action_fc2 is not None:
            nn.init.zeros_(self.action_fc2.weight)
            nn.init.zeros_(self.action_fc2.bias)
        if self.boundary_emb is not None:
            nn.init.normal_(self.boundary_emb, mean=0.0, std=0.02)

    def get_input_proj_weight(self) -> torch.Tensor:
        if self.input_proj_v2_extra is not None:
            return torch.cat([self.input_proj.weight, self.input_proj_v2_extra], dim=1)
        return self.input_proj.weight

    def build_features(
        self,
        board_u8: torch.Tensor,
        head_idx: torch.Tensor,
        lengths: torch.Tensor,
        stall_frac: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build strictly pure per-cell features (B, N, F) in float32.

        obs_version == 1 (8 features): board_u8 codes {0:empty, 1:body, 2:head, 3:food}
          [is_head, is_occ, is_food, fill, board_r, board_c, rel_r, rel_c]
        obs_version == 2 (11 features): board_i16 codes {-1:food, 0:empty, 1..L:tail..head}
          + [is_tail, vacate_rank (=rank/area), stall_elapsed (=steps_since_food/(max_no_food+1))]
        """
        B, N = board_u8.shape
        fill = (lengths.to(torch.float32) / float(self.n_tokens)).unsqueeze(1).expand(B, N)
        board_r = self.board_r_norm.unsqueeze(0).expand(B, N)
        board_c = self.board_c_norm.unsqueeze(0).expand(B, N)

        head_r = self.coord_r[head_idx].unsqueeze(1)  # (B, 1)
        head_c = self.coord_c[head_idx].unsqueeze(1)  # (B, 1)
        denom = float(max(1, self.board_size - 1))
        rel_r = (self.coord_r.unsqueeze(0) - head_r) / denom
        rel_c = (self.coord_c.unsqueeze(0) - head_c) / denom

        if self.cfg.obs_version >= 2:
            is_head = (board_u8 == lengths.unsqueeze(1).to(board_u8.dtype)).to(torch.float32)
            is_occ = (board_u8 > 0).to(torch.float32)
            is_food = (board_u8 == -1).to(torch.float32)
            is_tail = (board_u8 == 1).to(torch.float32)
            vacate_rank = board_u8.clamp_min(0).to(torch.float32) / float(self.n_tokens)
            if stall_frac is None:
                stall_elapsed = torch.zeros((B, N), dtype=torch.float32, device=board_u8.device)
            else:
                stall_elapsed = stall_frac.to(torch.float32).unsqueeze(1).expand(B, N)
            return torch.stack(
                [is_head, is_occ, is_food, fill, board_r, board_c, rel_r, rel_c, is_tail, vacate_rank, stall_elapsed],
                dim=-1,
            )

        is_head = (board_u8 == 2).to(torch.float32)
        is_occ = ((board_u8 == 1) | (board_u8 == 2)).to(torch.float32)
        is_food = (board_u8 == 3).to(torch.float32)

        return torch.stack(
            [is_head, is_occ, is_food, fill, board_r, board_c, rel_r, rel_c],
            dim=-1,
        )

    def encode_tokens(
        self,
        board_u8: torch.Tensor,
        head_idx: torch.Tensor,
        lengths: torch.Tensor,
        return_head_attn: bool = False,
        stall_frac: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[list[torch.Tensor]]]:
        feats = self.build_features(board_u8, head_idx, lengths, stall_frac=stall_frac)  # (B, N, F)

        if self.cfg.conv_stem:
            n = self.board_size
            x2d = feats.transpose(1, 2).reshape(feats.shape[0], self.n_input_features, n, n)
            x = self.input_conv(x2d).flatten(2).transpose(1, 2)
        elif self.input_proj_v2_extra is not None:
            w = torch.cat([self.input_proj.weight, self.input_proj_v2_extra], dim=1)
            x = F.linear(feats, w, self.input_proj.bias)
        else:
            x = self.input_proj(feats)

        if self.cfg.pos_enc == "abs2d":
            r_idx = self.coord_r.long()
            c_idx = self.coord_c.long()
            x = x + (self.row_embed(r_idx) + self.col_embed(c_idx)).unsqueeze(0)

        head_attns = [] if return_head_attn else None
        for blk in self.blocks:
            x, h_attn = blk(
                x,
                rope_cos=self.rope_cos,
                rope_sin=self.rope_sin,
                rel_index=self.rel_index,
                head_idx=head_idx,
                return_head_attn=return_head_attn,
            )
            if return_head_attn:
                head_attns.append(h_attn)

        x = self.final_ln(x)
        return x, head_attns

    def forward(
        self,
        board_u8: torch.Tensor,
        head_idx: torch.Tensor,
        lengths: torch.Tensor,
        return_flood: bool = False,
        return_head_attn: bool = False,
        return_tail: bool = False,
        stall_frac: Optional[torch.Tensor] = None,
    ):
        """Forward pass.

        Returns (logits, value) in float32, plus optional flood_logits, head_attns, and tail_logits.
        """
        tokens, head_attns = self.encode_tokens(
            board_u8, head_idx, lengths, return_head_attn=return_head_attn, stall_frac=stall_frac
        )

        B = tokens.shape[0]
        batch_ar = torch.arange(B, device=tokens.device)
        head_emb = tokens[batch_ar, head_idx]  # (B, D)
        mean_emb = tokens.mean(dim=1)          # (B, D)
        pooled = torch.cat([head_emb, mean_emb], dim=-1)  # (B, 2D)

        logits = self.actor_fc2(F.gelu(self.actor_fc1(pooled))).float()
        if self.action_fc2 is not None:
            n = self.board_size
            hr = torch.div(head_idx, n, rounding_mode="floor")  # (B,)
            hc = head_idx % n                                   # (B,)
            # In the rotated/flipped frame: left=(hr, hc-1), straight=(hr-1, hc), right=(hr, hc+1)
            nr = hr.unsqueeze(1) + self.dest_dr.unsqueeze(0)  # (B, 3)
            nc = hc.unsqueeze(1) + self.dest_dc.unsqueeze(0)  # (B, 3)
            in_bounds = (nr >= 0) & (nr < n) & (nc >= 0) & (nc < n)
            dest_idx = (nr.clamp(0, n - 1) * n + nc.clamp(0, n - 1))  # (B, 3)
            dest_tok = tokens[batch_ar.unsqueeze(1), dest_idx]        # (B, 3, D)
            bnd = self.boundary_emb.to(dtype=tokens.dtype).view(1, 1, -1)
            dest_tok = torch.where(in_bounds.unsqueeze(-1), dest_tok, bnd)

            if self.cfg.obs_version >= 2:
                is_tail_m = (board_u8 == 1).to(dtype=tokens.dtype)
                is_food_m = (board_u8 == -1).to(dtype=tokens.dtype)
            else:
                is_tail_m = torch.zeros((B, self.n_tokens), dtype=tokens.dtype, device=tokens.device)
                is_food_m = (board_u8 == 3).to(dtype=tokens.dtype)
            tail_emb = torch.bmm(is_tail_m.unsqueeze(1), tokens).squeeze(1) / is_tail_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            food_emb = torch.bmm(is_food_m.unsqueeze(1), tokens).squeeze(1) / is_food_m.sum(dim=1, keepdim=True).clamp_min(1.0)

            h3 = head_emb.unsqueeze(1).expand(B, 3, self.d_model)
            t3 = tail_emb.unsqueeze(1).expand(B, 3, self.d_model)
            f3 = food_emb.unsqueeze(1).expand(B, 3, self.d_model)
            m3 = mean_emb.unsqueeze(1).expand(B, 3, self.d_model)
            ae = self.action_emb.weight.to(dtype=tokens.dtype).unsqueeze(0).expand(B, 3, 16)
            act_in = torch.cat([h3, dest_tok, t3, f3, m3, ae], dim=-1)  # (B, 3, 5D+16)
            delta_z = self.action_fc2(F.gelu(self.action_fc1(act_in))).squeeze(-1).float()  # (B, 3)
            logits = logits + delta_z
        val_norm = self.value_fc2(F.gelu(self.value_fc1(pooled))).squeeze(-1).float()
        if self.popart_sigma is not None:
            value = val_norm * self.popart_sigma.float() + self.popart_mu.float()
        else:
            value = val_norm

        flood_logits = None
        if return_flood and self.flood_head is not None:
            flood_logits = self.flood_head(tokens).squeeze(-1).float()  # (B, N)

        tail_logits = None
        if return_tail and self.aux_tail_head is not None:
            tail_logits = self.aux_tail_head(pooled).float()  # (B, 3)

        if return_tail:
            return logits, value, flood_logits, head_attns, tail_logits
        if return_flood or return_head_attn:
            return logits, value, flood_logits, head_attns
        return logits, value

    def value_from_pooled(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (raw_value, normalized_value) in float32 from pooled (head+mean) embeddings."""
        val_norm = self.value_fc2(F.gelu(self.value_fc1(pooled))).squeeze(-1).float()
        if self.popart_sigma is not None:
            raw_val = val_norm * self.popart_sigma.float() + self.popart_mu.float()
        else:
            raw_val = val_norm
        return raw_val, val_norm

    @torch.no_grad()
    def update_popart(self, returns: torch.Tensor, beta: float = 0.02, exact_init: bool = False) -> tuple[float, float]:
        """Output-preserving PopArt statistics update in FP32 (V_before == V_after)."""
        assert self.popart_mu is not None and self.popart_sigma is not None and self.popart_nu is not None
        ret_f = returns.detach().float().reshape(-1)
        batch_mu = ret_f.mean()
        batch_nu = ret_f.square().mean()
        if exact_init:
            mu_new = batch_mu
            nu_new = batch_nu
        else:
            mu_new = (1.0 - beta) * self.popart_mu + beta * batch_mu
            nu_new = (1.0 - beta) * self.popart_nu + beta * batch_nu
        sigma_new = (nu_new - mu_new.square()).clamp_min(1.0).sqrt()

        scale = self.popart_sigma / sigma_new
        self.value_fc2.weight.data.mul_(scale)
        self.value_fc2.bias.data.mul_(self.popart_sigma).add_(self.popart_mu - mu_new).div_(sigma_new)
        self.popart_mu.copy_(mu_new)
        self.popart_sigma.copy_(sigma_new)
        self.popart_nu.copy_(nu_new)
        return float(self.popart_mu.item()), float(self.popart_sigma.item())

    @torch.no_grad()
    def act_greedy(
        self,
        board_u8: torch.Tensor,
        head_idx: torch.Tensor,
        lengths: torch.Tensor,
        stall_frac: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pure inference greedy action (never touches flood_head)."""
        logits, _ = self.forward(board_u8, head_idx, lengths, return_flood=False, stall_frac=stall_frac)
        return torch.argmax(logits, dim=-1)

    def count_actor_params(self) -> int:
        total = 0
        for name, p in self.named_parameters():
            if name.startswith("value_fc") or name.startswith("flood_head") or name.startswith("aux_tail_head"):
                continue
            total += p.numel()
        return total

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
