"""Export SnakeTransformerPolicy actor weights to a compact binary bundle for the browser.

Binary format (little-endian):
  uint32  meta_len
  bytes   meta_json  (UTF-8 JSON: config, dtype, tensors=[{name, shape, offset_bytes, nbytes}])
  padding to 4-byte boundary
  bytes   raw tensor payload (float32 or float16, row-major C order)

Only actor weights are exported (value_fc* and flood_head* are stripped).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from snake_env import SnakeEnv  # noqa: E402
from transformer_snake.eval_transformer import load_policy_checkpoint  # noqa: E402
from transformer_snake.fast_env import (  # noqa: E402
    extract_compact_obs_from_snake_env,
    extract_compact_obs_v2_from_snake_env,
)
from transformer_snake.model import SnakeTransformerPolicy, TransformerConfig  # noqa: E402


def export_policy_to_bin(
    policy: SnakeTransformerPolicy,
    out_path: Path,
    dtype: str = "float16",
    extra_meta: dict | None = None,
) -> dict:
    assert dtype in ("float16", "float32")
    np_dtype = np.float16 if dtype == "float16" else np.float32

    policy.eval()
    tensors_meta = []
    payload_chunks = []
    byte_offset = 0

    for name, param in policy.named_parameters():
        if name.startswith("value_fc") or name.startswith("flood_head") or name.startswith("aux_tail_head"):
            continue
        if name == "input_proj_v2_extra":
            # Fused into input_proj.weight (D, 11) below
            continue
        if name == "input_proj.weight" and policy.input_proj_v2_extra is not None:
            arr = policy.get_input_proj_weight().detach().cpu().float().numpy()
        else:
            arr = param.detach().cpu().float().numpy()
        # Keep 1D params (biases, LN weights: ~2.7k floats = 10 KB) in float32 for precision!
        t_dtype = "float32" if (arr.ndim == 1 or dtype == "float32") else "float16"
        arr_out = np.ascontiguousarray(arr.astype(np.float32 if t_dtype == "float32" else np.float16))
        raw = arr_out.tobytes()
        # 4-byte align
        pad = (4 - (len(raw) % 4)) % 4
        tensors_meta.append({
            "name": name,
            "shape": list(arr_out.shape),
            "dtype": t_dtype,
            "offset": byte_offset,
            "nbytes": len(raw),
        })
        payload_chunks.append(raw + (b"\x00" * pad))
        byte_offset += len(raw) + pad

    meta = {
        "format": "snake_transformer_v1",
        "model_config": policy.cfg.to_dict(),
        "default_dtype": dtype,
        "actor_params": policy.count_actor_params(),
        "tensors": tensors_meta,
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    meta_pad = (4 - ((4 + len(meta_bytes)) % 4)) % 4

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        if meta_pad:
            f.write(b"\x00" * meta_pad)
        for chunk in payload_chunks:
            f.write(chunk)

    return meta


@torch.no_grad()
def export_parity_fixtures(policy: SnakeTransformerPolicy, out_json: Path, n_cases: int = 8) -> None:
    """Generate deterministic test boards + exact PyTorch logits & head attention for JS verification."""
    policy.eval()
    cases = []
    rng = np.random.default_rng(2026)

    obs_v2 = policy.cfg.obs_version >= 2
    for i in range(n_cases):
        env = SnakeEnv(
            n=policy.board_size,
            curriculum_prob=1.0 if (i >= n_cases // 2) else 0.0,
            flood_fill_obs=False,
            head_centered=False,
        )
        env.reset(seed=9000 + i)
        # Take a few valid random steps (including non-zero steps_since_food!)
        for _ in range(i * 5 + 3):
            act = int(rng.integers(0, 3))
            _, _, term, trunc, _ = env.step(act)
            if term or trunc:
                env.reset(seed=9100 + i)
                break

        if obs_v2:
            b_np, h_idx, length, stall_frac, _ = extract_compact_obs_v2_from_snake_env(env, flipped=False, include_flood=False)
            b_t = torch.from_numpy(b_np).unsqueeze(0)
            h_t = torch.tensor([h_idx], dtype=torch.int64)
            l_t = torch.tensor([length], dtype=torch.int16)
            sf_t = torch.tensor([stall_frac], dtype=torch.float32)
            logits, _, _, head_attns = policy(b_t, h_t, l_t, return_flood=False, return_head_attn=True, stall_frac=sf_t)
        else:
            b_np, h_idx, length, _ = extract_compact_obs_from_snake_env(env, flipped=False, include_flood=False)
            stall_frac = 0.0
            b_t = torch.from_numpy(b_np).unsqueeze(0)
            h_t = torch.tensor([h_idx], dtype=torch.int64)
            l_t = torch.tensor([length], dtype=torch.int16)
            logits, _, _, head_attns = policy(b_t, h_t, l_t, return_flood=False, return_head_attn=True)
        logits_list = [float(x) for x in logits[0].tolist()]
        last_attn = [[round(float(v), 6) for v in row] for row in head_attns[-1][0].tolist()]

        case = {
            "case_id": i,
            "snake": [[int(r), int(c)] for (r, c) in env.snake],
            "direction": int(env.direction),
            "food": [int(env.food_pos[0]), int(env.food_pos[1])],
            "steps_since_food": int(env.steps_since_food),
            "stall_frac": float(stall_frac),
            "head_idx": int(h_idx),
            "length": int(length),
            "logits": logits_list,
            "argmax": int(np.argmax(logits_list)),
            "last_layer_head_attn": last_attn,
        }
        if obs_v2:
            case["board_i16"] = [int(x) for x in b_np.tolist()]
        else:
            case["board_u8"] = [int(x) for x in b_np.tolist()]
        cases.append(case)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"model_config": policy.cfg.to_dict(), "cases": cases}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Export SnakeTransformerPolicy to browser binary format")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint (omit to export random test model)")
    p.add_argument("--out", type=str, required=True, help="Output .bin path")
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    p.add_argument("--parity-json", type=str, default=None, help="Optional JSON output with PyTorch parity test cases")
    args = p.parse_args()

    if args.checkpoint:
        policy, ckpt = load_policy_checkpoint(args.checkpoint, device="cpu")
        extra_meta = {"global_step": ckpt.get("global_step"), "source": str(args.checkpoint)}
    else:
        torch.manual_seed(42)
        policy = SnakeTransformerPolicy(TransformerConfig())
        extra_meta = {"global_step": 0, "source": "random_init_test"}

    out_path = Path(args.out)
    meta = export_policy_to_bin(policy, out_path, dtype=args.dtype, extra_meta=extra_meta)
    sz_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {out_path} ({sz_kb:.1f} KB, {meta['actor_params']:,} actor params, dtype={args.dtype})")

    if args.parity_json:
        export_parity_fixtures(policy, Path(args.parity_json))
        print(f"Exported parity fixtures to {args.parity_json}")


if __name__ == "__main__":
    main()
