# Snake Transformer — L4 Hillclimb Mission

**Mission:** Train a pure Board-Attention Transformer (attending to all 400 cells of 20×20 Snake, from scratch via RL, no convs, no privileged inference features) to **perfection** (~100% deterministic greedy win rate at intelligent ~40–55 steps/food) **in the fastest possible wall-clock time on a single NVIDIA L4 GPU** — treated as a continuous systems + RL hillclimb.

## Hard Constraints
- Pure neural Transformer policy from scratch (no BC/distillation, no conv stem, no 2×2 patching, no inference search/fallback, no flood-fill or tail-order inputs at inference).
- Hardware target: single Google Colab NVIDIA L4 (23 GB VRAM, Ada `sm_89`, 48 MB L2, 300 GB/s HBM).
- Certification bar (`../DONE_BAR.md`): 5,000-seed quarantined deterministic greedy win rate ~100%, `steps_per_food <= 55` (no Hamiltonian loops), browser WebGPU parity.

## Verified L4 Hillclimb Leaderboard (`4×128×4` RoPE, BF16, `--compile`)
| Step | Recipe | `col` | `upd` | **Real SPS** | Speedup | 150M Est. | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| 0 | `4×8192`, `m=512` (baseline) | 4.40s | 58.90s | **1,038** | 1.00× | ~40.1h | Original L4 run (`tx_rope_4x128_s101`) |
| 1 | Zero-sync + compiled loss + fused Adam (`2×4096`, `m=512`) | 4.38s | 28.61s | **1,987** | 1.91× | ~21.0h | Matched/beat `4×8192` at 8.85M (`nat=91.0 vs 85.2`), 10M eval `93.7`, 15M eval `102.2` |
| 2 | L4 L2-cache sweet spot on `2×4096` (`m=64, rmb=64`) | 3.08s | 21.63s | **2,652** | 2.55× | ~15.7h | Zero PPO math change (+34% free over Step 1), `0.65 GB` VRAM |
| 3 | 1-epoch PPO (`1×2048`, `m=512`) | 4.36s | 14.30s | **3,512** | 3.38× | ~11.9h | Keeps 32 Adam steps/rollout, halves fwd+bwd boards |
| **4** | **1-epoch PPO + L4 L2 sweet spot (`1×2048`, `m=64`, `rmb=64`)** | **3.10s** | **10.81s** | **4,708** | **4.54×** | **~8.8h** | **Active frontier (`tx_rope_4x128_e1mb2048`, forked at 15.01M)** |

## Verified 200-Seed Dev Panel Leaderboard (`200001:200`, BF16, `--compile`, `4×128×4` RoPE)
*Strict track separation: **100% Pure-RL** vs **Weight-Space Programming (`*_wsp`, zero extra training steps)**.*

| Track | Checkpoint | 200-Seed Wins | 1st 100 / Unseen 2nd 100 | Mean | SPF | Mean Win Steps | Conv80 | Free Blund | Tail | Trap | Stall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure-RL | `A70` (`1×2048` high-LR cosine) | 103/200 (51.5%) | — | — | — | — | 73.6% | — | — | — | — |
| Pure-RL | `B80` (`lr=3e-5, ent=0.02`) | 120/200 (60.0%) | — | — | 34.40 | 14,105 | 96.8% | 56 | 2 | 22 | 0 |
| Pure-RL | `B70` (`lr=3e-5, ent=0.02`) | 114/200 (57.0%) | — | — | 34.22 | — | 95.0% | 65 | 0 | 20 | — |
| Pure-RL | `safe20_gae97_100M` (`safe=20, lam=0.97, ent=0.0005`) | 127/200 (63.5%) | 69 / 58 | 330.1 | 34.26 | 13,594 | 86.4% | 35 | 0 | 25 | 13 |
| Pure-RL | `B65` (`lr=3e-5, ent=0.02`) | 137/200 (68.5%) | — | — | 34.90 | — | 97.9% | 54 | 0 | 9 | — |
| Pure-RL | `tail03_100M` (`safe5 + tail_pbrs=-0.3`) | 141/200 (70.5%) | 77 / 64 | 336.4 | 33.99 | 13,756 | 95.3% | 38 | 2 | 18 | 1 |
| Pure-RL | `B60` (`lr=3e-5, ent=0.02`) | 143/200 (71.5%) | — | — | 35.48 | 14,430 | 96.6% | 50 | 0 | 7 | 0 |
| Pure-RL | `safe20_gae97_95M` (`safe=20, lam=0.97, ent=0.0005`) | 143/200 (71.5%) | 72 / 71 | 338.8 | 34.19 | 13,729 | 96.0% | 29 | 1 | 22 | 5 |
| Pure-RL | `safe5_95M` (`safe=5, ent=0.001, lr=1e-5`) | 145/200 (72.5%) | — | — | 34.56 | — | 97.3% | 39 | 0 | 15 | 1 |
| Pure-RL | `auxtail005_105M` (`aux_tail=0.05, mb=8192, lr=5e-6`) | 148/200 (74.0%) | 74 / 74 | 343.2 | 34.19 | 13,708 | **98.0%** | 33 | 0 | 17 | 2 |
| Pure-RL | `safe5_90M` (`safe=5, ent=0.001, lr=1e-5`) | 149/200 (74.5%) | — | 347.3 | 34.76 | 13,858 | 92.5% | 27 | 0 | 13 | 11 |
| Pure-RL | `auxtail005_100M` (`aux_tail=0.05, mb=8192, lr=5e-6`) | 153/200 (76.5%) | 76 / 77 | 346.2 | 34.77 | 13,976 | 96.2% | 37 | 0 | 6 | 4 |
| Pure-RL | `repair32_105M` (`+5M` repair32 + aux_tail) | 164/200 (82.0%) | 84 / 80 | 358.1 | 36.00 | 14,270 | 93.7% | 13 | 0 | 12 | 11 |
| Pure-RL | `repair32_110M` (`+10M` repair32 + aux_tail) | 171/200 (85.5%) | 84 / 87 | 374.8 | 36.07 | 14,223 | 92.9% | 8 | 1 | 11 | 9 |
| Pure-RL | `repair32_115M` (`+15M` repair32 + aux_tail, 20/20 eval) | 171/200 (85.5%) | 87 / 84 | 369.8 | 36.63 | 14,460 | 93.4% | 10 | 0 | 7 | 12 |
| Pure-RL | `repair32_leg2_115M` (`lr=3e-6`, +5M from 110M) | 177/200 (88.5%) | 92 / 85 | 374.6 | 35.93 | 14,322 | 96.7% | 11 | 0 | 10 | 2 |
| Pure-RL | `repair3pool_135M` (`3-pool stall`, unsolvable-stall poison) | 148/200 (74.0%) | 81 / 67 | 346.2 | 36.29 | 14,527 | 94.9% | 14 | 1 | 35 | 2 |
| Pure-RL | `repair3pool_130M` (`3-pool stall`, unsolvable-stall poison) | 166/200 (83.0%) | 84 / 82 | 359.6 | 36.26 | 14,475 | 96.0% | 17 | 0 | 17 | 0 |
| Pure-RL | `leg2b_120M` (`lr=3e-6`, +5M from 115M) | 170/200 (85.0%) | 85 / 85 | 369.3 | 36.38 | 14,398 | 94.4% | 13 | 0 | 10 | 7 |
| Pure-RL | `leg2b_130M` (`lr=3e-6`, +15M from 115M) | 171/200 (85.5%) | 90 / 81 | 372.9 | 35.95 | 14,222 | 94.5% | **5** | 0 | 16 | 8 |
| Pure-RL (v2 warm) | `obsv2_135M` (`obs_v2`, warm `lr=3e-6`, cold cols `0.05%` flips) | 171/200 (85.5%) | 84 / 87 | 361.7 | 36.43 | 14,567 | 97.2% | 12 | 0 | 14 | 3 |
| Pure-RL (v2 warm) | `obsv2_140M` (`obs_v2`, warm `lr=3e-6`, cold cols `0.05%` flips) | 174/200 (87.0%) | 91 / 83 | 375.0 | 36.65 | 14,525 | 95.6% | 6 | 0 | 17 | 3 |
| Pure-RL (v2 warm) | `obsv2_130M` (`obs_v2`, warm `lr=3e-6`, cold cols `0.05%` flips) | 175/200 (87.5%) | 85 / 90 | 376.4 | 35.94 | 14,245 | 94.6% | 6 | 0 | 13 | 6 |
| **Pure-RL** | **`leg2b_125M` (`lr=3e-6`, +10M from 115M)** | **183/200 (91.5%)** | **93 / 90** | **378.5** | **36.00** | **14,332** | **98.4%** | **6** | **0** | **9** | **2** |
| WSP (0 steps) | `auxtail005_100M_wsp` (Astra orthogonal circuit) | 153/200 (76.5%) | 77 / 76 | 361.4 | 35.93 | 14,229 | 93.3% | 5 | 1 | 38 | 3 |
| WSP (0 steps) | `B60_wsp` (Astra orthogonal circuit) | 158/200 (79.0%) | 76 / 82 | — | 37.02 | 14,766 | 96.3% | 5 | 1 | 36 | 0 |
| WSP (0 steps) | `B80_wsp` (Astra orthogonal circuit) | 159/200 (79.5%) | 77 / 82 | — | 35.81 | 14,278 | 97.5% | 1 | 0 | 38 | 2 |
| WSP (0 steps) | `safe5_95M_wsp` (Astra orthogonal circuit) | 159/200 (79.5%) | 81 / 78 | 356.4 | 35.08 | 14,048 | 98.8% | 2 | 0 | 39 | 0 |
| WSP (0 steps) | `safe5_90M_wsp` (Astra orthogonal circuit) | 162/200 (81.0%) | 79 / 83 | 361.8 | 35.69 | 14,181 | 95.3% | 0 | 2 | 30 | 6 |

## Verified 400-Seed Frontier (`obs_version=2`, PopArt + Long-Horizon Credit, 1× Colab T4 FP16 `--compile`)
*Strict human observability (`11` features = legacy 8 + `[is_tail, vacate_rank, stall_elapsed]`), pure neural greedy inference, zero search/BFS/shields.*
*Evaluated on `200 dev (200001:200)` + `200 fresh (81000001:200)` (`400` seeds total).*

| Checkpoint | Step | Recipe Delta | Total Wins/400 (Dev + Fresh) | SPF | `self / wall / stall` | Blunders | Death Buckets `[0–10% .. 90–100%]` |
|---|---:|---|---:|---:|---|---:|---|
| `difflr_135M` (parent) | 135.1M | `γ=0.999, λ=0.90, coll=-1` | 364/400 (181+183, 91.00%) | 36.34 | 30 / 2 / 4 | 7 | `[1,6,4,5,4,2,2,1,4,7]` |
| `phase4a` (`+5M`) | 140.1M | PopArt + 160-ep MC cal + `γ=0.99995, λ=0.98, coll=-20` | 372/400 (188+184, 93.00%) | 37.17 | 19 / 7 / 2 | 10 | `[8,5,4,2,0,1,1,0,0,7]` |
| `phase4b` (`+10M`) | 145.0M | Cont. (+5M) — `96.82%` post-opening, `54` score-0 spins | 335/400 (168+167, 83.75%) | 40.01 | 9 / 0 / 56 | 0 | `[54,1,1,2,0,1,0,0,2,4]` |
| `open_5m` (`+15M`) | 150.0M | +16 dedicated opening lanes, `-0.02` (`len<=4`) | 374/400 (189+185, 93.50%) | 40.50 | 4 / 1 / 21 | 2 | `[15,0,1,0,0,0,2,0,5,3]` |
| `sp2_5m` (`+17.5M`) | 152.5M | +`-0.005/step` after `120` foodless steps (late stalls `7→0`) | 376/400 (191+185, 94.00%) | 40.87 | 5 / 1 / 18 | 1 | `[17,0,1,1,1,1,0,0,0,3]` |
| `cy2_5m` (`+20M`) | 155.0M | +`-0.20` 4-step opening revisit penalty (cap 8) — `1024/1024` opening probe | 393/400 (196+197, 98.25%) | 40.59 | 5 / 0 / 2 | 2 | `[0,1,0,0,0,0,0,0,4,2]` |
| **`cy5m` (`+22.5M`)** | **157.5M** | **Cont. (+2.5M) — `100.00%` Dev, `1024/1024` opening probe** | **397/400 (200+197, 99.25%)** | **41.02** | **2 / 0 / 1** | **0** | **`[0,0,0,0,0,0,1,1,0,1]`** |

## Next Hillclimb Frontiers
- **Immediate validation:** Untouched `1,000`-seed panel (`82000001:1000`) + paired FP16-vs-FP32 parity audit on `cy5m` (5,000-seed certification quarantine remains sealed).
- **99.25% → 100% Pure-RL:** Continue long-horizon PopArt + targeted failure-mode repair until 5,000/5,000 certification clears, then export WebGPU/CPU weights to `elichen.github.io/snake-transformer/`.
