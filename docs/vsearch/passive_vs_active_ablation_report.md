# Passive-vs-Active Ablation Report: Isolating & Resolving the CT-MHSA Visual Search Gap

This report summarizes the 5-experiment diagnostic campaign run on `g3` (`NVIDIA RTX A4000`, `512` evaluation episodes per arm) to pinpoint why forced passive scanpaths succeeded while cold-start active RL stalled on multi-object displays, and validates the resulting two-stage **100% zero-oracle** training protocol documented in [mhsa_spec_261201.md](../../mhsa_spec_261201.md).

---

## Executive Diagnosis

1. **NOT Memory Interference (Exp 1 Refuted)**: Even with **strictly frozen random `(W_K, W_V)`**, `delta_rule = 1` over `38` Right-Hemisphere connectome regions achieved **`100.0%` (`[1.000, 1.000, 1.000, 1.000]`)** across all target orders `t* = 0, 1, 2, 3` (`Target -> D1 -> D2 -> D3 -> Empty(mem)`) in both Conjunction (`exp1a`) and Feature (`exp1d`) Search. Uniform random `T=8` babbling scanpaths (`exp1e`/`exp1f`) reached **`94.8%`** (Conjunction) and **`99.7%`** (Feature) sequence memory with `0.0%` oracle targets.
2. **NOT Cue-Binding / Connectome Capacity (Exp 3 Refuted)**: Supervised 1-step targeting (`Pos=(0,0) -> target_coords`) with base `H=2` frozen `(W_K, W_V)` (`exp3a`) achieved **`N=4 Step-1 Hit12 = 1.000`** (`Probe B cos = +0.996`), proving the 38-region TVB connectome already supports full `cue x location` routing without `H=4`, learned `(W_K, W_V)`, or top-down gating (`use_topdown_gain`).
3. **CONFIRMED Root Cause — Non-Stationary `info_gain` Bootstrap Co-Adaptation (Exp 2)**:
   - Cold-start active RL on `N=4` Feature Search (`exp2a`) collapsed to **`AccT = 0.523`, `Hit12 = 0.168`, `Probe B cos = -0.495`**.
   - Pre-warming the "What" / working-memory stream with zero-oracle passive scanpaths (`exp1d`) and then running active RL on `N=4` jumped performance to **`AccT = 0.982`, `Hit12 = 0.965`, `Probe B = +0.963`** (`exp2b`, What frozen) and **`AccT = 0.996`, `Hit12 = 0.971`, `Probe B = +0.972`** (`exp2c`, joint fine-tune), while `Acc0` stayed at chance (`0.484–0.508`).

![Controlled Ablations and Synthesis Overview](./ablation_summary.png)

---

## Detailed Experiment Tables

### Experiment 1 & 1E/1F — Passive Forced Scanpaths & Retroactive Distractor Interference (`N = 4`)

| Arm | Search Mode | Scanpath Type | `W_K, W_V` | TopDown Gain | Perm `t*=0..3` (`T->D->D->D->E` ... `D->D->D->T->E`) | `Rand8 Acc0` | `Rand8 VisitedAcc` | `Probe A` (`D -> T -> E`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1a` | Conjunction | 50% perm / 50% rand | Frozen | Off | `1.000 / 1.000 / 1.000 / 1.000` | `0.518` | `1.000` | `0.434 -> 1.000 -> 1.000` |
| `exp1b` | Conjunction | 50% perm / 50% rand | Learned | Off | `1.000 / 1.000 / 1.000 / 1.000` | `0.494` | `0.992` | `0.453 -> 1.000 -> 1.000` |
| `exp1c` | Conjunction | 50% perm / 50% rand | Frozen | On | `1.000 / 1.000 / 1.000 / 1.000` | `0.482` | `1.000` | `0.438 -> 1.000 -> 1.000` |
| `exp1d` | Feature | 50% perm / 50% rand | Frozen | Off | `1.000 / 1.000 / 1.000 / 1.000` | `0.525` | `1.000` | `0.520 -> 1.000 -> 1.000` |
| `exp1e` | Conjunction | **100% uniform `[-0.68,0.68]^2`** | Frozen | Off | `0.973 / 0.941 / 0.938 / 0.941` | `0.508` | `1.000` | `0.516 -> 0.934 -> 0.973` |
| `exp1f` | Feature | **100% uniform `[-0.68,0.68]^2`** | Frozen | Off | `1.000 / 0.996 / 0.996 / 0.996` | `0.523` | `1.000` | `0.516 -> 1.000 -> 1.000` |

### Experiment 2 — Passive $\to$ Active Transfer (`N = 4` Feature Search, Pure Zero-Oracle RL)

| Arm | Init | `fovea_*` & `head_answer_*` | `Acc0` | `AccT` | `Hit12` | `Step1` | `AccHit` | `Bnd` | `UniqCells` | `Probe B cos` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp2a_active_cold_start` | Random | Trainable | `0.486` | `0.523` | `0.168` | `1.70` | `0.500` | `0.072` | `2.06` | `-0.495` |
| `exp2b_passive_to_active_frozen_what` | `exp1d` | Frozen | `0.484` | **`0.982`** | **`0.965`** | `1.51` | `1.000` | `0.206` | `3.31` | **`+0.963`** |
| `exp2c_passive_to_active_joint` | `exp1d` | Trainable | `0.508` | **`0.996`** | **`0.971`** | `1.46` | `1.000` | `0.180` | `3.40` | **`+0.972`** |

### Experiment 3 — Supervised 1-Step `Probe B` Capacity (`N = 4` Feature Search, Zero RL)

| Arm | `n_heads` | `W_K, W_V` | TopDown Gain | `N=4` Step-1 `Hit12` | `N=4` Step-1 `cos` | `Probe B cos` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp3a_base_h2_frozen_kv` | `2` | Frozen | Off | **`1.000`** | `0.995` | **`+0.996`** |
| `exp3b_multihead_h4_frozen_kv` | `4` | Frozen | Off | **`1.000`** | `0.997` | `+0.998` |
| `exp3c_learned_kv_h2` | `2` | Learned | Off | **`1.000`** | `0.997` | `+0.997` |
| `exp3d_topdown_gain_h2_frozen_kv` | `2` | Frozen | On | **`1.000`** | `0.997` | `+0.998` |

### Experiment 4 & Experiment 5 — Action Geometry & Pure Epistemic Reward (`N = 4` Conjunction Search, Warm-Started from `exp1e`)

| Arm | `action_mode` | `foveate_reward` | `Acc0` | `AccT` | `Hit12` | `Step1` | `AccHit` | `Bnd` (`>=0.74`) | `UniqCells` | `Probe B cos` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp4a_action_delta` | `delta` | `0.25` | `0.492` | **`0.639`** | **`0.279`** | `2.55` | `0.944` | `0.092` | `4.05` | `+0.030` |
| `exp4b_action_tanh_abs` | `tanh_abs` | `0.25` | `0.484` | `0.633` | `0.230` | `2.06` | `0.966` | **`0.000`** | `4.08` | `-0.187` |
| `exp4c_action_grid64` | `grid64` | `0.25` | `0.479` | `0.588` | `0.180` | `3.57` | `1.000` | `0.010` | **`6.00`** | `-0.335` |
| `exp5a_with_foveate_bonus` | `delta` | `0.25` | `0.525` | `0.613` | `0.242` | `2.52` | `0.984` | `0.074` | `4.02` | `+0.057` |
| `exp5b_pure_epistemic` | `delta` | **`0.00`** | `0.484` | **`0.621`** | `0.221` | `2.19` | `0.965` | `0.120` | `3.51` | `-0.127` |

- Note on `tanh_abs` & `grid64`: squashed Gaussian `tanh_abs` completely eliminated boundary dwelling (`Bnd = 0.000`) while `grid64` visited `6.00 / 6.00` distinct cells per episode (`AccHit = 1.000`). Relative `delta` achieved the highest Conjunction `Hit12` (`0.279`) and `AccT` (`0.639`) in 2200 steps.
- Pure epistemic shaping (`foveate_reward = 0.0`, `exp5b`) matched `0.25` (`0.621` vs. `0.613`), confirming object-presence shaping is unnecessary once Stage-1 babbling calibrates `info_gain`.

---

## End-to-End Two-Stage Zero-Oracle Synthesis (`N = 1, 2, 4, 8`)

Trained end-to-end via [train.py](../../vbjax/app/visual_search/train.py) (`--passive-warmup-steps 1500` uniform random scanpaths in `[-0.68, 0.68]^2` $\to$ `--train-steps 3000 --curriculum 2,4,4 --foveate-reward 0.0 --action-mode delta --freeze-kv 1 --use-topdown-gain 0`):

````carousel
![Feature Search v2 Diagnostics](./v2_feature_eval_diagnostics.png)
<!-- slide -->
![Feature Search v2 Sample Scanpaths (N=4)](./v2_feature_sample_scanpaths.png)
<!-- slide -->
![Conjunction Search v2 Diagnostics](./v2_conjunction_eval_diagnostics.png)
<!-- slide -->
![Conjunction Search v2 Sample Scanpaths (N=4)](./v2_conjunction_sample_scanpaths.png)
````

### Key Takeaways & Next Frontier for Conjunction Search
- **Feature Search (`vsearch_feature_v2`)**: Reached **`99.0%` (`N=2`)**, **`99.8%` (`N=4`)**, and **`96.1%` zero-shot (`N=8`)** accuracy (`Hit12 = 92.6% / 97.5% / 91.4%`, `Probe B = +0.966`, `Probe A = [0.516, 0.484, 1.000, 1.000]`), showing clean parallel pop-out latency (`Step1: 2.23 -> 1.83 -> 1.43 -> 1.38`).
- **Conjunction Search (`vsearch_conjunction_v2`)**: Shows textbook serial latency slope (`Step1: 2.08 -> 2.12 -> 2.45 -> 2.84`) with `AccHit = 92.2%–100.0%` and `Probe A = [0.578, 0.484, 1.000, 1.000]`. Because the `8x8` coarse periphery (`16x16` mean pool) blurs Ring vs. Square hollow contours while keeping all `N` distractors sharing either color or shape, advancing Conjunction `N=4,8` requires either slightly higher peripheral spatial resolution (e.g., `16x16` peripheral pool or center-surround variance channel) or multi-glimpse value/IOR sweeps over all candidate locations.
