# Stage 4 Credit Assignment, Spectro-Temporal sEEG, & Slow Routing Evaluation

**Date:** 2026-12-12  
**Branch:** `review_mhsa_vsearch`  
**Core Protocol Calibration:** Every Stage 4 run enforces the Option B calibration lock (`precision_mode="static_gain"`, `b_node_init=-0.35`, `freeze_conn_mult=True`, `tie_node_bias=True`, `tie_prec_beta=True`), clean control-only `v3` OpenNeuro (`openneuro_9task_targets_v3.npz`, `0` clinical patients, `0` UCLA train/test overlap, `ds003500 conj>feat` unsupervised), and strictly causal `v4` sEEG (`fast16`, `linear_y` readout, `0.0` pre-onset burst leak).

![Stage 4 Credit Assignment, sEEG, Routing, and Unified Core Summary](./stage4_credit_and_representation_summary.png)

---

## Executive Summary

Stage 4 tested three orthogonal circuit upgrades from first principles—paired across individual gates (**Gates 1–3**) and combined into one unified multi-task brain circuit (**Stage 4D**, parking `ds004302`, `ds001715`, `ds000212`, and clinical perturbations):

1. **Gate 1 — Multi-hop Credit Assignment (`stage4a`):**
   - Pairing a bounded subthreshold Naka–Rushton linear slope (**`nr_eps_lin=0.12`**) with a low-rank connectome-harmonic pulvinar hub (**`thal_rank=16`**) under locked `b_node_init=-0.35` eliminates the 2-hop `V1 -> M1` gradient attenuation trap, achieving **`3/3` (100%) saddle escape** on joint 3-task training (`ds003500` **Array-Conjunction AUROC `0.9974 ± 0.0022`**, `2-Back 0.9959`, `Oddball 0.9999`, `pooled_v1_linear_ac_auroc == 0.5000`)—and **`3/3` escape even with zero cortical regional bases** (`region_rank=0`, `33,219` circuit active params, Array-Conjunction `0.9901 ± 0.0035`).
   - On the `2×2` counterfactual volatility benchmark (`N=5` seeds), `+nr_eps_lin + thal_rank` cures **`2/2` Stage 2D `static_gain` saddle collapses (`0/5` vs `2/5`)** and reaches mean NLL **`0.5638 ± 0.0298`** vs Stage 2D `static_gain` (`0.6197 ± 0.0675`) and `dual` (`0.5758 ± 0.0245`). However, **conservatively weighted `df=4` seed-paired `t`-CIs cross 0** (`[-0.1742, +0.0624]`) and `high_disp_stable` NLL remains near chance (**`0.6786 ± 0.0345`** vs `bayes_oracle 0.6249`).
2. **Gate 2 — Causal `v4` sEEG Spectro-Temporal Representation (`stage4b`):**
   - Unlocking `W_K`/`W_V` + adding a `K=4` causal exponential STRF basis (`v4_trainable_kv_tbasis4`) significantly outperforms the untied Stage 2C `v4_static_gain` anchor on `v4` Speech (`top10 r = 0.2470` vs `0.2344`, `df=2 t-CI95 [+0.0010, +0.0242]`, `3/3` seeds), and 3-seed ensembling (`v4_trainable_kv`) reaches **`0.2645`** vs `500 ms` linear TRF (`0.2694`, boot `CI95 [-0.0231, +0.0114]`).
   - **Critical caveat:** vs a parameter-locked `v4_static_gain_tied` control (`0.2433`), adding `+208.4K` `trainable_kv + tbasis4` params yields a non-significant `+0.0037` Speech diff (`[-0.0340, +0.0414]`), Speech remains TRF-collinear (`2-pred ΔR² <= 0`), all decoupled Music-only runs regress below Stage 2C joint training (`0.0777–0.0896` vs `0.1101`), and `pulv16` hurts decoupled Music (`-0.0161` boot vs `trainable_kv_tbasis4`).
3. **Gate 3 — Slow Subspace Routing & HRF-BOLD `Δ_spec` (`stage4c`):**
   - Combining `nr_eps_lin=0.12`, `thal_rank=16`, `use_subspace_routing=True`, and `sustained_kv_mix=0.20` (`hrf_full_pulv16`) solves `ds003500` **Array-Conjunction (`0.9982 ± 0.0031`) inside full 9-task HRF-BOLD training** and lifts zero-leakage `within_UCLA` held-out (`P3 TaskSwitch`/`P5 BART`) `model_bb Δ_spec` from `-0.0521` to **`+0.0525 ± 0.0088`** (`3/3` seeds, exceeding `Shuf-SC` `+0.0183`).
   - **Critical caveats:** Every individual held-out UCLA diagonal correlation (`Task-Switch`, `BART`) stays **negative (`-0.2554` to `-0.0118`)** so positive `Δ_spec` reflects stronger negative off-diagonals against `Stop-Signal` (`+0.53`), while global 9-task `model_bb hold3 Δ_spec` remains `-0.0261`, held-out GLM test cosine remains null (`-0.0985`), and simulated residual FC standard deviation stays **`4.31×`** empirical (`endog noise=0.05` fails to close it). Furthermore, `Zero-SC` confounds connectome removal by zeroing `327,840` frozen harmonic cortical deltas (`46,987` reported active, `46,667` true nonzero-gradient params).
4. **Stage 4D — Unified Core Integration Check (`stage4d`):**
   - On the 6 active core cognitive/BOLD tasks + causal `v4` Speech/Music sEEG (`N=3` seeds `42..44`, `500` steps), `core_stage4_unified` (`583,211` active params) simultaneously solves **6/6 cognitive tasks** (`ds003500 AC = 0.9981 ± 0.0033`, `2-Back = 0.9915`, `Oddball/Stop-Inh/Switch/BART = 1.0000`) and `core_sup3` FC (`0.7608`) plus `within_UCLA model_bb all = +0.1234`.
   - **Unambiguous cross-modal interference trade-off:** `core_static_base` (`334,523` active params) outperforms `core_stage4_unified` on causal `v4` sEEG across `3/3` seeds—Speech Top10 **`0.2400` vs `0.2227`** (`diff = -0.0172`, `df=2 t-CI95 [-0.0283, -0.0062]`, boot `[-0.0301, -0.0046]`) and Music Top10 **`0.1146` vs `0.0925`** (3-seed `core_static_base` Music ensemble `0.1265` beats 500 ms TRF `0.1086`). Simultaneously, `raw_fc_core_hold3` falls (`0.3233 -> 0.2181`).

---

## 1. Phase 0 Equilibrium Calibration & Core Architectural Additions

Four code mechanisms were integrated into [multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py), [trainer.py](../../vbjax/app/multitask/trainer.py), and [run_train.py](../../vbjax/app/multitask/run_train.py):

1. **Resting Equilibrium Discovery (`b_node_init = -0.35` Lock):** Under `precision_mode="static_gain"`, constant `tonic_mod = +0.054` adds directly into membrane drive. Raising `b_node_init` to `-0.20` (`-0.146` net) self-ignites unstimulated `C_anat @ y` loops above `nr_sigma_ac = 0.06` (`rest_max = 0.4617` on 3 nodes; `0.6280` at `-0.28` on Schaefer-100). Locking `b_node_init = -0.35` preserves a quiescent equilibrium (`settle_diff <= 1.8e-5`) across all Stage 4 runs.
2. **Subthreshold Linear Floor (`nr_eps_lin = 0.12`) + Higher-Order Pulvinar Hub (`thal_rank = 16`):** `naka_rushton_n2` adds a bounded smooth floor `(gain * nr_eps_lin) * sig * tanh(x / sig)` (exact `f(0)=0`, small-signal Jacobian `gain * nr_eps_lin`), while TRN-gated connectome-harmonic pulvinar hubs broadcast `[1_N/sqrt(N), E_harm]` across zero-direct-SC hops (`test_double_quiescence_2hop_trap_and_subthreshold_thalamic_rescue`).
3. **Trainable `W_K`/`W_V` (`trainable_kv`) & Causal Exponential STRF Basis (`temporal_basis_k = 4`):** Per-region low-rank updates (`dW_K`, `dW_V`, `dW_strf`) plus causally initialized `geomspace(50, 400, 4) ms` Markovian `e_trace` filters feeding `(Q, K, V)`.
4. **Rule-Gated Subspace Routing (`use_subspace_routing`) & Slow-Head Context (`sustained_kv_mix = 0.20`):** Zero-init (`2 * sigmoid(0) = 1.0`) low-rank sender/receiver/input gates driven by `x_rule`, plus 20% tonic `x_rule` mixing onto slow heads `h >= H // 2` (`e` residual stream preserved identically via `collect_chunk_carries` / `slice_carry_bank`).

---

## 2. Gate 1 (Stage 4A): Multi-Hop Credit Assignment & Counterfactual `2×2`

Source: [gate1_credit_pulvinar.py](../../vbjax/app/multitask/gate1_credit_pulvinar.py), [stage4a_gate1_credit_and_pulvinar.json](./results/stage4a_gate1_credit_and_pulvinar.json).

### 2.1 Part 1A — Joint 3-Task Binding (`N=3` seeds `42..44`, `600` steps, `lr_max=2.5e-3`)

Every run enforces `pooled_v1_linear_ac_auroc == 0.5000` (`453` AC trials per eval).

| Arm | Circuit Params | Escape (`AC>0.85`) | Overall AUROC | SF | AF | Array-Conjunction | 2-Back | Tgt-vs-Lure | Oddball |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage2e baseline_r10_joint3` (dual, ref) | -- | 0/3 | 0.7318 ± 0.0847 | 0.8354 | 0.7982 | 0.6300 ± 0.0612 | 0.9020 | -- | 0.9996 |
| `stage2e fix_a_r10_joint3` (dual, ref) | -- | 1/3 | 0.7576 ± 0.1897 | 0.7741 | 0.8128 | 0.7225 ± 0.1954 | 0.8857 | -- | 0.9983 |
| `jt3_fixa_base_r10` (`static_gain`) | 326,899 | 2/3 | 0.9260 ± 0.1252 | 0.9452 | 0.9166 | 0.8994 ± 0.1652 | 0.9861 | 0.9947 | 1.0000 |
| `jt3_fixa_nrfloor_r10` (`eps=0.12`) | 326,899 | 2/3 | 0.8205 ± 0.2166 | 0.8508 | 0.8779 | 0.8104 ± 0.2292 | 0.8981 | 0.8067 | 0.9999 |
| `jt3_fixa_pulv16_r10` (`thal=16`) | 330,339 | 2/3 | 0.9145 ± 0.1452 | 0.9569 | 0.9103 | 0.8732 ± 0.2093 | 0.9376 | 0.8690 | 0.9997 |
| `jt3_fixa_nrfloor_pulv16_r10` | 330,339 | 3/3 | 0.9992 ± 0.0009 | 1.0000 | 1.0000 | 0.9974 ± 0.0022 | 0.9959 | 0.9965 | 0.9999 |
| `jt3_fixa_nrfloor_pulv16_r0` | 33,219 | 3/3 | 0.9972 ± 0.0018 | 1.0000 | 0.9988 | 0.9901 ± 0.0035 | 0.9862 | 0.9979 | 0.9993 |

- **Synergy vs marginal effects:** Simply changing `stage2e_fix_a_r10` (`dual`, `lr=2e-3`, `AC=0.7225`) to `static_gain` (`lr=2.5e-3`, `jt3_fixa_base_r10`) lifted `AC` to `0.8994` (`2/3` escape). Adding `nr_eps_lin` alone regressed `AC` (`0.8104`) and `thal_rank=16` alone left `seed 42` stuck (`0.6316`). Combining both (`nr_eps_lin=0.12 + thal_rank=16`) reliably solves **`3/3` seeds (`AC = 0.9974`)**—significantly above `stage2e_baseline_r10_joint3` (`+0.3674`, `df=2 t-CI95 [+0.2206, +0.5142]`), though vs `jt3_fixa_base_r10` (`N=3`) the `t`-CI95 includes zero (`+0.0980 [-0.3077, +0.5037]`). Notably, `r0` (`33,219` circuit params) reaches `0.9901` (`3/3`), showing low-rank cortical heterogeneity is not required for 3-task credit assignment.

### 2.2 Part 1B — `2×2` Counterfactual Volatility (`N=5` seeds `42..46`, `1100` steps, `eval_tuples=512`)

| Arm / Baseline | Collapses | Mean NLL | Mean Acc | `high_disp_stable` NLL | 2×2 Int `Δ(-NLL)` | `mean beta_sens` |
|---|---:|---:|---:|---:|---:|---:|
| `probe_only_linear` | -- | 0.6958 | 0.4688 | 0.6958 | 0.0000 | -- |
| `causal_fir` | -- | 0.6626 | 0.6348 | 0.6536 | -0.0100 | -- |
| `bayes_oracle` | -- | 0.5105 | 0.7251 | 0.6249 | +0.4667 | -- |
| `stage2d static_gain` | 2/5 | 0.6197 ± 0.0675 | 0.6152 | 0.6848 | +0.2476 | 0.4017 |
| `stage2d dual` | 0/5 | 0.5758 ± 0.0245 | 0.6939 | 0.6881 | +0.3723 | 0.6725 |
| `cf_static_nrfloor_pulv16` | 0/5 | 0.5638 ± 0.0298 | 0.6967 | 0.6786 | +0.4113 | 0.7302 |
| `cf_static_nrfloor_pulv16_subspace` | 0/5 | 0.5807 ± 0.0448 | 0.6929 | 0.6830 | +0.3436 | 0.6008 |

- **Statistical rigor & failure mode:** Although paired tuple bootstrap (`512` tuples on fixed seeds) gives narrow CIs (`[-0.0622, -0.0497]` for `mean_nll` vs `stage2d static_gain`), conservative **`df=4` `seed_paired_t_ci95` spans zero** (`mean_nll: -0.0559 [-0.1742, +0.0624]`, vs `dual`: `-0.0120 [-0.0690, +0.0451]`). Crucially, `high_disp_stable.nll` stays at chance (`0.6786`; `3/5` seeds >= `0.6931`) because high sensory dispersion + stable context remains an unsolved Bayesian likelihood-weighting problem, not an optimization saddle. In [tasks_counterfactual.py](../../vbjax/app/multitask/tasks_counterfactual.py), `step_with_precision_trace_or_clamp` now raises an explicit `ValueError` if invoked with Stage 4 extensions (note Stage 4A used `rollout_multitask`).

---

## 3. Gate 2 (Stage 4B): Causal `v4` sEEG Spectro-Temporal Representation

Source: [gate2_seeg_strf.py](../../vbjax/app/multitask/gate2_seeg_strf.py), [stage4b_gate2_seeg_strf.json](./results/stage4b_gate2_seeg_strf.json). All runs score the unseen 5-patient cohort strictly via `scoring.score_seeg` (`warmup_steps=20`, fixed coverage masks, `fast16`, `linear_y`).

### 3.1 Decoupled Speech-Only (`N=3`, `400` steps)

| Model / Baseline | Top10 `r` | Top10 `R²` | 3-Seed Ens | Aud `r` | Covered `r` | `y_ridge100` Top10 | Δ vs `TRF` (`0.2694`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `linear_lag0_fast16` | 0.1773 | +0.0376 | -- | 0.1200 | 0.0273 | -- | -0.0921 |
| `linear_trf500ms_fast16` | 0.2694 | +0.0882 | -- | 0.1943 | 0.0437 | -- | 0.0000 |
| `stage2c_v4_static_gain` (joint) | 0.2344 ± 0.0030 | +0.0582 | -- | 0.1547 ± 0.0031 | 0.0399 | 0.2407 | -0.0350 |
| `v4_static_gain_tied` (`334.5k` act) | 0.2433 ± 0.0146 | +0.0557 | 0.2591 | 0.1667 ± 0.0072 | 0.0410 | 0.2483 | -0.0261 |
| `v4_trainable_kv` (`514.7k` act) | 0.2452 ± 0.0083 | +0.0564 | 0.2645 | 0.1621 ± 0.0090 | 0.0405 | 0.2495 | -0.0242 |
| `v4_tbasis4` (`362.7k` act) | 0.2441 ± 0.0064 | +0.0594 | 0.2596 | 0.1662 ± 0.0064 | 0.0431 | 0.2436 | -0.0253 |
| `v4_trainable_kv_tbasis4` (`542.9k`) | 0.2470 ± 0.0036 | +0.0541 | 0.2577 | 0.1669 ± 0.0024 | 0.0387 | 0.2500 | -0.0224 |
| `v4_trainable_kv_tbasis4_pulv16` | 0.2419 ± 0.0090 | +0.0603 | 0.2595 | 0.1693 ± 0.0054 | 0.0409 | 0.2462 | -0.0274 |

### 3.2 Decoupled Music-Only (`N=3`, `400` steps)

| Model / Baseline | Top10 `r` | Top10 `R²` | 3-Seed Ens | Aud `r` | Covered `r` | `y_ridge100` Top10 | Δ vs `TRF` (`0.1086`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `linear_trf500ms_fast16` | 0.1086 | -0.0907 | -- | 0.0737 | 0.0224 | -- | 0.0000 |
| `stage2c_v4_static_gain` (joint) | 0.1101 ± 0.0098 | +0.0262 | -- | 0.0732 ± 0.0181 | 0.0135 | 0.0960 | +0.0016 |
| `v4_static_gain_tied` | 0.0841 ± 0.0048 | +0.0045 | 0.0911 | 0.0523 ± 0.0037 | 0.0165 | 0.0869 | -0.0245 |
| `v4_trainable_kv` | 0.0796 ± 0.0043 | -0.0067 | 0.0939 | 0.0548 ± 0.0054 | 0.0151 | 0.0826 | -0.0290 |
| `v4_tbasis4` | 0.0879 ± 0.0141 | +0.0009 | 0.1029 | 0.0573 ± 0.0022 | 0.0185 | 0.0921 | -0.0206 |
| `v4_trainable_kv_tbasis4` | 0.0896 ± 0.0148 | -0.0047 | 0.1036 | 0.0629 ± 0.0049 | 0.0180 | 0.0919 | -0.0190 |
| `v4_trainable_kv_tbasis4_pulv16` | 0.0777 ± 0.0128 | -0.0184 | 0.0875 | 0.0489 ± 0.0082 | 0.0126 | 0.0813 | -0.0309 |

- **Matched control & TRF residual decomposition:** Although `v4_trainable_kv_tbasis4` beats `stage2c_v4_static_gain` on Speech (`+0.0126`, `t-CI95 [+0.0010, +0.0242]`), Stage 2C used untied biases/coupling (`343,172` active); against parameter-locked `v4_static_gain_tied` (`0.2433`), adding `+208.4K` params gives a null Speech difference (`+0.0037 [-0.0340, +0.0414]`). In `residual_to_trf_fast16`, Speech `[TRF + CT-MHSA]` 2-predictor ridge achieves **`ΔR² <= 0` on all 5 arms** (`-0.0021` to `-0.0177` Top10; strictly TRF-collinear). On Music, raw TRF suffers negative `R²` (`-0.0907`); scalar 1-predictor recalibration lifts `R²` to `-0.0460`, and `[TRF + v4_tbasis4]` adds shrinkage regularization (`r = +0.1235`, `Δr = +0.0150 [+0.0018, +0.0285]`, `R² = -0.0164`, `ΔR² = +0.0296 [+0.0108, +0.0540]`), though all `native_hga` predictions correlate negatively with TRF residuals (`-0.0412` to `-0.0565`). Decoupled Music-only training also overfits low-SNR music (`0.0777–0.0896`) relative to zero-shot Speech->Music transfer (`0.1142–0.1203`), and `pulv16` hurts Music (`-0.0161` boot `[-0.0280, -0.0035]`).

---

## 4. Gate 3 (Stage 4C): Slow Routing & Zero-Leakage HRF-BOLD Specificity

Source: [gate3_bold_routing.py](../../vbjax/app/multitask/gate3_bold_routing.py), [stage4c_gate3_bold_routing.json](./results/stage4c_gate3_bold_routing.json). Backbones `emp_bb_sup6`, `sim_bb_sup6`, and `z_sim_bb_sup6` average strictly over the 6 supervised tasks (`SUP_IDX`, zero holdout leakage).

| Arm / Control (`N=3` except `s42` refs) | Raw Sup6 FC | Raw Hold3 FC | `model_bb Hold3` `Δ_spec` | `model_bb UCLA All` `Δ_spec` | `model_bb UCLA Hold2` `Δ_spec` | `emp_bb UCLA Hold2` `Δ_spec` | `ds003500 AC` | Held GLM Cos | `sim/emp` Std Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1b_hrf_locked_real` (`s42`) | 0.4815 | 0.2864 | -0.0157 | +0.0290 | +0.0537 | -0.0053 | 0.3995 | -0.0313 | 2.2747× |
| `hrf_static_conj_base` | 0.5040 | 0.4301 | -0.0305 | -0.0073 | -0.0521 | -0.1032 | 0.6190 | -0.0447 | 2.8855× |
| `hrf_subspace_sustained` | 0.6311 | 0.2977 | -0.0426 | +0.0856 | -0.0005 | -0.0320 | 0.9683 | -0.0807 | 4.1647× |
| **`hrf_full_pulv16`** (`374.8k` act) | 0.6715 | 0.2763 | -0.0261 | +0.1297 | +0.0525 | +0.0313 | 0.9982 | -0.0985 | 4.3121× |
| `hrf_full_pulv16_endog` (`noise=0.05`) | 0.6640 | 0.3510 | -0.0168 | +0.1293 | +0.0317 | +0.0053 | 0.9921 | -0.0433 | 3.9913× |
| `Shuf-SC` (`pulv16 s42`) | 0.6702 | 0.2025 | -0.0197 | +0.1413 | +0.0183 | -0.0008 | 0.9974 | +0.0638 | 4.3026× |
| `Zero-SC` (`pulv16 s42*`) | -0.0083 | -0.0241 | +0.0107 | +0.0451 | +0.0607 | +0.0584 | 0.5132 | +0.0966 | 2.9437× |

- **What improved & what did not:**
  1. `hrf_full_pulv16` solves joint 9-task `ds003500 Array-Conjunction` (**`0.9982 ± 0.0031`** vs base `0.6190`, `+0.3792`, `df=2 t-CI95 [+0.0902, +0.6682]`, `3/3` seeds), lifts supervised GLM test cos (`0.5261`, `endog=0.5687` CI `[+0.0343, +0.2724]`), and turns `within_UCLA hold2 Δ_spec` positive across `3/3` seeds (`+0.0525 ± 0.0088` `model_bb`, `CI95 [+0.0090, +0.2002]`; `+0.0313` `emp_bb`; `+0.0665` `zscore_bb`), beating `Shuf-SC` on `raw_fc_hold3` (`0.2987` vs `0.2025`) and `within_UCLA hold2` (`+0.0568` vs `+0.0183`).
  2. **Diagonal sign audit (critical qualification):** Across all `3/3` seeds of `hrf_full_pulv16`, `Stop-Signal` `model_bb` diagonal is `+0.5149` to `+0.5436`, whereas **all `6/6` held-out UCLA diagonals are negative** (`Task-Switch`: `[-0.2359, -0.0118, -0.0939]`, `BART`: `[-0.101, -0.1401, -0.2554]`). Thus positive `within_UCLA_hold2_delta_spec` is driven by more-negative off-diagonal cross-correlations (e.g., against `Stop-Signal`), NOT positive held-out diagonal pattern reconstruction. Global `model_bb hold3 Δ_spec` stays `-0.0261` (`0/3` top-1), `raw_fc_hold3` drops (`0.4301 -> 0.2763`), held-out GLM cos stays `-0.0985`, and residual FC diff std stays `4.31×` empirical (`0.3018` vs `0.0700`). Note also `Zero-SC` confounds connectome removal by zeroing `327,840` frozen harmonic cortical deltas (`46,987` reported active; `46,667` true nonzero-gradient params after subtracting `320` unused pulvinar harmonic columns), yet still outscores `Real-SC` on `model_bb hold3` (`+0.0107`) and held-out GLM (`+0.0966`).

---

## 5. Stage 4D: Unified Core Triad Integration Check

Source: [stage4d_unified_core.py](../../vbjax/app/multitask/stage4d_unified_core.py), [stage4d_unified_core_triad.json](./results/stage4d_unified_core_triad.json). Trains `6` active core OpenNeuro tasks (`ds000116 [held]`, `ds000148`, `ds003500`, UCLA `P1 StopSignal`, `P3 TaskSwitch [held]`, `P5 BART [held]`) jointly with causal `v4` Speech & Music sEEG (`fast16`, `linear_y`), while `P2 ds004302`, `P4 ds001715`, and `P6 ds000212` are cleanly parked (`w=0.0`, zero training gradient or evaluation presence).

| Metric | `core_static_base` (`334,523` act) | `core_stage4_unified` (`583,211` act) | Paired Diff (`df=2` `t-CI95`, improved) |
|---|---:|---:|---|
| `ds003500` Overall (`b256`) | 0.7884 ± 0.1536 | 0.9995 ± 0.0009 | +0.2111 [-0.1696, +0.5918] (3/3) |
| **`ds003500` Array-Conjunction (`b256`)** | 0.7261 ± 0.1824 | **0.9981 ± 0.0033** | +0.2720 [-0.1763, +0.7202] (3/3) |
| `ds000148` 2-Back AUROC / Tgt-Lure | 0.9217 / 0.8438 | **0.9915 / 0.9984** | +0.0698 [-0.1465, +0.2861] (3/3) |
| `ds000116` Oddball / `P1 Stop` Post-Inh | 0.9303 / 0.9153 | **1.0000 / 1.0000** | +0.0697 / +0.0847 |
| Core `raw_fc_sup3` / `raw_fc_hold3` | 0.5945 / 0.3233 | 0.7608 / **0.2181** | +0.1663 [+0.0822, +0.2503] / -0.1052 [-0.1454, -0.0650] |
| `model_bb` `within_UCLA All` / `Hold2` | +0.0201 / +0.0107 | +0.1234 / +0.0709 | All: +0.1032 [+0.0407, +0.1658] (3/3) |
| `model_bb` `within_UCLA 2×2` (`P3/P5`) | -0.0157 | -0.0149 | +0.0009 [-0.1078, +0.1096] (1/3) |
| **Causal `v4` Speech Top10 `r`** (`Aud`) | **0.2400** (0.1621) | 0.2227 (0.1461) | **-0.0172 [-0.0283, -0.0062] (0/3)** |
| **Causal `v4` Music Top10 `r`** (`Aud`) | **0.1146** (0.0850) | 0.0925 (0.0677) | -0.0220 boot [-0.0382, -0.0056] (0/3) |

**Scientific Synthesis of Stage 4D:**
Stage 4D proves that the same dynamical model family can solve all six active cognitive paradigms (with zero retinotopic shortcuts) while jointly fitting HRF-BOLD and causal 40 Hz sEEG—and sharply exposes the next bottleneck: combining `+248.7K` parameters (`pulv16 + sustained_kv_mix=0.20 + subspace_routing + trainable_kv + tbasis4`) across all shared heads **helps slow cognition/BOLD while regressing fast 40 Hz sEEG** (`-0.0172` Speech, `-0.0220` Music; mirrored by post-hoc `y_ridge100` `0.2442 -> 0.2241` Speech, `0.0996 -> 0.0743` Music). Conversely, joint OpenNeuro + sEEG training under plain `core_static_base` (`334.5K` active) avoids Music overfitting (`0.1146` vs Gate 2 decoupled `0.084–0.090`; 3-seed ensemble `0.1265` beats TRF `0.1086`). Notice also that all `6/6` Stage 4D `within_UCLA` held-out diagonals remain negative (`2×2 Δ_spec = -0.0149`), and held-out GLM cos variance spans sign flips across seeds (`+0.1249 ± 0.2639`). Partitioning fast auditory heads (`trainable_kv + temporal_basis_k`, `sustained_kv_mix=0.0`, pulvinar excluded from fast A1 readout) from slow cognitive/pulvinar broadcast heads directly addresses this interference trade-off in Stage 5.

---

## 6. Verification Ledger & Key Limitations

1. **Test suites:** Unit, shortcut, causality, equilibrium, zero-leakage, and checkpoint tests pass across `test_multitask_*.py`, `test_gate1_credit_pulvinar.py`, `test_gate2_seeg_strf.py`, `test_gate3_bold_routing.py`, and `test_stage4d_unified_core.py` (with `pytest-benchmark` benchmarks skipped by default).
2. **Calibration & accounting nuances:** Anchor baselines from Stage 2C/2D used untied `prec_log_beta` / `b_node` (`+6.4k` in 2C; `+99` in 2D); Gate 1 Part 1A used `lr_max=2.5e-3` under `static_gain` vs Stage 2E `2.0e-3` under `dual`; enabling 14 low-rank tensors dilutes `_basis_reg` (`mean` over leaves) slightly relative to 8 leaves; in `use_subspace_routing`, `W_sub_*_a` is globally tied while only `_b` receives low-rank regional bases (`+30.7k`).
3. **Privacy & Colab hygiene:** All four result JSONs passed strict `allow_nan=False` serialization and `0`-hit privacy regex verification, and `colab sessions` confirmed `0` active Colab runtimes at completion of every gate (`c1-credit`, `c2-seeg`, `c3-bold`, `c4-unified`).
