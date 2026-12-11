# Stage 0–2 Multi-Task CT-MHSA Validation Campaign: Full Audit-Grade Synthesis

**Date:** 2026-12-11  
**Branch:** `review_mhsa_vsearch` (commits `4ad08d4` → `489dc81` → `a8e98e1` → `190f383` → `6a6b13c` → `6aa13f5` → `07f5a6b`)  
**Supersedes:** [`261210-unified-11task-audit.md`](261210-unified-11task-audit.md) (pre-fix prototype audit)  
**Primary Result Artifacts (all figures and tables auto-generated directly from committed JSONs):**
- [`results/stage0_data_contract_audit.json`](results/stage0_data_contract_audit.json) (commit `a8e98e1`)
- [`results/stage0c_seeg_diagnostics.json`](results/stage0c_seeg_diagnostics.json) (commit `190f383`)
- [`results/stage1b_hrf_bold_transfer.json`](results/stage1b_hrf_bold_transfer.json) (commit `6aa13f5`)
- [`results/stage2a_seeg_ladder_and_orion.json`](results/stage2a_seeg_ladder_and_orion.json) (commit `07f5a6b`)

---

## Executive Summary & Gate Scorecard

Following three independent adversarial reviews of the initial unified 11-task prototype (`4bb9f2b`, retracted in `4ad08d4`) and a comprehensive measurement audit (`2026-12-10`), we halted the planned unified retrain and executed a five-step, falsifiable measurement-validation campaign spanning **Stage 0A/0B** (code & data-contract remediation), **Stage 0C** (zero-GPU sEEG diagnostics & causality audit), **Stage 1A/1B** (differentiable HRF/Balloon–Windkessel BOLD forward operator & held-out BOLD transfer), and **Stage 2A/2B** (decoupled Speech/Music sEEG ladder & multi-seed Orion precision ablation with circuit-internal static-clamp controls).

**Bottom line:** Every infrastructure, leakage, and estimator defect is now resolved and regression-tested (`48/48` pytest passing), and three major scientific hypotheses have been **cleanly falsified** under leak-free, apples-to-apples protocols:
1. **Zero-shot task-specific HRF-BOLD FC & GLM transfer (`FAIL_DROP_TASK_SPECIFIC_FC`, `6aa13f5`):** Even with strong held-out behavioral generalization (`0.9973–1.0000` AUROC on Oddball, Task-Switch, and BART) and a confirmed human within-UCLA residual FC ceiling (`Δ_spec = +0.8848`, `3/3` top-1), the HRF-convolved circuit achieves held-out raw FC `r = 0.2864` (Fisher-$z$ gain **`-1.2099`** vs. zero-circuit `LOTO_mean_FC = 0.9006`), within-UCLA held-out residual `Δ_spec = -0.0053`, and held-out GLM cosine **`-0.0313`** (worse than `LOTO_mean_GLM = +0.2175` and shuffled-SC `+0.2370`).
2. **Whole-brain circuit outperforming a 500 ms causal linear TRF or predicting TRF residuals on Speech sEEG (`PARTIAL_PASS_GAP_HALVED_BELOW_TRF_NO_RESIDUAL_GAIN`, `07f5a6b`):** Decoupling from OpenNeuro lifts unseen Speech Top10 `r` from `0.1843` → `0.2410 ± 0.0130` (best `s43 = 0.2548`, clearing the `>= 0.230` bar), and `linear_y` improves calibration (`+0.0232` Speech R², `+0.0148` Music R²; beating TRF on Music R² `+0.0339` vs. `-0.0920`), yet the best circuit still trails `linear_trf500ms_fast16` (`0.2753`) by **`-0.0205`** (`[-0.0369, -0.0033]`), real vs. shuffled SC is indistinguishable on Top10, and Residual-to-TRF fails on **`28/28`** tests.
3. **Online dynamic Orion precision gating (`dual` vs. `none`) improving sEEG encoding (`CONFOUNDED_STATIC_GAIN_EFFECT_BEATS_NONE_FAILS_STATIC_CLAMP`, `07f5a6b`):** Although `dual` beats `none` on `3/3` seeds (`+0.0186` Speech Top10, `+0.0241` Music Top10), replacing `gate(t)` and `tonic(t)` inside `multitask_step` with their train-calibrated per-parcel constants (`gate ≈ 0.67–0.72`, `tonic ≈ 0.054`) **strictly beats dynamic `dual` on `3/3` seeds across every subset and metric** (Speech Top10 `0.2471` vs. `0.2410`, Covered `0.0470` > TRF `0.0454`, Music Top10 `0.1284` vs. `0.1201`).

![Stage 0–2 Multi-Task CT-MHSA Validation Summary](stage0_stage2_validation_summary.png)

### One-Glance Validation Gate Scorecard

| Stage | Commit | Primary Test / Question | Key Quantitative Result | Gate Verdict |
|---|---|---|---|---|
| **Stage 0A** | `489dc81` | Close `loss_4302` bypass, holdout invariance, zero-SC `active_total`, within-run FC, canonical `scoring.py` | `29/29` tests passing; bitwise-identical holdout parameter updates; fixed-mask `score_seeg` | **PASS** |
| **Stage 0B (v3 Contract)** | `a8e98e1` | Unified control-only UCLA split & MusicGen boundary purge | `124` controls (`86/38`), `0` overlap (was `61`), `0` patients, `0` aliases; 4 leak frames purged | **PASS** |
| **Stage 0B (`ds003500`)** | `a8e98e1` | Audit `conj>feat` negative split-half (`-0.5685`) | 200 paired run-balanced splits: `mean r = -0.1933` (`0.0% > 0.30`); within-run `Arr>Sng = +0.9658` | **DROP FROM SUPERVISION** |
| **Stage 0B (Clinical Gate)** | `a8e98e1` | Empirical `sh50 r > 0.30` reliability across 60 clinical contrasts | Only **`8 / 60`** pass (`5` GLM, `3` FC); `0/12` P1 Stop-Signal, `0/12` ADHD, `0/7` AVH±, `0/3` ASD | **RESTRICT STAGE 3 TO 8/60** |
| **Stage 0B (Human FC)** | `a8e98e1` | Confirm genuine human task-specific FC exists on clean v3 | Global 9×9 residual `Δ_spec = +0.7903` (`9/9`); Within-UCLA 3×3 **`Δ_spec = +0.8848`** (`3/3`) | **CEILING CONFIRMED** |
| **Stage 0C (sEEG Diag)** | `190f383` | Common-mask MSE, frozen probes (A–F), residual-to-TRF, causality | MSE gap shrank 5× (`0.1370 → 0.0262`); `y64` `+0.0331` ≠ TRF; `76.98%` TRF energy at `25–150 ms`; `1.73%` `resample_poly` leak | **DIAGNOSED (FIX RESAMPLING)** |
| **Stage 1A (BOLD Ops)** | `6a6b13c` | Differentiable causal HRF & Friston BW, parameter locks, P300 clock | `112.60 / 98.69 dB` 5 Hz atten; `0.0051% / 0.0034%` FD grad err; `0.23%` BW `dt`-halving; `48/48` pytest | **PASS** |
| **Stage 1B (BOLD Transfer)** | `6aa13f5` | Zero-shot HRF-FC & GLM transfer across 4 locked arms (Colab L4) | Held-out FC `0.2864` vs. LOTO `0.9006` (Fisher-$z$ `-1.2099`); UCLA `Δ_spec = -0.0053`; HO GLM `-0.0313` | **`FAIL_DROP_TASK_SPECIFIC_FC`** |
| **Stage 2A (sEEG Ladder)** | `07f5a6b` | Decoupled `fast16` Speech/Music (`scalar` vs. `linear_y` vs. Shuf-SC) | Speech Top10 `0.2410 ± 0.0130` (best `0.2548`, `-0.0205` vs. TRF); Music R² `+0.0339` > TRF `-0.0920`; `0/28` residual ΔR² | **PARTIAL PASS (BELOW TRF)** |
| **Stage 2B (Orion `dual`)** | `07f5a6b` | Multi-seed (`N=3`) `dual` vs. `none` vs. train-calibrated static clamp | `dual > none` on `3/3` seeds, but **`static_clamp > dual` on `3/3` seeds** across every subset & metric | **CONFOUNDED (STATIC GAIN)** |
| **Stage 3 (Clinical)** | — | Full unified retrain & clinical perturbation claims | Blocked by Stage 1B failure + Stage 2B confound + `8/60` empirical clinical ceiling | **HOLD / DO NOT CLAIM** |

---

## Section 1 — Infrastructure & Data-Contract Remediation (Stage 0A & 0B)

### 1.1 Code & Estimator Fixes (Stage 0A, commit `489dc81`)

Before collecting any new GPU measurements, we closed every repo-level leakage, parameter-counting, and scoring-estimand bug identified in the post-`4ad08d4` audit (`29/29` tests passing at `489dc81`; `48/48` after Stage 1A):

1. **Closed `loss_4302` neural-supervision bypass & added per-task holdouts (`vbjax/app/multitask/trainer.py`, `run_train.py`):** Previously, `supervise_openneuro_brain=False` did not gate `loss_4302` (leaving P2 fMRI supervised in "behavior-only" mode), and zeroing `w_4302` silently skipped evaluation. We separated `train_beh`, `train_neural`, and `eval` masks, added `--holdout-neural-tasks`, and enforced bitwise-identical parameter updates under randomized held-out neural targets in `test_multitask_trainer.py`.
2. **Fixed parameter accounting & microbatch state slicing (`trainer.py`, `multitask_ct_mhsa.py`):** Fixed `count_trainable_params()["active_total"]` when structural connectome edges are zeroed (correctly excluding inactive `conn_log_mult` entries), and fixed `slice_carry_bank` to slice per-microbatch `step` counters rather than broadcasting a stale global index.
3. **Completed train vs. test GLM logging & fixed within-run FC (`trainer.py`, `scoring.py`):** Added full `train_glm_*_cos` / `test_glm_*_cos` parity on P1, P2, and P5, and replaced flattened `(T*B, N)` FC computation (which mixed across-trial condition mean shifts into covariance) with `compute_within_run_fc` (per-run correlation averaged across runs).
4. **Canonical fixed-mask adversarial scoring harness (`vbjax/app/multitask/scoring.py`, `test_multitask_scoring.py`):** Implemented one shared `score_seeg` / `score_seeg_baselines` evaluator reporting `r`, unweighted `mse`, contact-`weighted_mse`, `r2_pooled` ($1 - \text{SSE}/\text{SST}$), and `r2_mean_parcel` over five explicitly named parcel masks: `covered`, `top10`, `covered_minus_top10` (replacing the mislabeled "non-auditory" complement), true anatomical `auditory` (`AUDITORY_TEMPORAL_NODES`), and true anatomical `non_auditory_anat`.

### 1.2 Clean `v3` Data Contract & Bundle Provenance (Stage 0B, commit `a8e98e1`)

Two clean, strictly anonymized `v3` aggregate bundles were built and verified (`stage0_data_contract_audit.json`):

| Contract Dimension | Pre-Fix `v2` Defect | Clean `v3` Verified State |
|---|---|---|
| **UCLA `ds000030` control split** | Independent per-task splits with **`61`** overlapping controls across P1/P3/P5 | Single stratified 70/30 split (`seed=2026030`): **`124`** unique controls → **`86` train / `38` test**, **`0`** cross-task overlap |
| **Clinical patient leakage** | Pooled all-diagnosis UCLA maps (`~50%` patients in early baseline) | **`0`** patients in all baseline train/test targets |
| **P1 Stop-Signal aliasing** | `2` train=test aliases (`d30_glm_unsucc_succ`, `d30_glm_go_base`, `r = 1.0000`) | **`0`** aliases; true split-half `unsucc_succ r = +0.7625`, `go_base = +0.9669`, `stop_go = +0.9473` |
| **UCLA per-task counts (train/test)** | Misaligned cohorts | P1 Stop-Signal `83/35`; P3 Task-Switch GLM `79/35`, FC `84/37`; P5 BART `80/35` |
| **MusicGen predictive target** | Mislabeled as 500 ms 12-bin chroma; shifted before split (4-frame boundary leak) | Relabeled `musicgen_small_16pc_codebook_lead100ms_4bins_purged` (`16`-PC codebook, `100 ms` / `4` bins ahead); **`4`** train & **`4`** val boundary frames purged |
| **MusicGen direct-input baselines (`w0=20`)** | Unmatched to trainer warmup | Static copy `0.1212`; zero-lag ridge `fast16 = 0.2722`, `full32 = 0.2827`; 500 ms causal FIR `fast16 = 0.3446`, `full32 = 0.3405` |
| **`v3` OpenNeuro Bundle SHA-256** | — | `openneuro_9task_targets_v3.npz` (`71` arrays): `2f262b6ee084886e…` |
| **`v3` sEEG Bundle SHA-256** | — | `seeg_3cond_musicgen_anon_epochs_v3.npz` (`46` arrays): `580f4bda2e8846e9…` |

### 1.3 Root Cause of `ds003500 conj>feat` Negative Reliability → Dropped

Auditing per-subject runs of `ds003500` (`N = 26` healthy participants; `25` complete 3-of-3 run pairs) established that the `-0.5685` split-half anti-correlation is **not** a sign typo or single-subject outlier, but a **run-level preprocessing mismatch**: each run is independently $z$-scored across time before GLM estimation, so subtracting raw across-run `Conj_task_on − Feat_task_on` betas removes any within-run baseline and leaves between-run SNR/scaling noise:

| `ds003500` Contrast Variant | Subjects (`tr/te`) | Orig 70/30 `r` | 200× 50/50 Mean `r` ± SD | 5th–95th Pct | `% > 0.30` | Status |
|---|---:|---:|---:|---:|---:|---|
| Participant-paired run-balanced `Conj>Feat` (all) | 26 (18/8) | -0.5560 | **-0.1933** ± 0.1341 | [-0.4384, +0.0330] | 0.0% | **DROP** |
| Complete 3-of-3 pairs `Conj>Feat` | 25 (17/8) | -0.5944 | -0.2572 ± 0.1354 | [-0.4854, -0.0473] | 0.0% | **DROP** |
| Within-run positive control `Array>Single` | 26 (18/8) | +0.9614 | **+0.9658** ± 0.0079 | [+0.9515, +0.9763] | 100.0% | **KEEP** |
| Exploratory within-run double-diff `Conj19Sel[A-S] - Feat19Sel[A-S]` | 25 (17/8) | +0.2263 | +0.4142 ± 0.1347 | [+0.1656, +0.6192] | 80.5% | Exploratory only |

**Action taken:** `d3500_glm_conj_feat` is dropped from confirmatory supervision by default (`--supervise-d3500-conj-feat` defaults to `False` in Stage 1A/1B).

### 1.4 Empirical Clinical Reliability Gate (`sh50 mean r > 0.30`): Only `8 / 60` Pass

Before attempting any Stage 3 clinical modeling, we audited 200 random 50/50 split-halves across all **`60`** empirical patient-minus-control contrasts across P1, P2, P3, P5, and P6. Only **`8 / 60`** contrasts (`5` GLM, `3` FC) clear the minimum empirical reliability bar (`sh50 mean r > 0.30`):

| Pilot | Comparison | Contrast | `n_clin / n_ctrl` | 50/50 Mean `r` | SD | `% > 0.30` | Spearman–Brown `r` |
|---|---|---|---:|---:|---:|---:|---:|
| `p3_ds000030_taskswitch` | `SCHZ_minus_CTRL` | `glm_sw_ns` | 42 / 114 | **+0.4799** | 0.1216 | 90.5% | +0.6485 |
| `p3_ds000030_taskswitch` | `SCHZ_minus_CTRL` | `fc` | 49 / 121 | **+0.3868** | 0.0578 | 92.5% | +0.5578 |
| `p5_ds000030_bart` | `SCHZ_minus_CTRL` | `fc` | 29 / 115 | **+0.3861** | 0.0583 | 92.5% | +0.5572 |
| `p2_ds004302_avh_speech` | `AVHm_minus_HC` | `fc` | 23 / 25 | **+0.3538** | 0.0527 | 86.0% | +0.5227 |
| `p3_ds000030_taskswitch` | `BIPOLAR_minus_CTRL` | `glm_incong_cong` | 39 / 114 | **+0.3274** | 0.1434 | 57.5% | +0.4933 |
| `p5_ds000030_bart` | `BIPOLAR_minus_CTRL` | `glm_risk_param` | 41 / 115 | **+0.3132** | 0.1306 | 62.5% | +0.4771 |
| `p3_ds000030_taskswitch` | `SCHZ_minus_CTRL` | `glm_incong_cong` | 42 / 114 | **+0.3117** | 0.1513 | 55.0% | +0.4753 |
| `p2_ds004302_avh_speech` | `AVHp_minus_HC` | `sent_gt_rev` | 23 / 25 | **+0.3076** | 0.1269 | 55.0% | +0.4705 |

**Critical negative disclosures on failing cohorts:**
- **P1 Stop-Signal (`ds000030`):** **`0 / 12`** contrasts pass (highest: `SCHZ-CTRL fc = +0.2578`, `ADHD-CTRL glm_stop_go = +0.2416`).
- **P6 ASD Theory-of-Mind (`ds000212`):** **`0 / 3`** contrasts pass (`dis_acc_int_harm = +0.1532`, `dis_harm_neutral = -0.0499`, `fb_belief_photo = -0.0954`).
- **ADHD (`ds000030` across P1/P3/P5):** **`0 / 12`** contrasts pass (`max = +0.2416`).
- **P2 AVH specificity (`AVH+ vs. AVH-`):** **`0 / 7`** contrasts pass (`max = +0.1237`).

Any future clinical modeling claiming to fit P1 Stop-Signal, P6 ASD, ADHD, or `AVH+ vs. AVH-` maps on these datasets would be fitting empirical noise.

### 1.5 Human Residual FC Task Fingerprint (Clean `v3`, 0% UCLA Overlap)

To verify that a genuine, non-trivial task-specific FC signal actually exists in human fMRI once the massive shared backbone (`LOTO_mean_FC = 0.8723`) is removed, we computed both the global 9×9 and within-study UCLA 3×3 residual FC fingerprints (`4,950` upper-triangle edges, zero overlapping UCLA controls):

| Empirical Human FC Metric (`v3`, Train → Test) | Diagonal Mean `r` | Off-Diagonal Mean `r` | Specificity `Δ_spec` | Top-1 ID Accuracy |
|---|---:|---:|---:|---:|
| Global 9×9 Raw Pearson FC | +0.9419 | +0.7956 | +0.1463 | 9/9 (100%) |
| Global 9×9 Residual FC (minus 9-task train backbone) | **+0.7084** | -0.0819 | **+0.7903** | **9/9 (100%)** |
| Global 9×9 Residual FC (minus LOTO train backbone) | +0.7565 | -0.0879 | +0.8443 | 9/9 (100%) |
| **Within-UCLA 3×3 Residual FC (raw, same scanner, 0% overlap)** | **+0.5878** | **-0.2970** | **+0.8848** | **3/3 (100%)** |
| Within-UCLA 3×3 Residual FC (Fisher-$z$) | +0.5911 | -0.2981 | +0.8892 | 3/3 (100%) |

Per-task within-UCLA residual diagonals are strongly positive across all three tasks (`Stop-Signal +0.5938`, `Task-Switch +0.6695`, `BART +0.5001`). Thus, the Stage 1B failure below **cannot** be excused as an absence of human signal: human task-specific FC is strong even within a single scanner/pipeline with disjoint subjects (`Δ_spec = +0.8848`).

---

## Section 2 — Zero-GPU sEEG Diagnostics & Causality Audit (Stage 0C, commit `190f383`)

Before spending GPU time retraining sEEG models, we evaluated all pre-fix checkpoints and matched linear baselines under the canonical fixed-mask `score_seeg` harness (`w0 = 20` bins = `500 ms`; Speech `91/23` epochs, Music `92/23` epochs; `72` covered, `10` train-selected Top10, `8` anatomical auditory parcels) on `seeg_3cond_musicgen_anon_epochs_v3.npz`.

### 2.1 Unified Fixed-Mask Re-Scoring & 5× Shrinkage of the Historical MSE Gap

| Model / Baseline (Unseen Cohort, `w0=20`) | Sp Top10 `r` | Sp Top10 $R^2$ | Sp Aud `r` | Sp Cov `r` | Sp Cov wMSE | Sp Cov $R^2$ | Mu Top10 `r` | Mu Top10 $R^2$ | Mu Cov wMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero predictor | +0.0000 | -0.0051 | +0.0000 | +0.0000 | 0.9696 | -0.0100 | +0.0000 | -0.0086 | 0.9398 |
| Train-mean predictor | +0.0000 | -0.0052 | +0.0000 | +0.0000 | 0.9697 | -0.0101 | +0.0000 | -0.0085 | 0.9399 |
| Linear lag-0 (`fast16`) | +0.1850 | +0.0410 | +0.1262 | +0.0293 | 0.9633 | -0.0040 | +0.0109 | +0.0052 | 0.9416 |
| Linear 500 ms TRF (`fast16`) | +0.2753 | +0.0924 | +0.1991 | +0.0454 | 0.9558 | +0.0032 | +0.1122 | -0.0920 | 0.9702 |
| Linear lag-0 (`full32`) | +0.1657 | -0.0715 | +0.1089 | +0.0205 | 1.0070 | -0.0461 | +0.0869 | +0.0186 | 0.9404 |
| Linear 500 ms TRF (`full32`) | +0.2649 | -0.0213 | +0.1839 | +0.0365 | 0.9986 | -0.0380 | +0.1130 | -0.0106 | 0.9477 |
| Pre-fix `u11_dual_800` (`full32`) | +0.1843 | +0.0164 | +0.1220 | +0.0253 | 0.9820 | -0.0227 | +0.0644 | +0.0010 | 0.9428 |
| Pre-fix `u11_none_800` (`full32`) | +0.1771 | -0.0114 | +0.1167 | +0.0249 | 1.0022 | -0.0444 | +0.0535 | -0.0110 | 0.9499 |
| Pre-fix `u11_flat_400` (`full32`) | +0.2082 | +0.0021 | +0.1358 | +0.0365 | 0.9799 | -0.0209 | +0.0822 | -0.0048 | 0.9462 |
| Pre-fix `joint_5task_harm10_real` (`fast16`) | +0.2344 | +0.0327 | +0.1661 | +0.0483 | 0.9736 | -0.0145 | +0.0960 | +0.0073 | 0.9432 |

**Key finding (MSE reconciliation):** The historical Speech MSE gap reported in `261210-unified-11task-audit.md` (`0.8657` circuit vs. `0.7287` TRF, gap `0.1370`) was largely an **apples-to-oranges estimand mismatch** (weighted covered-parcel MSE vs. unweighted 100-parcel MSE with 28 zero-filled uncovered parcels, plus v2→v3 differences). Under one shared fixed-mask estimand (`covered weighted_mse`), the Speech gap between `u11_dual_800` (`0.9820`) and `linear_trf500ms_fast16` (`0.9558`) shrinks **~5×** to **`0.0262`** (Top10 MSE gap `0.0713`). On Music, `u11_dual_800` (`0.9428`) actually has *lower* covered wMSE than `linear_trf500ms_fast16` (`0.9702`, which overfits amplitude to `Top10 R² = -0.0920`). Whole-brain covered $R^2$ is near zero (`+0.0032` for Speech `fast16` TRF; negative for every Music model).

### 2.2 Frozen-State Linear Ridge Probes (Stages A–F): Diagnosing the TRF Gap

To separate readout bottlenecks (`hga` magnitude vs. signed `y_i`), routing bottlenecks (local vs. global), and temporal-filtering/interference bottlenecks, we fitted nested 5-fold CV per-parcel ridge probes on frozen pre-fix checkpoint states:

| Probe Stage (Speech Unseen Cohort) | `u11_dual_800` Top10 `r` ($R^2$) | `u11_none_800` Top10 `r` ($R^2$) | `joint_5task_harm10_real` Top10 `r` ($R^2$) | `joint_5task` Cov `r` |
|---|---:|---:|---:|---:|
| A: Raw audio (lag-0) | +0.1657 (-0.0715) | +0.1657 (-0.0715) | +0.1850 (+0.0410) | +0.0293 |
| B: Scalar `hga` + `y[:,0]` | +0.1859 (+0.0371) | +0.1760 (+0.0112) | +0.2342 (+0.0636) | +0.0470 |
| C: Local signed 64-ch `y_i` | +0.2174 (+0.0441) | +0.2194 (+0.0246) | +0.2463 (+0.0798) | +0.0513 |
| D: Signed `y_i` + `hga`/`gate`/`tonic`/`rms` | +0.2194 (+0.0450) | +0.2205 (+0.0238) | +0.2485 (+0.0815) | +0.0512 |
| E: Local `y_i` PCA16 × 5 causal lags | +0.2273 (+0.0453) | +0.2258 (+0.0222) | +0.2515 (+0.0803) | +0.0419 |
| F: Global whole-brain `y` PCA64 | +0.2248 (-0.0009) | +0.2276 (-0.0209) | +0.2593 (+0.0823) | +0.0439 |

**Diagnostic conclusions:**
1. **Unsigned scalar head is only a partial bottleneck:** Switching `u11_dual_800` from scalar HGA (`+0.1843`) to local signed 64-ch `y_i` (Stage C) lifts Speech Top10 by **`+0.0331`** (`→ +0.2174`), and adding lags (Stage E: `+0.2273`) or global whole-brain PCA64 (Stage F: `+0.2248`) still falls ~`0.05` short of `linear_trf500ms_fast16` (`+0.2753`).
2. **Multi-task & `full32` interference is large:** The 5-task `fast16` checkpoint (`joint_5task_harm10_real`) already starts at `+0.2344` native and climbs to `+0.2463` (Stage C) and **`+0.2593`** (Stage F), mirroring the fact that `fast16` TRF (`+0.2753`, `R² = +0.0924`) beats `full32` TRF (`+0.2649`, `R² = -0.0213`). This motivated both decoupling sEEG and adding `--seeg-readout-mode linear_y` in Stage 2A.

### 2.3 Pre-Fix Residual-to-TRF Null, TRF Lag Energy & Centered-Resampling Leak

- **Residual-to-TRF null (pre-fix checkpoints):** Regressing frozen `u11_dual_800` / `u11_none_800` features onto nested out-of-fold TRF residuals adds zero positive Top10 gain across all 8 `(condition × checkpoint × TRF)` combinations (`Speech u11_dual_800 / fast16`: `res_r = -0.0181`, combined `Δr = -0.0104` 95% CI `[-0.0213, -0.0003]`, `ΔR² = -0.0251`).
- **TRF lag-energy distribution:** On Speech Top10 parcels, **`76.98%`** of unstandardized TRF coefficient energy sits in the **`25–150 ms`** causal window (`2.52%` at `0 ms`, `20.49%` in `175–500 ms`); Music spreads more evenly across `25–150 ms` (`48.65%`) and `175–500 ms` (`45.55%`, `5.80%` at `0 ms`).
- **Strict causality audit (`data_prep._extract_subject_hga_40hz_causal`):** While matched causal TRF strongly exceeds future-audio (`+25..+100 ms`) on human data (Speech `0.2726` vs. `0.1490`; Music `0.1147` vs. `0.0218`), injecting a synthetic 100 Hz burst at `3000 ms` reveals that following causal `sosfilt` with default centered `scipy.signal.resample_poly` creates a small pre-onset ringing leak of **`0.2331`** log-HGA at `-25 ms` (**`1.73%`** of the `13.4891` post-onset peak; decaying to `0.0000` by `-250 ms`). Causal resampling must be fixed before any confirmatory latency/predictive-coding claim.

---

## Section 3 — Hemodynamic BOLD Forward Model & Transfer Failure (Stage 1A & 1B)

### 3.1 Stage 1A Physics, Autodiff & Anti-Memorization Controls (commit `6a6b13c`)

We implemented [`vbjax/app/multitask/bold_operator.py`](../../vbjax/app/multitask/bold_operator.py) and wired seven backwards-compatible controls (`--bold-mode {legacy_neural,hrf,bw}`, `--freeze-conn-mult`, `--tie-node-bias`, `--tie-prec-beta`, `--supervise-d3500-conj-feat` default `False`, `--seeg-readout-mode {scalar,linear_y}`, `--p300-window-mode {early_50_150ms,late_300_500ms}`) verified by **`48 / 48`** passing unit tests (`test_multitask_ct_mhsa.py`, `test_multitask_trainer.py`, `test_multitask_scoring.py`, `test_multitask_bold.py`):

- **Strictly causal hemodynamics (zero SC-noise `g_sar = 0.0`):** Canonical SPM double-gamma HRF (`hrf_convolve_timeseries`) and Friston et al. (2003) Heun-integrated Balloon–Windkessel ODE (`bw_integrate_timeseries`, `FRISTON_BOLD_THETA`: $\tau_s = 1/0.65\text{ s}$, $\tau_f = 1/0.41\text{ s}$, $\tau_0 = 0.98\text{ s}$, $\alpha = 0.32$, $E_0 = 0.4$, positivity guards $f,v,q \ge 10^{-3}$), evaluated over realistic **`140 s`** (`70` TRs at `TR = 2 s`, jittered `1.5–4.0 s` ITIs) schedules with matched DCT high-pass filtering and OLS GLM estimation returning `bold_runs`, `fc_total`, `fc_residual`, and `glm_betas`.
- **Verified physics & autodiff precision:**
  - `5 Hz` flashing attenuation (vs. `0.03 Hz`): **`112.60 dB`** (HRF) and **`98.69 dB`** (BW) — far exceeding the `> 20 dB` gate.
  - Central finite-difference directional gradient relative error: **`0.0051%`** (HRF) and **`0.0034%`** (BW) (`< 1%` gate).
  - BW `dt`-halving convergence (`25 ms` vs. `12.5 ms`): **`0.23%`** relative L2 error (`< 2%` gate).
  - Task-regressed residual FC removal of design-locked coactivation: mean `|FC|` drops **`0.5144 → 0.0867`** (HRF) and **`0.5552 → 0.0622`** (BW), with zero spurious off-diagonal FC on independent parcel noise.
- **EEG P300 clock alignment:** Added `late_300_500ms` windowing matching the empirical `ds000116` P300 target (`300–500 ms` post-stimulus instead of legacy `50–150 ms`).

### 3.2 Stage 1B Held-Out HRF-BOLD Transfer Experiment (commit `6aa13f5`)

We ran four locked arms on clean `v3` targets on an NVIDIA L4 (`bold_mode=hrf`, `p300_window_mode=late_300_500ms`, `freeze_conn_mult=True`, `tie_node_bias=True`, `tie_prec_beta=True`, `supervise_d3500_conj_feat=False`, `w_seeg=0`, `400` steps, `seed=42`, designated neural holdouts = `ds000116`, `ds000030_taskswitch`, `ds000030_bart`; total primary wall time `2258.2 s`).

> **Optimization Disclosure (Arm 2):** The fully behavior-only arm (`hrf_locked_behonly_all_r10_real`) diverged to non-finite parameters at the matched learning rate `lr_max = 3.5e-3` between steps `100` and `199` (preserved separately; not scored). Per approved recovery protocol, it was rerun at `lr_max = 1.0e-3` (`lr_min = 1.0e-4`), where all parameters remained finite through step `399`. Its lower learning rate is an explicit comparability caveat.

#### Table 3.1 — Behavior & Late `300–500 ms` P300 Topography

| Arm (`active_total` / `data_grad_active`) | Oddball AUROC | Oddball Late P300 `r` | 2-Back AUROC | Visual Search Overall / `Arr-Conj` | Stop-Signal `Go` / `Post-Inh` | Task-Switch AUROC | DTS AUROC | BART AUROC | ToM AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hrf_locked_holdout_r10_real`** (`329,148` / `328,947`) | **0.9973** | +0.0473 | 0.9765 | 0.5205 / 0.3995 | 1.0000 / **1.0000** | **1.0000** | 0.9022 | **1.0000** | 1.0000 |
| `hrf_locked_behonly_all_r10_real` (`lr=1e-3`; `329,148` / `326,899`) | 0.4634 | -0.4624 | 0.6335 | 0.4670 / 0.4524 | 0.9989 / 0.3051 | 0.8905 | 0.6981 | 0.9973 | 0.9637 |
| `hrf_locked_holdout_r0_tied` (`32,028` / `31,827`) | 0.7514 | **+0.4768** | 0.5488 | 0.4223 / 0.3360 | 0.4995 / 0.0508 | 0.4588 | 0.6076 | 0.8725 | 0.4883 |
| `hrf_locked_holdout_r10_shufsc` (`329,148` / `328,947`) | 0.7398 | -0.1811 | 0.9644 | 0.5439 / 0.4788 | 1.0000 / 1.0000 | 1.0000 | 0.9224 | 1.0000 | 1.0000 |

**Behavioral observations:**
- The behavior gate (`>= 0.85` on all three neural-held-out tasks) is **cleanly met** by `hrf_locked_holdout_r10_real` (`min = 0.9973`: Oddball `0.9973`, Task-Switch `1.0000`, BART `1.0000`), alongside `1.0000` Stop-Signal `stop_post_inh_acc` and `1.0000` ToM.
- **Shortcut-free Visual Search (`ds003500`) fails completely** across every arm (`overall 0.4223–0.5439`, `Array-Conjunction 0.3360–0.4788`), confirming that once the V1 bag-of-features shortcut was removed (`4ad08d4`), the circuit does not yet solve retinotopic feature binding.
- **Late `300–500 ms` P300 collapses in `r10_real` (`+0.0473`)** despite near-ceiling Oddball behavior (`0.9973`), while `r0_tied` reaches `+0.4768` and `behonly` flips sign (`-0.4624`).

#### Table 3.2 — Raw HRF-FC, Task-Regressed FC, Residual `Δ_spec` & GLM Transfer

| Arm / Zero-Circuit Baseline | Raw FC (Ref-6 / HO-3) | Task-Reg FC vs. Emp Total (Ref-6 / HO-3) | Fisher-$z$ Gain vs. LOTO (HO-3) | Global Resid `Δ_spec` (HO-3) | Within-UCLA Resid `Δ_spec` (HO-2) | GLM Test Cos (Ref-6, 17c) | GLM Test Cos (HO-3, 7c) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Human `v3` Split-Half Ceiling* | *0.9419 (9-task)* | — | — | ***+0.7903*** | ***+0.8848*** | *0.6819 (replay)* | — |
| Zero-circuit `LOTO_mean_FC` / `LOTO_mean_GLM` | 0.8582 / **0.9006** | — | `0.0000` (ref) | -0.0009 | — | +0.0769 | **+0.2175** |
| Zero-circuit `six_supervised_mean_FC` | 0.8806 / 0.8954 | — | — | +0.0000 | — | — | — |
| Zero-circuit `harm10` projection (eligible) | 0.5306 / 0.5203 | — | — | -0.0246 | — | +0.4099 | +0.0309 |
| **`hrf_locked_holdout_r10_real`** | 0.4815 / **0.2864** | 0.3982 / 0.3489 | **-1.2099** | +0.0059 | **-0.0053** | +0.4228 | **-0.0313** |
| `hrf_locked_behonly_all_r10_real` (`lr=1e-3`) | 0.0528 / 0.0577 | 0.2567 / 0.1432 | -1.4481 | +0.0363 | +0.0493 | -0.0165 | +0.0163 |
| `hrf_locked_holdout_r0_tied` | 0.1942 / 0.2163 | 0.2513 / 0.2630 | -1.2861 | -0.0145 | +0.0300 | +0.3626 | -0.0191 |
| `hrf_locked_holdout_r10_shufsc` | 0.3567 / 0.2029 | 0.2790 / 0.2669 | -1.2991 | -0.0266 | +0.0164 | +0.2605 | **+0.2370** |

**Formal Gate Verdict — `FAIL_DROP_TASK_SPECIFIC_FC`:**
- `behavior_gate_met = True` (`0.9973 >= 0.85`),
- `transfer_gain_gate_met = False` (held-out Fisher-$z$ gain **`-1.2099`** vs. required `>= +0.03`),
- `positive_within_UCLA_specificity_gate_met = False` (within-UCLA held-out `Δ_spec = -0.0053`, worse than both `r0_tied` `+0.0300` and `r10_shufsc` `+0.0164`),
- Supervised GLM test cosine (`+0.4228`) barely exceeds circuit-free `harm10` basis projection (`+0.4099`), while held-out 7-contrast GLM transfer collapses to **`-0.0313`** (worse than `LOTO_mean_GLM = +0.2175` and `r10_shufsc = +0.2370`).

All claims of emergent or zero-shot task-specific HRF-BOLD FC or GLM transfer under this formulation are **retired**.

---

## Section 4 — Decoupled sEEG Ladder & Exposure of the Orion Static-Gain Confound (Stage 2A & 2B, commit `07f5a6b`)

We trained 8 decoupled `fast16` sEEG arms (`w_seeg_speech = 1.0`, `w_seeg_music = 1.0`, all 9 OpenNeuro weights `= 0.0`, `400` steps, `batch_seeg = 4`, `lr_max = 3.5e-3`, NVIDIA L4, `~158–167 s` / `~1.66 GB` VRAM per arm) and evaluated every checkpoint and train-calibrated static clamp on CPU using canonical `score_seeg` (`w0 = 20`, 500 paired epoch-bootstrap replicates).

### 4.1 Full Canonical `score_seeg` Tables (Speech & Music, Unseen Cohort)

#### Table 4.1 — Speech sEEG (91 Train / 23 Val Epochs; 72 Covered, 10 Top10, 8 Auditory Parcels)

| Arm / Baseline | Top10 `r` | Top10 $R^2$ | Auditory `r` | Covered `r` | Cov wMSE | Cov $R^2$ | Non-Aud Anat `r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: Linear lag-0 (`fast16`) | +0.1850 | +0.0410 | +0.1262 | +0.0293 | 0.9633 | -0.0040 | +0.0172 |
| Baseline: 500 ms Causal TRF (`fast16`) | +0.2753 | +0.0924 | +0.1991 | +0.0454 | 0.9558 | +0.0032 | +0.0262 |
| `scalar_dual_s42` (Real SC) | +0.2430 | +0.0467 | +0.1808 | +0.0443 | 0.9720 | -0.0131 | +0.0272 |
| `linear_y_dual_s42` (Real SC) | +0.2391 | +0.0699 | +0.1733 | +0.0413 | 0.9666 | -0.0074 | +0.0248 |
| `linear_y_dual_s43` (Real SC) | +0.2548 | +0.0756 | +0.1720 | +0.0385 | 0.9634 | -0.0047 | +0.0218 |
| `linear_y_dual_s44` (Real SC) | +0.2290 | +0.0596 | +0.1711 | +0.0335 | 0.9690 | -0.0100 | +0.0163 |
| `linear_y_dual_shufsc_s42` (Shuf SC) | +0.2370 | +0.0685 | +0.1656 | +0.0342 | 0.9644 | -0.0056 | +0.0178 |
| `linear_y_none_s42` (Real SC) | +0.2208 | +0.0283 | +0.1550 | +0.0403 | 0.9741 | -0.0156 | +0.0259 |
| `linear_y_none_s43` (Real SC) | +0.2243 | +0.0459 | +0.1519 | +0.0334 | 0.9642 | -0.0050 | +0.0186 |
| `linear_y_none_s44` (Real SC) | +0.2221 | +0.0406 | +0.1463 | +0.0279 | 0.9645 | -0.0053 | +0.0131 |
| **N=3 Mean ± SD: `linear_y_none`** | 0.2224 ± 0.0018 | +0.0383 | 0.1511 ± 0.0044 | 0.0339 ± 0.0062 | 0.9676 | -0.0087 | 0.0192 ± 0.0065 |
| **N=3 Mean ± SD: `linear_y_dual` (dynamic)** | 0.2410 ± 0.0130 | +0.0684 | 0.1721 ± 0.0011 | 0.0378 ± 0.0039 | 0.9663 | -0.0074 | 0.0210 ± 0.0043 |
| **N=3 Mean ± SD: `dual_static_clamp`** | 0.2471 ± 0.0090 | +0.0721 | 0.1805 ± 0.0012 | 0.0470 ± 0.0017 | 0.9627 | -0.0036 | 0.0303 ± 0.0020 |

#### Table 4.2 — Music sEEG (92 Train / 23 Val Epochs; 72 Covered, 10 Top10, 8 Auditory Parcels)

| Arm / Baseline | Top10 `r` | Top10 $R^2$ | Auditory `r` | Covered `r` | Cov wMSE | Cov $R^2$ | Non-Aud Anat `r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: Linear lag-0 (`fast16`) | +0.0109 | +0.0052 | +0.0144 | +0.0074 | 0.9416 | -0.0088 | +0.0065 |
| Baseline: 500 ms Causal TRF (`fast16`) | +0.1122 | -0.0920 | +0.0783 | +0.0239 | 0.9702 | -0.0367 | +0.0171 |
| `scalar_dual_s42` (Real SC) | +0.1080 | +0.0179 | +0.0694 | +0.0201 | 0.9395 | -0.0062 | +0.0139 |
| `linear_y_dual_s42` (Real SC) | +0.1145 | +0.0327 | +0.0857 | +0.0193 | 0.9404 | -0.0074 | +0.0110 |
| `linear_y_dual_s43` (Real SC) | +0.1176 | +0.0358 | +0.0806 | +0.0207 | 0.9364 | -0.0032 | +0.0132 |
| `linear_y_dual_s44` (Real SC) | +0.1282 | +0.0331 | +0.0845 | +0.0258 | 0.9386 | -0.0057 | +0.0185 |
| `linear_y_dual_shufsc_s42` (Shuf SC) | +0.1180 | +0.0306 | +0.0770 | +0.0121 | 0.9406 | -0.0081 | +0.0039 |
| `linear_y_none_s42` (Real SC) | +0.1092 | +0.0055 | +0.0685 | +0.0203 | 0.9448 | -0.0136 | +0.0143 |
| `linear_y_none_s43` (Real SC) | +0.0848 | +0.0147 | +0.0548 | +0.0103 | 0.9367 | -0.0034 | +0.0048 |
| `linear_y_none_s44` (Real SC) | +0.0939 | +0.0073 | +0.0653 | +0.0128 | 0.9378 | -0.0044 | +0.0063 |
| **N=3 Mean ± SD: `linear_y_none`** | 0.0960 ± 0.0123 | +0.0092 | 0.0629 ± 0.0072 | 0.0145 ± 0.0052 | 0.9398 | -0.0071 | 0.0084 ± 0.0051 |
| **N=3 Mean ± SD: `linear_y_dual` (dynamic)** | 0.1201 ± 0.0072 | +0.0339 | 0.0836 ± 0.0027 | 0.0219 ± 0.0034 | 0.9385 | -0.0054 | 0.0142 ± 0.0038 |
| **N=3 Mean ± SD: `dual_static_clamp`** | 0.1284 ± 0.0071 | +0.0368 | 0.0873 ± 0.0054 | 0.0251 ± 0.0038 | 0.9361 | -0.0032 | 0.0173 ± 0.0043 |

### 4.2 Stage 2A Verdict: `PARTIAL_PASS_GAP_HALVED_BELOW_TRF_NO_RESIDUAL_GAIN`

1. **Decoupling halves the Speech TRF gap, but does not reach TRF:** Removing the 9 OpenNeuro tasks lifts unseen Speech Top10 `r` from `0.1843` (`u11_dual_800`) to **`0.2410 ± 0.0130`** (`linear_y_dual`, N=3; best `s43 = 0.2548`; `scalar_dual_s42 = 0.2430`), clearing the pre-registered `>= 0.230` bar. However, even the best seed (`s43`) remains significantly below `linear_trf500ms_fast16` (`0.2753`) by **`-0.0205`** (`95% CI [-0.0369, -0.0033]`); N=3 mean delta `-0.0343`, `ΔR² = -0.0240`).
2. **Signed `linear_y` improves amplitude calibration, not Speech correlation:** On `s42`, `linear_y` vs. `scalar` leaves Speech Top10 `r` unchanged (`-0.0039`, `CI [-0.0206, +0.0126]`) while significantly boosting calibration: Speech Top10 $R^2$ **`+0.0232`** (`CI [+0.0095, +0.0370]`) and Music Top10 $R^2$ **`+0.0148`** (`CI [+0.0024, +0.0294]`).
3. **Music calibration advantage over TRF:** On Music, `linear_y_dual` (N=3) decisively outperforms `linear_trf500ms_fast16` on calibration (`Top10 R² = +0.0339` vs. `-0.0920`, `ΔR² = +0.1259` `CI [+0.0577, +0.2280]`; covered wMSE `0.9385` vs. `0.9702`) and numerically edges Top10 `r` (`0.1201` vs. `0.1122`, `CI [-0.0113, +0.0294]`).
4. **Real vs. Shuffled SC (`s42`) is null on Top10:** Real SC vs. Shuffled SC is indistinguishable on Speech Top10 (`0.2391` vs. `0.2370`, `Δ = +0.0021`, `CI [-0.0097, +0.0138]`) and Music Top10 (`0.1145` vs. `0.1180`, `Δ = -0.0035`, `CI [-0.0165, +0.0078]`), with only a non-significant `+0.0071` (`CI [-0.0028, +0.0172]`) edge on Speech covered `r`.
5. **Residual-to-TRF fails on `28/28` tests:** Across all 7 real-SC arms × 2 feature sets (`native_hga`, `signed_y`) × 2 conditions (`28` tests), maximum residual correlation is `+0.0069` and **every single test** degrades combined Top10 $R^2$ (`max ΔR² = -0.0009`).

### 4.3 Stage 2B Verdict: `CONFOUNDED_STATIC_GAIN_EFFECT_BEATS_NONE_FAILS_STATIC_CLAMP`

A naive multi-seed comparison of `precision_mode="dual"` (`343,172` active params) vs. `precision_mode="none"` (`343,072` active params) across `N=3` paired seeds (`s42, s43, s44`) looks strongly positive — `dual` beats `none` on **`3/3` seeds** for Speech Top10 (`+0.0186`, boot 95% CI `[+0.0054, +0.0315]`), Speech Auditory (`+0.0211`), Music Top10 (`+0.0241`, CI `[+0.0124, +0.0362]`), and Music Auditory (`+0.0207`).

**However, the circuit-internal static clamp refutes dynamic precision gating:** Rolling out each trained `dual` checkpoint on train epochs, extracting per-parcel constants `E_train[gate]` (`0.671–0.718` covered, `0.511–0.559` Top10) and `E_train[tonic]` (`0.0534–0.0552`), and clamping `(gate, tonic)` inside `multitask_step` during validation **strictly beats dynamic `dual` on `3/3` seeds (`0/3` wins for dynamic `dual`) across every subset and condition**:

| Paired Comparison (`N=3` Seeds: `s42, s43, s44`) | Top10 `Δr` (Mean ± SD) | Seeds Improved | Top10 Boot 95% CI | Auditory `Δr` | Covered `Δr` |
|---|---:|---:|---:|---:|---:|
| Speech: `dual − none` (full readout) | +0.0186 ± 0.0117 | `3/3` | `[+0.0054, +0.0315]` | +0.0211 | +0.0039 |
| **Speech: `dual − static_clamp` (full readout)** | **-0.0061** ± 0.0047 | **`0/3`** | **`[-0.0110, -0.0009]`** | **-0.0084** | **-0.0093** |
| Music: `dual − none` (full readout) | +0.0241 ± 0.0163 | `3/3` | `[+0.0124, +0.0362]` | +0.0207 | +0.0075 |
| **Music: `dual − static_clamp` (full readout)** | **-0.0083** ± 0.0035 | **`0/3`** | `[-0.0208, +0.0035]` | **-0.0037** | **-0.0031** |
| Speech `y_only` sensitivity: `dual_y − none_y` | +0.0340 ± 0.0037 | `3/3` | — | +0.0320 | +0.0114 |
| Speech `y_only` sensitivity: `dual_y − clamp_y` | -0.0012 ± 0.0020 | `1/3` | — | -0.0016 | +0.0029 |
| Music `y_only` sensitivity: `dual_y − none_y` | +0.0306 ± 0.0158 | `3/3` | — | +0.0171 | +0.0156 |
| Music `y_only` sensitivity: `dual_y − clamp_y` | +0.0009 ± 0.0019 | `2/3` | — | +0.0009 | -0.0007 |

**Mechanism exposed by `y_only` sensitivity & readout variance decomposition:**
- When `hga_dendritic` is stripped from the readout (`y_only`), the `dual > none` advantage in the underlying neural state `y` *increases* to `+0.0340` (Speech) and `+0.0306` (Music), while the `static_clamp > dual` gap collapses to near zero (`-0.0012` Speech, `+0.0009` Music).
- In the full `linear_y` readout, `hga_dendritic` still carries **`55.8–62.6%`** (Speech) and **`59.4–65.3%`** (Music) of readout variance, while `gate(t)` fluctuates with temporal SD `0.134–0.148` around a damped mean `0.671–0.718`.
- **Conclusion:** Orion `dual` improved training stability/representations over `none` (`gate ≡ 1.0`) via a **static mean damping gain (`~0.51–0.72`)**, whereas *online temporal fluctuations* in `gate(t)` / `tonic(t)` injected variance into `hga_dendritic` and **degraded** validation generalization across all 3 seeds (note that clamping even lifts Speech covered `r` to **`0.0470`**, marginally above `linear_trf500ms_fast16` `0.0454`).

---

## Section 5 — What Stands, What Is Retired, Limitations & Concrete Next Directions

### 5.1 Claims Retired vs. Claims Supported

| Retired / Falsified Claims | Supported / Verified Claims |
|---|---|
| **Retired:** Instantaneous 40 Hz BOLD FC (`0.78–0.94`) or GLM cosines (`0.63`) reflect hemodynamic cortical dynamics or emergent zero-shot transfer. | **Supported:** Clean `v3` human fMRI contains a strong within-scanner task-specific residual FC fingerprint (`Δ_spec = +0.8848`, `3/3` top-1, `0%` UCLA subject overlap), and `bold_operator.py` provides a verified differentiable HRF/BW forward model (`112.6 / 98.7 dB` 5 Hz atten, `< 0.006%` FD grad error). |
| **Retired:** Whole-brain CT-MHSA outperforms a 500 ms causal linear TRF or predicts TRF residuals on Speech sEEG. | **Supported:** Decoupled `fast16` CT-MHSA halves the pre-fix Speech gap (`0.184 → 0.241 ± 0.013`, best `0.255`), `linear_y` improves amplitude calibration (`+0.023` Speech R², `+0.015` Music R²), and the circuit beats TRF on Music R² (`+0.034` vs. `-0.092`) and wMSE (`0.939` vs. `0.970`). |
| **Retired:** Dynamic online Orion precision gating (`dual`) outperforms static gain on stationary Speech/Music sEEG or P3 Task-Switch. | **Supported:** `dual > none` on `3/3` sEEG seeds is a **static-gain / damping effect** (`gate ≈ 0.67–0.72` vs. `1.0`); clamping `(gate, tonic)` strictly improves generalization on `3/3` seeds across every metric. |
| **Retired:** `ds003500 conj>feat` is a valid confirmatory neural target; P1 Stop-Signal, P6 ASD, ADHD, and `AVH+ vs. AVH-` maps can support reliable zero-shot clinical perturbation claims on these splits. | **Supported:** Exactly **8 / 60** empirical clinical contrasts pass `sh50 r > 0.30` (led by `P3 SCHZ-CTRL Sw>NoSw = +0.4799`), and `ds003500` `Array>Single` (`+0.9658`) is highly reliable while `Conj>Feat` (`-0.1933`) is a per-run $z$-scoring artifact. |
| **Retired:** Shortcut-free `ds003500` Visual Search is solved by the current architecture. | **Supported:** Locked `hrf_locked_holdout_r10_real` cleanly solves held-out Oddball (`0.9973`), Task-Switch (`1.0000`), BART (`1.0000`), Stop-Signal post-stop inhibition (`1.0000`), 2-Back (`0.9765`), DTS (`0.9022`), and ToM (`1.0000`), while fixed retinotopic Visual Search fails (`0.34–0.54`). |

### 5.2 Methodological Caveats & Limitations

1. **Single-seed pilots & modest seed counts:** Stage 1B (`4` arms) and the Stage 2A `scalar` / `shufsc` contrasts are single-seed (`seed = 42`) kill/pivot pilots; Stage 2B (`N = 3` seeds) has a minimum two-sided sign-test $p = 0.25$ and paired epoch bootstraps (`23` validation epochs from one story/piece) reflect conditional stimulus-segment uncertainty, not population uncertainty across subjects or stories.
2. **Post-hoc static clamp vs. from-scratch static gain:** Clamping `(gate, tonic)` at inference proves online fluctuations hurt generalization, but does not yet separate whether the training-time `dual > none` representation gain (`y_only` `+0.034`) can be matched by training from scratch with a fixed or trainable static scalar gain (`~0.7`).
3. **Stage 1B Arm 2 learning-rate caveat:** `hrf_locked_behonly_all_r10_real` required `lr_max = 1e-3` after diverging at `3.5e-3`, so its comparison against the `3.5e-3` arms is not schedule-matched.
4. **Hemodynamic schedule & SC-shuffle scope:** Stage 1B feeds trial-averaged drives onto synthetic `140 s` jittered schedules rather than continuous scanner-length recurrent rollouts, lacks an empirical task-regressed FC target, and `r10_shufsc` recomputes the harmonic basis from the shuffled connectome (joint coupling + basis shuffle).
5. **Anticipatory resampling leak in `v3` sEEG:** Centered `resample_poly` in `data_prep.py` leaks `1.73%` of peak post-onset energy into `-25 ms`; this affects all models equally in Stage 0C/2A/2B but must be replaced with strictly causal decimation before latency/prediction claims.

### 5.3 Concrete, Narrowly Scoped Follow-Up Directions (Option B)

1. **From-scratch static-gain control + causal sEEG resampling fix:** Train `N = 3` seeds with a fixed/trainable static error-port gain (`gate_const ≈ 0.7`, zero dynamic gating) on strictly causal resampled sEEG (`0.00%` pre-onset leak) to finish attributing the `dual > none` training-time gap cleanly.
2. **Counterfactual volatility / ambiguity Orion benchmark:** Evaluate `dual` vs. `none` vs. trainable static gain on matched counterfactual trial pairs with non-stationary sensory reliability/volatility shifts — where online dynamic precision is theoretically required rather than stationary acoustic tracking.
3. **`ds003500` retinotopic feature-binding diagnosis:** Isolate why fixed 2-slot retinotopic V1 conjunction binding sits at chance (`0.34–0.54`) while 7 other cognitive tasks hit `0.90–1.00`, testing whether cross-slot multiplicative binding or spatial attention routing is structurally missing.
4. **Perturbation Jacobian SVD identifiability on the 8 passing clinical contrasts:** Before any clinical perturbation modeling, compute the local parameter-to-BOLD Jacobian SVD on the 8 reliable clinical contrasts (starting with `P3 SCHZ-CTRL Sw>NoSw = +0.4799`) under independent control splits and spatial-autocorrelation-preserving nulls.

---

## Appendix — Reproducibility & Provenance Ledger

| Commit | Stage | Key Repo Files / Artifacts | Verification |
|---|---|---|---|
| `4ad08d4` | Pre-campaign remediation | `trainer.py`, `tasks_ext.py`, `multitask_ct_mhsa.py`, `261210-unified-11task-audit.md` | `14/14` pytest; shortcuts & patient leakage removed |
| `489dc81` | Stage 0A | `scoring.py`, `test_multitask_scoring.py`, `trainer.py`, `run_train.py`, `multitask_ct_mhsa.py` | `29/29` pytest; holdout update invariance verified |
| `a8e98e1` | Stage 0B | `docs/multitask/results/stage0_data_contract_audit.json`, `trainer.py`, `test_multitask_trainer.py` | Clean `v3` SHA-256 bundles; `0` UCLA overlap/aliases |
| `190f383` | Stage 0C | `docs/multitask/results/stage0c_seeg_diagnostics.json` | `9/9` scoring tests; CPU `OPENBLAS=2`; 0 privacy hits |
| `6a6b13c` | Stage 1A | `bold_operator.py`, `test_multitask_bold.py`, `trainer.py`, `run_train.py`, `test_multitask_trainer.py` | `48/48` pytest; `112.6/98.7 dB` atten; `<0.006%` FD err |
| `6aa13f5` | Stage 1B | `docs/multitask/results/stage1b_hrf_bold_transfer.json` | 4 Colab L4 arms; `0` active sessions; `0` privacy hits |
| `07f5a6b` | Stage 2A/2B | `docs/multitask/results/stage2a_seeg_ladder_and_orion.json` | 8 Colab L4 arms + static clamps; `0` privacy hits |

**Bundle SHA-256 Fingerprints:**
- `openneuro_9task_targets_v3.npz` (`564,864` bytes, `71` float32 arrays): `2f262b6ee084886e5393ac07227f899d7f35a777679f4e6c93d23598ada405ae`
- `seeg_3cond_musicgen_anon_epochs_v3.npz` (`32,367,129` bytes, `46` arrays): `580f4bda2e8846e92bdd97d2a01d27e643f5b62ec4df338410243c7b42cd99b3`
- Local unit test suite verified at HEAD (`07f5a6b`): `48/48` passing (`test_multitask_ct_mhsa.py`, `test_multitask_trainer.py`, `test_multitask_scoring.py`, `test_multitask_bold.py`).
