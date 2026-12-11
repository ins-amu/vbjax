# Unified 11-Task CT-MHSA (`harm10`) Integration & Post-Adversarial Audit

> [!NOTE]
> **Superseded by Follow-Up Validation Report (2026-12-11):** All code/data-contract fixes, clean `v3` targets, zero-GPU sEEG diagnostics, differentiable HRF-BOLD transfer tests (`FAIL_DROP_TASK_SPECIFIC_FC`), and decoupled multi-seed sEEG/Orion static-clamp ablations (`489dc81..07f5a6b`) are reported in [`261211-stage0-stage2-validation-report.md`](261211-stage0-stage2-validation-report.md). The tables below are preserved verbatim as the historical pre-fix (`4bb9f2b`) audit record.

> [!WARNING]
> **Post-Adversarial Audit Revision (2026-12-10):** Three independent adversarial reviews (Code/Shortcuts, BOLD/sEEG/Statistics, and Neuroscience/Computational Psychiatry) uncovered critical methodological flaws in the initial unified 11-task run (`4bb9f2b`): clinical cohort leakage in `ds000030` training targets, behavioral shortcuts in 4 tasks, trivial/non-hemodynamic BOLD FC and GLM memorization, misattributed "failure modes", and confounded clinical perturbations. All metrics below are auto-generated directly from [`results/unified_11task_audit.json`](results/unified_11task_audit.json), every debunked claim is explicitly retracted, and the concrete code/data fixes are documented in Section 5. **The `u11_*` checkpoints below must be treated as pre-fix exploratory prototypes and re-trained on the fixed, leak-free tasks before drawing scientific conclusions.**

- **Core model**: [`vbjax/multitask_ct_mhsa.py`](../../vbjax/multitask_ct_mhsa.py) (`347,663` nominal params; `339,877` active under `dual` / `339,777` under `none` once 7,786 zero-SC `conn_log_mult` entries are excluded; includes `16,500` untied `conn_log_mult`/`b_node`/`prec_log_beta` params + `297,120` `harm10` weights)
- **Extended tasks & trainer**: [`vbjax/app/multitask/tasks_ext.py`](../../vbjax/app/multitask/tasks_ext.py), [`vbjax/app/multitask/trainer.py`](../../vbjax/app/multitask/trainer.py), [`vbjax/tests/test_multitask_trainer.py`](../../vbjax/tests/test_multitask_trainer.py)
- **Raw results**: [`results/unified_11task_audit.json`](results/unified_11task_audit.json)

![Unified 11-Task CT-MHSA Audit (Pre-Fix Prototype Run)](unified_11task_audit.png)

## 1. Pre-Fix Prototype Cross-Arm Metrics (Auto-Generated From JSON)

| Metric | `canon_5t_dual` (400) | `u11_flat_400` (dual) | `u11_none_800` | `u11_dual_800` |
|---|---:|---:|---:|---:|
| `ds000116` Oddball AUROC / P300 / FC | 1.000 / 0.465 / 0.736 | 0.987 / 0.234 / 0.674 | 1.000 / 0.468 / 0.794 | 0.999 / 0.443 / 0.801 |
| `ds000148` 2-Back Lure AUROC / FC | 0.990 / 0.731 | 1.000 / 0.694 | 1.000 / 0.873 | 1.000 / 0.889 |
| `ds003500` Search AUROC / `Conj>Feat` / FC | 0.959 / -0.452 / 0.755 | 0.808 / -0.226 / 0.733 | 0.945 / -0.563 / 0.804 | 0.973 / -0.547 / 0.778 |
| Baseline 3-task mean 40 Hz `FC r` | 0.741 | 0.701 | 0.823 | 0.823 |
| sEEG Speech `Top10` / `Cov` / `TrCov` / `NW` | +0.198 / +0.026 / +0.040 / +0.182 | +0.208 / +0.036 / +0.036 / +0.079 | +0.177 / +0.025 / +0.035 / +0.162 | +0.184 / +0.025 / +0.053 / +0.191 |
| sEEG Music `Top10` / `Cov` / `NonAud` / `NC` | +0.113 / +0.020 / +0.005 / +0.115 | +0.120 / +0.028 / +0.013 / +0.022 | +0.094 / +0.008 / -0.006 / +0.179 | +0.089 / +0.017 / +0.006 / +0.185 |
| P1 Stop-Signal `Go` / `Stop>Go` / `Inh(full)` / `FC` | — | 1.000 / 0.799 / 0.183 / 0.723 | 1.000 / 0.921 / 0.183 / 0.903 | 1.000 / 0.881 / 0.183 / 0.885 |
| P2 `ds004302` `Sent>Rev` / `Rev>WN` / `FC` | — | 0.600 / 0.758 / 0.488 | 0.564 / 0.846 / 0.570 | 0.595 / 0.843 / 0.584 |
| P3 Task-Switch Acc / `Sw>NoSw` / `Incong` / `FC` | — | 1.000 / 0.877 / 0.367 / 0.788 | 1.000 / 0.879 / 0.419 / 0.825 | 1.000 / 0.899 / 0.436 / 0.828 |
| P4 DTS AUROC / `Unc` / `Conf` / `FC` | — | 0.911 / -0.243 / +0.143 / 0.733 | 0.925 / +0.085 / +0.269 / 0.769 | 0.950 / +0.200 / +0.124 / 0.787 |
| P5 BART Cash / `Risk` / `Explode` / `FC` | — | 1.000 / 0.961 / 0.950 / 0.844 | 1.000 / 0.978 / 0.988 / 0.930 | 1.000 / 0.978 / 0.985 / 0.937 |
| P6 `ds000212` All-4 / `FB>Photo` / `FC` | — | 1.000 / 0.690 / 0.662 | 1.000 / 0.746 / 0.785 | 1.000 / 0.735 / 0.782 |

## 2. BOLD / fMRI Audit: Is the BOLD Fit Trivially Good?

**Yes — worse than trivially good: the prototype BOLD fit is dominated by supervised memorization of static 100-parcel group maps plus a 5 Hz evoked-response artifact.**

1. **No HRF & 100× timescale mismatch (`FC` collapses `0.834 → 0.182` under a real HRF):**
   - `bold_drive = hga_dendritic + 0.5 * rms(y)` is instantaneous 40 Hz (`dt = 25 ms`) neural activity over `2.1–2.7 s` trials (`200 ms/trial` = 5 Hz flashing), with zero Balloon–Windkessel or hemodynamic filtering.
   - `80–90%` of `bold_drive` variance is deterministic 5 Hz trial-locked evoked ringing. Convolving continuous rollouts of `u11_dual_800` with a canonical SPM double-gamma HRF (`TR = 2 s`) collapses 8-task mean `test_fc_r` from **`0.834 → 0.182`** (`ds000116: 0.801 → 0.055`, `P1: 0.885 → 0.091`, `P5: 0.936 → 0.169`).
2. **Loses to a zero-parameter task-blind mean FC on 8 of 9 tasks:**
   - Across the 9 empirical datasets, off-diagonal cross-task FCs share a massive common backbone (`mean r = 0.792`; UCLA LA5c P1/P3/P5 correlate at `0.917–0.948`). Predicting each task's test FC with the Leave-One-Task-Out average of the *other 8 tasks'* training FCs (`LOTO_mean_FC`) achieves **`mean r = 0.878`**, beating `u11_dual_800` (`0.808`) on **8/9 tasks**.
   - Without direct FC supervision (`supervise_openneuro_brain=False`), `test_fc_r` collapses to `0.02–0.22`; WITH supervision on a shuffled connectome, `test_fc_r` still reaches `0.52–0.69`.
3. **All 26 BOLD/EEG GLM scores are `R² = 97.0%` determined by split-half reliability (`cos(train, test)`):**
   - With `supervise_openneuro_brain=True` and `16,500` untied regional/edge parameters, `u11_dual_800` memorizes the 100-element training GLM maps (`cos(sim, train) = 0.53–0.997`), leaving `+0.50` to `+1.12` train-test overfitting gaps on low-reliability contrasts (`P6 acc>int`: train `+0.973` vs test `+0.178`; `P6 harm>neut`: train `+0.983` vs test `+0.249`; `ds003500 conj>feat`: train `+0.533` vs test `-0.589`).
   - A trivial lookup returning `train_glm` verbatim (`mean r = 0.674`) beats both `u11_dual_800` (`0.627`) and `u11_none_800` (`0.636`). Zeroing `conn_log_mult` and tying `b_node` drops `ds000116` GLM cosine from `0.832 → 0.568` (-0.264).

## 3. Retractions of Initial Claims (Debunked by Adversarial Audits)

1. **Retracted Failure Mode — `ds003500 conj>feat = -0.547`:** Not a missing serial binding loop; empirical `corr(d3500_train_glm_conj_feat, d3500_test_glm_conj_feat) = -0.5685`. Fitting the training map geometrically forces `test_cos ≈ -0.56`.
2. **Retracted Failure Mode — P1 Stop-Signal `stop_inh_acc = 0.1829`:** Not a missing STN brake; `15 / 82 = 0.182927 = P(ssd == 0)` in the seed-777 eval batch because `evaluate_multitask` checked `max(pl, pr) < 0.5` over `tau = 2..8` *before* the stop tone arrived on `ssd >= 1` trials. Post-stop (`tau = ssd + 3`), M1 firing already dropped to `3.05%`.
3. **Retracted Failure Mode — P5 BART OOD `I(p == 5)` & `ΔP_post_explode = 0`:** Not a cortical architecture limitation; `sample_ds000030_bart_batch` explicitly labeled `p == 5` as `1`, control balloons `p = 1..9` as `0`, and post-explosion `p = 1` as `0` under supervised BCE. Any Bayes-optimal classifier must output `I(p == 5)` and `ΔP = 0`.
4. **Retracted Failure Mode — P4 DTS `2.26×` attentional suppression:** Not shallow additive suppression; `rew_table = (0.20, 0.10)` has an exact Bayes-optimal EV ratio of **`2.00×`**.
5. **Retracted Causal Lesion — P3 Task-Switch `dual → none` (`1.000 → 0.699`):** Verified via CPU gain-matched static clamp (`gate = E[gate], tonic = E[tonic]`): accuracy stays **`1.0000`**, and native `u11_none_800` scores `1.0000`. The drop was an uncalibrated DC/gain shift shock.
6. **Downgraded to Negative/Null — All 5 Zero-Shot Clinical Perturbations:**
   - **Zero** clinical maps beat the trivial `-Ctrl` contrast-attenuation null (and on P1 ADHD, the bare 3-level step vector `-h_lvl` alone scores `+0.491`, beating the model's `+0.321`).
   - `build_openneuro_9task_bundle.py` had accidentally packed pooled all-diagnosis `ds000030` training targets (`48–53%` clinical patients!) with `54–71%` cross-task UCLA subject overlap.
   - `audit_unified_11task.py` evaluated P6 ASD against `asd_minus_nt_*` (`72%` `nt_train`); switching to clean `asd_minus_nt_test_*` drops `r` from **`+0.6239 → +0.2930`**, and controlling for `-BOLD_base` and `-h_lvl` drops partial `r` to **`+0.1098`**.
   - Schizophrenia was inconsistently given opposite parameter signs across tasks (`sm=1.8, am=0.45` on P1 vs `sm=0.5, am=2.0` on P2/P6), and multiplying `gate`/`tonic` directly into `hga` contaminated the BOLD observation proxy.

## 4. Honest sEEG & `dual` vs. `none` Status

- **Linear TRF baseline:** `u11_dual_800` (`Sp Top10 = +0.1843, Cov = +0.0253, MSE = 0.8657`) trails a 500 ms linear TRF (`Top10 = +0.2749, Cov = +0.0475, MSE = 0.7287`) by **-33% to -47%** (and lag-0 linear `Top10 = +0.1852`), explains `0.064%` whole-brain variance (`0.000%` outside auditory cortex), and dumps `86.7%` of sEEG loss weight onto 62 near-zero-SNR non-auditory parcels (driving the 400→800 train-patient overfitting).
- **Noise ceiling correction:** `0.1759` (speech) and `0.1204` (music) are raw noisy split-half correlations (`emp_split_half_r`), NOT noiseless predictor ceilings ($\sim \sqrt{r_{	ext{half}}} pprox 0.42$ speech, $0.35$ music).
- **Single-seed (`N = 1`) `dual` vs `none`:** On `seed = 42`, `u11_none_800` beats `u11_dual_800` on 15/26 OpenNeuro contrasts (`mean 0.636` vs `0.627`) and on Music `Top10` (`0.0937` vs `0.0890`), and the 5-task `tau_1e` slowdown mechanism reverses in `u11`. Multi-seed runs (`N >= 3`) are required before claiming any `dual > none` advantage.

## 5. Concrete Code & Data Fixes Applied Immediately

1. **Leak-free control-only targets (`build_openneuro_9task_bundle.py`)**: Switched P1, P3, and P5 strictly to `d30_ctrl_train_*` / `ctrl_train_*` (zero clinical patients in baseline training targets; note a shared UCLA subject split across P1/P3/P5 should also be enforced before any multi-task UCLA held-out FC claim).
2. **Eliminated behavioral shortcuts (`tasks_ext.py`, `trainer.py`, regression-tested in `test_multitask_trainer.py`)**:
   - **`ds003500` Visual Search**: Replaced summed V1 bag-of-features with two equal-gain retinotopic V1 slots (`v1_a` vs `v1_b`) and exact illusory-conjunction absent pairs (`pooled V1 linear AUROC = 0.50`) + randomized `arr`/`conj`.
   - **P6 `ds000212` Proxy**: Added all 4 missing unobserved non-change templates so initial belief `s0` is mathematically irreducible.
   - **P3 Task-Switch**: Equal-duration 2-step PFC cue strictly *before* stimulus onset (blank 4-step vs 1-step CSI gap, eliminating cue-stimulus overlap and raw cue-energy confound).
   - **P2 `ds004302` Speech**: Time-reversed all 32 channels on `stim_rev`, variance-matched all 32 channels on `stim_wn`, and chunk-permuted acoustic+semantic channels together on `stim_word`.
   - **P4 DTS**: Fixed equal-reward uncertainty to track `|ev_r| / 0.15` so max-conflict zero-evidence trials have maximum uncertainty.
3. **Fixed evaluation & telemetry (`trainer.py`, `multitask_ct_mhsa.py`)**:
   - Added causally valid `stop_post_inh_acc` (`tau >= ssd + 2`) and aligned Stop-Signal eval GLM masks with training.
   - Renamed sEEG split-half metric to `emp_split_half_r_*` and added `est_noiseless_ceiling_* = sqrt(max(0, r_half))`.
   - Added explicit `train_glm_*_cos` logging alongside `test_glm_*_cos` across all tasks to expose memorization gaps.
   - Added `active_total` to `count_trainable_params`, logged pre-renormalization `raw_gn` under `balanced_grad=True`, and fixed `collect_chunk_carries` step preservation + `MultiTaskState.history` docstring.
