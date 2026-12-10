# Unified 11-Task CT-MHSA (`harm10`) Integration & Failure-Mode Audit

- **Date**: 2026-12-10
- **Core model**: [`vbjax/multitask_ct_mhsa.py`](../../vbjax/multitask_ct_mhsa.py) (**100% unchanged**, `347,663` shared cortical parameters in `harm10` connectome-harmonic basis)
- **Extended task generators**: [`vbjax/app/multitask/tasks_ext.py`](../../vbjax/app/multitask/tasks_ext.py) (6 newly integrated Open-fMIND tasks with disjoint PFC rule slots `ch 36..51`, preserving baseline `rules[0..5]` in `ch 52..63`)
- **Trainer & CLI**: [`vbjax/app/multitask/trainer.py`](../../vbjax/app/multitask/trainer.py), [`vbjax/app/multitask/run_train.py`](../../vbjax/app/multitask/run_train.py), [`vbjax/tests/test_multitask_trainer.py`](../../vbjax/tests/test_multitask_trainer.py)
- **Raw results**: [`results/unified_11task_audit.json`](results/unified_11task_audit.json) and arm reports (`unified_11task_harm10_{dual_800,none_800,dual_400_flat}_report.json`)

![Unified 11-Task CT-MHSA Audit](unified_11task_audit.png)

## 1. Cross-Arm Comparison (Canonical 5-Task vs. Unified 11-Task)

All three unified arms train one unchanged `347,663`-parameter cortical CT-MHSA on all 9 Open-fMIND task-fMRI datasets (`ds000116` Oddball, `ds000148` 2-Back, `ds003500` Visual Search, `ds000030` Stop-Signal / Task-Switch / BART, `ds004302` AVH Speech Hierarchy, `ds001715` Perceptual DDM, `ds000212` ASD ToM & Moral Intention) plus anonymized multi-condition intracranial sEEG (`speech` with `prior_lex16`, `music` with `MusicGen-small`, and `rest`).

| Metric | `canon_5t_dual` (400) | `u11_flat_400` (dual) | `u11_none_800` | `u11_dual_800` |
|---|---:|---:|---:|---:|
| `ds000116` Oddball AUROC / P300 cos / FC `r` | `1.000` / `0.460` / `0.73` | `0.987` / `0.235` / `0.68` | `1.000` / `0.468` / `0.794` | **`0.999` / `0.443` / `0.801`** |
| `ds000148` 2-Back Lure AUROC / FC `r` | `0.990` / `0.77` | `1.000` / `0.73` | `1.000` / `0.873` | **`1.000` / `0.890`** |
| `ds003500` Search AUROC / `Conj>Feat` / FC `r` | `0.959` / `-0.45` / `0.73` | `0.808` / `-0.226` / `0.69` | `0.945` / `-0.563` / `0.804` | **`0.973` / `-0.547` / `0.778`** |
| Baseline 3-task mean BOLD FC `r` | `0.741` | `0.701` | `0.823` | **`0.823`** |
| sEEG Speech `Top10` / `Cov` / `TrCov` / `NextWord` | `+0.198` / `+0.026` / `+0.040` / `+0.182` | `+0.208` / `+0.037` / `+0.036` / `+0.079` | `+0.177` / `+0.025` / `+0.035` / `+0.162` | **`+0.184` / `+0.025` / `+0.053` / `+0.191`** |
| sEEG Music `Top10` / `Cov` / `NonAud` / `NextChroma` | `+0.113` / `+0.020` / `+0.005` / `+0.115` | `+0.120` / `+0.028` / `+0.013` / `+0.022` | `+0.094` / `+0.008` / `-0.006` / `+0.179` | **`+0.089` / `+0.017` / `+0.006` / `+0.185`** |
| P1 `ds000030` Stop-Signal `Go` / `Stop>Go` / `Inh` / `FC` | — | `1.000` / `0.799` / `0.183` / `0.85` | `1.000` / `0.921` / `0.183` / `0.903` | **`1.000` / `0.882` / `0.183` / `0.886`** |
| P2 `ds004302` Speech `Sent>Rev` / `Rev>WN` / `FC` | — | `0.600` / `0.758` / `0.56` | `0.564` / `0.846` / `0.56` | **`0.595` / `0.843` / `0.584`** |
| P3 `ds000030` Task-Switch Acc / `Sw>NoSw` / `Incong` / `FC` | — | `1.000` / `0.877` / `0.36` / `0.80` | `1.000` / `0.879` / `0.419` / `0.82` | **`1.000` / `0.899` / `0.436` / `0.828`** |
| P4 `ds001715` DTS AUROC / `Unc` / `RewDiff` / `FC` | — | `0.911` / `-0.244` / `0.194` / `0.73` | `0.925` / `+0.085` / `0.527` / `0.769` | **`0.950` / `+0.200` / `0.464` / `0.787`** |
| P5 `ds000030` BART Cash / `Risk` / `Explode` / `FC` | — | `1.000` / `0.961` / `0.97` / `0.91` | `1.000` / `0.978` / `0.988` / `0.930` | **`1.000` / `0.978` / `0.985` / `0.937`** |
| P6 `ds000212` ASD ToM All-4 / `FB>Photo` / `FC` | — | `1.000` / `0.690` / `0.74` | `1.000` / `0.746` / `0.785` | **`1.000` / `0.735` / `0.782`** |

## 2. Key Positive Findings

1. **Multi-task retention**: All 9 active tasks reach `0.950–1.000` behavioral accuracy/AUROC simultaneously in one `347K`-parameter brain while baseline 3-task BOLD FC rises `0.741 → 0.823`.
2. **Causal `precision_mode="dual"` benefit**: Relative to matched `u11_none_800`, `u11_dual_800` wins on unseen sEEG (`Music Cov` 2.1× higher, `Music NonAud` flips `-0.006 → +0.006`, lower Speech & Music MSE), improves DTS Uncertainty GLM 2.35× (`+0.085 → +0.200`), and relies causally on the precision gate during executive switching (`dual → none` runtime lesion crashes P3 Task-Switch accuracy `1.000 → 0.699`).
3. **Directional zero-shot clinical signatures (passing opposite-pole tests)**: P1 ADHD (`+0.321` vs. inverse `-0.382`, Bipolar `+0.006`), P5 ADHD BART (`+0.462` vs. opposite `-0.127`), and P6 ASD `Harm>Neutral` (`+0.624` vs. opposite SCZ `+0.025`).

## 3. Persistent Cortex-Only Failure Modes & Confounds

1. **BART OOD lookup & zero post-explosion caution (P5)**: `P(CashOut)` for `p = 1..8` is `[0.030, 0.030, 0.030, 0.030, 0.996, 0.030, 0.031, 0.030]` with `ΔP_post_explode = 0.000` (missing ventral-striatal signed RPE and monotonic risk accumulation).
2. **No reactive motor cancellation (P1)**: `stop_inh_acc = 0.183` across all arms and `m1_brake_leak` is unchanged in ADHD (`0.0305` vs. `0.0307`) due to missing hyperdirect `rIFG/preSMA → STN → M1` veto and stochastic stopping race.
3. **Shallow value-based attentional suppression (P4)**: Mean suppression ratio is `2.26×` (`2.84×` motion-high, `1.68×` color-high) because `dend_in` is strictly additive with no multiplicative top-down sensory gating or dynamic stopping bound.
4. **Conjunction vs. feature BOLD sign inversion (`ds003500`)**: `test_glm_conj_feat_cos = -0.547` even at `0.973` behavioral AUROC (no serial attentional binding loop).
5. **Orthogonal A1 top-down feedback (P2)**: `A → S` coupling enters A1 at `cos = -0.207` relative to speech drive (`0%` A1 white-noise false alarms), lacking generative predictive-coding feedback projections.
6. **Non-specific contrast attenuation confound (P2 AVH+ & P6 `Acc>Int`)**: Because empirical patient maps correlate `+0.48` to `+0.74` with `-Ctrl`, both opposite precision poles score positively on P2 `AVH+` (`+0.535` vs. `+0.574`) and P6 `Acc>Int` (`+0.302` vs. `+0.381`). Flat global ASD perturbation also degrades Oddball AUROC (`0.999 → 0.956`).
7. **sEEG training-patient overfitting at 800 steps**: `u11_flat_400` hits `Sp Top10 = +0.208`, `Sp Cov = +0.037 ≈ TrCov (+0.036)`, `Mu Top10 = +0.120` (100% ceiling), whereas `u11_dual_800` drives `Sp TrCov` up +49% (`+0.053`) while unseen `Sp Cov` and `Mu Top10` decline (`+0.025`, `+0.089`).
