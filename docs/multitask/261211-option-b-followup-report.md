# Option B Follow-Up Validation Synthesis (`B1 → B4`): Causal sEEG, Counterfactual Orion, Visual Binding & Perturbation Identifiability

**Date:** 2026-12-12  
**Branch:** `review_mhsa_vsearch` (Phase 0 `0d2d3e8` → B1 `9df1e7e` → B2 `b1df5f4` → B3 `68ba569` → B4 `046e42e`)  
**Continues:** [`261211-stage0-stage2-validation-report.md`](./261211-stage0-stage2-validation-report.md) (Stages 0–2 baseline campaign)  
**Verification:** `74/74` local CPU tests passed across all 8 authoritative `vbjax/tests/` suites; independent adversarial audit (`53/53` pytest + source/JSON/log cross-check) completed with `0` privacy hits and `0` active Colab sessions.  
**Primary JSON Artifacts (all tables and metrics below verified directly against these files):**
- [`results/stage2c_static_gain_and_causal_seeg.json`](./results/stage2c_static_gain_and_causal_seeg.json) (Track B1, commit `9df1e7e`)
- [`results/stage2d_orion_counterfactual_volatility.json`](./results/stage2d_orion_counterfactual_volatility.json) (Track B2, commit `b1df5f4`)
- [`results/stage2e_vsearch_binding_diagnosis.json`](./results/stage2e_vsearch_binding_diagnosis.json) (Track B3, commit `68ba569`)
- [`results/stage3_perturbation_jacobian_identifiability.json`](./results/stage3_perturbation_jacobian_identifiability.json) (Track B4, commit `046e42e`)

---

## Executive Summary & Decision Gate Scorecard

Option B executed four tightly scoped, falsifiable experiments to settle the four open mechanistic questions left at the end of Stage 2 ([`261211-stage0-stage2-validation-report.md`](./261211-stage0-stage2-validation-report.md)):

1. **Track B1 — Strictly causal `v4` sEEG + trainable `static_gain` + causal 150 ms A1 stem (`STATIC_GAIN_CLOSES_DUAL_EFFECT` / `A1_STEM_PARTIAL_OR_NULL`):** Replacing centered `resample_poly` in [`data_prep.py`](../../vbjax/app/multitask/data_prep.py) eliminated the synthetic 100 Hz pre-onset burst leak (`0.2331 → 0.0000`). On the clean causal `v4` cohort (`N=3` seeds, parameter-matched at `343,172` active params), from-scratch `precision_mode="static_gain"` matched/exceeded `dual` in mean unseen Top10 Pearson `r` (Speech `0.2344 ± 0.0030` vs. `dual 0.2238 ± 0.0280`, `none 0.2142 ± 0.0045`; Music `0.1101 ± 0.0098` vs. `dual 0.1022 ± 0.0221`), and `dual_static_clamp` beat `dual` on `3/3` seeds (`0.2304` Speech, `0.1123` Music). Adding a 150 ms causal A1 temporal stem (`seeg_a1_lags=6`, `349,316` params) gave only a non-significant `+0.0054` Speech Top10 lift (`0.2398`, closing just `15.4%` of the gap to `linear_trf500ms_fast16 = 0.2694`) and zero positive Residual-to-TRF gain (`0/12` runs). *Important caveat:* `v4` `static_gain` wins `2/3` seeds (losing `s44` and losing `0/3` on Music `covered`), and the `N=1` (`s42`) `v3` bridge showed `v3_static_gain_s42` trailing `v3_dual_s42` (`0.2260` vs. `0.2391`).
2. **Track B2 — Shortcut-free `2×2` counterfactual volatility benchmark for Orion (`RETIRE_OCCUPANCY_HEURISTIC_STATIC_SUFFICIENT`):** On a strictly energy- and probe-matched `2×2` Sensory Dispersion × Rule Volatility benchmark ([`tasks_counterfactual.py`](../../vbjax/app/multitask/tasks_counterfactual.py); `probe_only_linear` `Acc = 0.4688`, `bayes_changepoint_fit` `Acc = 0.7222`), `dual` failed the pre-declared rule against parameter-matched `static_gain` (`N=5` seeds; `Int beta_sens` `mean Δ = -0.0250`, tuple CI `[-0.0502, +0.0005]`). Moreover, an independent statistical audit confirms that across seeds (`df=4`), `dual vs none` crosses zero on `5/5` gate endpoints and `dual vs static_clamp` crosses zero on `4/5` endpoints. Critically, `dual` failed to gate out unreliable sensory probes under `high_disp_stable` (`beta_sens = 0.9237`, `NLL = 0.6881` vs. Bayes oracle `0.6249`) and while `2/5` `static_gain` seeds collapsed to a `0.6931` saddle, the `3/5` converged `static_gain` seeds outperformed `dual` (`NLL = 0.5708` vs. `0.5758`, `Int Δ(-NLL) = +0.4127` vs. `+0.3723`).
3. **Track B3 — Visual Search retinotopic binding diagnosis & local fix ([`vsearch_binding_diag.py`](../../vbjax/app/multitask/vsearch_binding_diag.py)):** Fixed shortcut-free `ds003500` failed in Stage 1B due to **H2 linear cross-slot spatial summation collapse** (Present `{(1,0)}` and Absent `{(0.5,0.5)}` sum identically prior to `V1` pooling, giving `pooled_linear_auroc = 0.5000` vs. per-slot max `1.0000`) compounded by a **2-hop `C_anat[V1,M1]=0` optimization saddle** and secondary **H3 distractor cue decay** (`0.250 → 0.056` in V1 fast heads). Adding local within-slot quadratic coincidence sharpening (`fix_a`: `conj_gain = clip(r_m * cos(m_ret, v), 0, 1)^2`, ~10 LOC) keeps raw `pooled_v1_linear_ac_auroc == 0.5000`, lifts single-task `r10` Array-Conjunction to `0.8663 ± 0.1863` (`2/3` seeds `≥ 0.9964`; `s43` remains in the saddle at `0.6029`), and raises Joint-3 Array-Conjunction (`0.6300 → 0.7225`, `s44 = 0.9411`) without hurting Oddball (`0.9983`) or 2-Back (`0.8857`). Adding slow-head consolidation (`fix_ab`) breaks the `region_rank=0` barrier (`AC = 0.7066`) but impairs continuous 2-Back updating (`0.7979`, `s44 = 0.4865`).
4. **Track B4 — Exact `jax.jvp` perturbation Jacobian SVD & clinical non-identifiability ([`perturbation_identifiability.py`](../../vbjax/app/multitask/perturbation_identifiability.py)):** **`CLOSE_CLINICAL_DISORDER_NAMING_LOW_RANK_SENSITIVITY`**. Crucially, on the primary `hrf_locked_holdout_r10_real` arm, the close was **NOT** triggered by `r_eff <= 2.0` (`low_rank_glm_triggered = false`; raw Shannon `r_eff = 2.9969` `hga_y` / `3.1710` `y_only`; unit-normalized `6.0179` / `6.4757`), though `SV1` carries `85.43%` of raw variance (`r_eff_var = 1.3442`) and `r0_tied` / `behonly` collapse below `2.0` (`1.7037` / `1.5893`). Rather, the formal close triggered decisively via **`zero_consistent_fdr05_contrasts_triggered = true`**: **`0 / 8`** passing clinical contrasts survive BH-FDR `q < 0.05` against 1,000 Moran spatial surrogates consistently across `hga_y` and gate-independent `y_only` after orthogonalizing `sim_BOLD_base`, independent `CTRL`, and `h_lvl`, and `coupling_g` / `W_loc_scale` form an exact `cos = 1.0000` algebraic duplicate.

![Option B Empirical Synthesis Summary](./option_b_followup_summary.png)

### Option B Gate Scorecard

| Track | Commit | Primary Question | Headline Quantitative Result | Formal Verdict / Action |
|---|---|---|---|---|
| **Phase 0** | `0d2d3e8` | Add `static_gain` parity control & `--seeg-a1-lags` | `active_total = 343,172` (`== dual`); `50/50` pytest | **INFRA PASS** |
| **Track B1 (Causality)** | `9df1e7e` | Remove pre-onset `resample_poly` leak in sEEG `v4` | Synthetic 100 Hz pre-onset leak: `0.0173` (`0.2331`) → **`0.0000`** | **PASS (`v4` clean)** |
| **Track B1 (`static_gain` & Stem)** | `9df1e7e` | Does `static_gain` close `dual > none` on `v4`? Does 150 ms A1 stem close TRF? | `v4` Speech Top10: `static_gain 0.2344` vs. `dual 0.2238`; `stem6 0.2398` (`-0.0296` vs. TRF, `15.4%` gap) | **`STATIC_GAIN_CLOSES_DUAL_EFFECT`** & **`A1_STEM_PARTIAL_OR_NULL`** (with `v3`/`y_only` caveats) |
| **Track B2 (Orion `2×2` CF)** | `b1df5f4` | Does dynamic `dual` beat `none`, `static_gain`, and `static_clamp` on reliability × volatility? | `dual` vs. `static_gain` `Int beta_sens`: `-0.0250` (`tuple CI -0.0502..+0.0005`); `3/5` converged `static_gain` NLL `0.5708` < `dual 0.5758` | **`RETIRE_OCCUPANCY_HEURISTIC_STATIC_SUFFICIENT`** |
| **Track B3 (`ds003500` Binding)** | `68ba569` | Root-cause & fix Visual Search binding failure without shortcuts | Pooled V1 linear `= 0.500`; `fix_a` single `r10` AC `0.8663` (`2/3 ≥ 0.996`); Joint-3 AC `0.6300 → 0.7225` | **ROOT-CAUSED (H2+Saddle); ADOPT `fix_a` ONLY** |
| **Track B4 (Jacobian SVD)** | `046e42e` | Check intrinsic perturbation rank & FDR significance on `8/60` contrasts | Primary `r10_real` `r_eff = 3.00`/`3.17` (`low_rank=False`, `SV1 = 85.4%`); **`0 / 8` contrasts pass Moran FDR `q < 0.05`** | **`CLOSE_CLINICAL_DISORDER_NAMING_LOW_RANK_SENSITIVITY`** |

---

## Track B1 — Causal `v4` sEEG, From-Scratch `static_gain` Control & 150 ms A1 Stem

### 1.1 Causal HGA Remediates `v3` Future Leakage (`0.2331 → 0.0000`)

In [`vbjax/app/multitask/data_prep.py`](../../vbjax/app/multitask/data_prep.py) (`_extract_subject_hga_40hz_causal`), we replaced centered `resample_poly` downsampling and epoch-mean DC removal with causal initial-sample anchoring (`x[:, :1]`), two-stage causal `sosfilt` bandpass/lowpass filtering at 1000 Hz, and exact floor-stride ZOH decimation (`[::25]`), rebuilding clean anonymized `v4` epochs (`SHA-256: eae5866520e75b40...`).

- **Synthetic 100 Hz burst causality audit** (`test_multitask_seeg_causality.py`, `15/15` passing): post-onset burst peak is `13.4074` (`causal_zoh_1khz_decim25_init_dc`), while pre-onset max across all bins `< 120` dropped from **`0.2331`** (`1.73%` of peak in `v3`) to exactly **`0.0`** in `v4`.
- **Exact parameter parity** (`count_trainable_params`): `dual` = **`343,172`**, `static_gain` = **`343,172`** (`none = 343,072`), and `static_gain_stem6` (`--seeg-a1-lags 6`) = **`349,316`** (`+6,144` causal auditory lag weights).

### 1.2 Causal `v4` Multi-Seed Comparison (`N=3`, Unseen 5-Patient Cohort, `w0=20`, `linear_y`)

| Model / Baseline (`v4`) | Speech Top10 `r` | Speech Aud `r` | Speech Top10 `R²` | Speech Cov wMSE | Music Top10 `r` | Music Aud `r` | Music Top10 `R²` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero Baseline | 0.0000 | 0.0000 | -0.0052 | 0.9726 | 0.0000 | 0.0000 | -0.0081 |
| `linear_lag0_fast16` | 0.1773 | 0.1200 | +0.0376 | 0.9668 | 0.0118 | 0.0136 | +0.0061 |
| **`linear_trf500ms_fast16`** | 0.2694 | 0.1943 | +0.0882 | 0.9594 | 0.1086 | 0.0737 | -0.0907 |
| CT-MHSA `none` (`N=3`) | 0.2142 ± 0.0045 | 0.1491 ± 0.0023 | +0.0379 | 0.9702 | 0.0846 ± 0.0281 | 0.0702 ± 0.0087 | +0.0149 |
| CT-MHSA `dual` (`N=3`) | 0.2238 ± 0.0280 | 0.1449 ± 0.0223 | +0.0478 | 0.9713 | 0.1022 ± 0.0221 | 0.0597 ± 0.0181 | +0.0238 |
| CT-MHSA `dual` + Static Clamp (`N=3`) | 0.2304 ± 0.0215 | 0.1491 ± 0.0239 | +0.0528 | 0.9671 | 0.1123 ± 0.0163 | 0.0713 ± 0.0145 | +0.0270 |
| **CT-MHSA `static_gain` (`N=3`)** | 0.2344 ± 0.0030 | 0.1547 ± 0.0031 | +0.0582 | 0.9684 | 0.1101 ± 0.0098 | 0.0732 ± 0.0181 | +0.0262 |
| CT-MHSA `static_gain_stem6` (`N=3`) | 0.2398 ± 0.0024 | 0.1674 ± 0.0057 | +0.0570 | 0.9659 | 0.1016 ± 0.0022 | 0.0824 ± 0.0055 | +0.0163 |

### 1.3 Paired Comparisons & Critical Mechanistic Disclosures (Track B1)

- **`static_gain` vs. `dual` on `v4`:** On unseen-cohort seed means (`paired_bootstrap_unseencohort`), `static_gain − dual` gives **`+0.0106`** (`95% CI [+0.0021, +0.0205]`) on Speech Top10 and **`+0.0080`** (`95% CI [-0.0018, +0.0180]`) on Music Top10, while `static_gain − none` is **`+0.0202`** (`[+0.0119, +0.0293]`) on Speech Top10 and **`+0.0256`** (`[+0.0151, +0.0350]`) on Music Top10. Likewise, post-hoc `dual_static_clamp` beats dynamic `dual` on `3/3` seeds on both Speech (`0.2304` vs. `0.2238`) and Music (`0.1123` vs. `0.1022`).
- **Three essential caveats (from source & adversarial audit):**
  1. **`v4` seed & subset heterogeneity:** `static_gain` beats `dual` on only `2/3` seeds on Top10 (`s44` `dual` wins Speech `0.2527` vs. `0.2359` and Music `0.1242` vs. `0.1013`), and **Music `covered` `r` loses `0/3` seeds to `dual`** (`mean Δ = -0.0074`, `95% CI [-0.0132, -0.0007]`). Note also that epoch-resampling bootstrap treats the `N=3` training seeds as fixed.
  2. **`v3` bridge reversal (`N=1` `s42`):** On the legacy `v3` bundle (only `s42` was run for `static_gain`), `v3_static_gain_s42` *trailed* `v3_dual_s42` on Speech Top10 (`0.2260` vs. `0.2391`, `Δ = -0.0131`, CI `[-0.0269, +0.0040]`), Speech Auditory (`0.1537` vs. `0.1733`), and Speech Covered (`0.0275` vs. `0.0413`), and tied Music Top10 (`0.1144` vs. `0.1145`). Thus, the from-scratch `static_gain` advantage holds strictly on causal `v4` (`2/3` seeds) plus static clamp (`3/3` on both `v4` and `v3`).
  3. **Gate polarity & `hga` readout asymmetry:** Under gate-independent `y_only` evaluation on `v4` Speech Top10, `dual` (`0.2180`, `[0.1758, 0.2308, 0.2474]`, winning `2/3` seeds `s43, s44`) slightly matches/edges `static_gain` (`0.2175`, `[0.2316, 0.2096, 0.2114]`), confirming that part of `static_gain`'s `hga` edge reflects direct scaling in `hga_dendritic = mean(0.25*|y_ret| + |gate*y_err| + |tonic_mod|)` (`gate` free per-parcel polarity in `static_gain` vs. depth-coupled `h_l` polarity in `dual`).
- **`static_gain_stem6` (`A1_STEM_PARTIAL_OR_NULL`):** Adding 6 causal 25 ms A1 taps closes only `15.4%` (`0.2344 → 0.2398`, `Δ = +0.0054 [-0.0075, +0.0193]`) of the Speech Top10 gap to `linear_trf500ms_fast16` (`0.2694`), remains **`-0.0296`** (`[-0.0492, -0.0117]`) below TRF (`Auditory: +0.0127`, `Music Top10: -0.0086`), and fails **`12/12`** Residual-to-TRF tests on `v4` (all Speech `top10` residual `r ≤ -0.029`).

---

## Track B2 — Matched Counterfactual Volatility Benchmark for Orion

### 2.1 Shortcut-Free `2×2` Counterfactual Task Design & Observer Bounds

In [`vbjax/app/multitask/tasks_counterfactual.py`](../../vbjax/app/multitask/tasks_counterfactual.py), paired counterfactual trials flip Cue Reliability (`low_disp` vs. `high_disp`, precision `q ∈ {0.98, 0.58}`) and Rule Volatility (`stable` vs. `volatile`, flip hazard `1 - q_rule ∈ {0.02, 0.40}`) while holding prior energy, cue amplitude, timing, and probe vector strictly equal (`max |Δcontext energy| <= 6.1e-5`, bitwise identical probes; [`test_multitask_counterfactual.py`](../../vbjax/tests/test_multitask_counterfactual.py), `6/6` passing).

| Model / Observer (`B2`) | Mean NLL ↓ | Mean Acc ↑ | AUROC ↑ | `2×2` Int `Δ(-NLL)` ↑ | `2×2` Int Acc ↑ | `2×2` Int `β_sens` ↑ | `high_disp_stable` NLL / `β_sens` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `probe_only_linear` (shortcut bound) | 0.6958 | 0.4688 | 0.4687 | +0.0000 | +0.0000 | -0.0111 | 0.6958 / 0.0028 |
| `causal_fir` (static linear baseline) | 0.6626 | 0.6348 | 0.6331 | -0.0100 | -0.0234 | +0.0062 | 0.6536 / 0.0031 |
| CT-MHSA `none` (`N=5`) | 0.6169 ± 0.0452 | 0.6502 ± 0.0329 | 0.6892 | +0.2334 ± 0.2036 | +0.2414 | +0.1989 ± 0.2660 | 0.6820 / 0.5709 |
| CT-MHSA `static_gain` (`N=5`, all*) | 0.6197 ± 0.0675 | 0.6152 ± 0.0985 | 0.6560 | +0.2476 ± 0.2265 | +0.2094 | +0.3084 ± 0.4194 | 0.6848 / 0.5093 |
| CT-MHSA `dual` + Static Clamp (`N=5`) | 0.5847 ± 0.0256 | 0.6883 ± 0.0204 | 0.7327 | +0.3404 ± 0.0728 | +0.3227 | +0.2393 ± 0.4909 | 0.6854 / 0.8206 |
| CT-MHSA `dual` (`N=5`) | 0.5758 ± 0.0245 | 0.6939 ± 0.0168 | 0.7331 | +0.3723 ± 0.0602 | +0.3617 | +0.2835 ± 0.5367 | 0.6881 / 0.9237 |
| *`static_gain` (`3/5` converged: `s42,s45,s46`)* | *0.5708* | *0.6865* | — | *+0.4126* | — | *+0.5140* | — |
| `bayes_changepoint_fit` (observable Bayes) | 0.5178 | 0.7222 | 0.7531 | +0.4749 | +0.3184 | +3.0861 | 0.6327 / 0.2144 |
| `bayes_oracle` (latent-regime upper bound) | 0.5105 | 0.7251 | 0.7551 | +0.4667 | +0.3066 | +2.5646 | 0.6249 / 0.3097 |

### 2.2 Gate Falsification, Seed-Level CIs & Why Dynamic Orion Precision Failed

- **Pre-declared gate failed → `RETIRE_OCCUPANCY_HEURISTIC_STATIC_SUFFICIENT`:** Parameter-matched `dual` (`326,998` circuit-active / `329,247` `active_total` params) vs. `static_gain` (`326,998` / `329,247` params) failed the `2×2` `Int beta_sens` criterion even under optimistic tuple bootstrapping (`mean Δ = -0.0250`, `tuple CI [-0.0502, +0.0005]`).
- **Seed-level vs. tuple-level confidence intervals (`N=5`, `df=4` audit safeguard):** Treating the 5 training seeds as fixed under `tuple_boot_ci95` masks large across-seed variance. Using proper paired `seed_paired_t_ci95`:
  - **`dual − none` crosses zero on `5/5` gate endpoints:** `cf_acc` `mean +0.0437` (`seed t [-0.0037, +0.0912]`), `cf_neg_nll` `+0.0411` (`[-0.0079, +0.0902]`), `int_neg_nll` `+0.1389` (`[-0.0635, +0.3413]`), `int_acc` `+0.1203` (`[-0.1206, +0.3612]`), `int_beta_sens` `+0.0846` (`[-0.3125, +0.4816]`).
  - **`dual − static_clamp` crosses zero on `4/5` gate endpoints:** `cf_acc` `+0.0057` (`2/5` seeds, `seed t [-0.0143, +0.0256]`), `cf_neg_nll` `+0.0089` (`[-0.0053, +0.0230]`), `int_acc` `+0.0391` (`[-0.0299, +0.1080]`), `int_beta_sens` `+0.0441` (`[-0.0159, +0.1041]`); only `int_neg_nll` (`+0.0319`, `5/5`, `[+0.0040, +0.0599]`) and `mean_beta_sens` (`+0.0967`, `[+0.0460, +0.1474]`) clear zero across seeds.
- **`static_gain` bimodal `2/5` saddle vs. converged sufficiency:** `static_gain` stalled at the constant-logit `0.6931` saddle on `s43` (`Acc = 0.4980`) and `s44` (`0.5186`), dragging down its 5-seed mean (`Acc = 0.6152`), whereas the `3/5` converged seeds (`s42, s45, s46`) outperformed `dual` (`mean NLL = 0.5708` vs. `0.5758`, `Int Δ(-NLL) = +0.4126` vs. `+0.3723`, `Int beta_sens = +0.5140` vs. `+0.2835`). Alongside `dual_static_clamp` (`0/5` saddles, `NLL = 0.5847`, `Int Δ(-NLL) = +0.3404`), almost the entire nonlinear interaction comes from the **base CT-MHSA recurrent state `M` plus static gain**, not dynamic precision gating.
- **Why dynamic Orion precision (`M(t)`) fails mechanistically:** Because CT-MHSA injects raw external probe drive `x` directly at V1 without gating incoming feed-forward probe weight by sensory dispersion, `dual` failed to down-weight unreliable sensory probes on `high_disp_stable` in `4/5` seeds (`s42–s45` `beta_sens = 0.90–1.15`, `mean NLL = 0.6881` — worse than `causal_fir 0.6536` and `bayes_oracle 0.6249`). Nearly all of `dual`'s `mean int_beta_sens = 0.2835` stems from one seed (`s46 = 1.2394` vs. `[0.0371, 0.0119, 0.1280, 0.0008]`), and `prec_log_beta` barely moved from `0.5` (`0.418–0.544`).

---

## Track B3 — Visual Search Retinotopic Binding Failure Diagnosis (`ds003500`)

### 3.1 Root-Cause Diagnosis: H2 Cross-Slot Linear Collapse + H1 2-Hop Saddle + H3 Cue Decay

Auditing Stage 1B checkpoints and running a 12-run single-task H1 sweep + mechanistic probes (`6/6` tests passing in [`test_vsearch_binding.py`](../../vbjax/tests/test_vsearch_binding.py)) established three interacting causes behind `ds003500`'s Stage 1B failure:

1. **Primary architectural bottleneck — H2 Linear cross-slot summation collapse (`pooled_v1_linear_ac_auroc = 0.5000`):** Across all `453` Array-Conjunction trials, summing left/right retinotopic V1 slots linearly maps Target+Lure `{(1,0)}` and Conjunction-Absent `{(0.5,0.5)}` to the exact same feature vector, locking linear readout at `0.5000` (vs. per-slot nonlinear template matcher `1.0000`). Downstream frozen linear ridge probes on Stage 1B `r10_real` sat near chance (`v1_concat = 0.5077`, `v1_pooled = 0.5515`, `m1_y = 0.6201`, `assoc_y = 0.5562`).
2. **H1 Training-regime `2`-hop saddle (`C_anat[V1,M1] = 0`):** Single-task `r0` (`tie_regions=True`) remained strictly locked at chance across all 12 H1 sweeps (`overall 0.4977–0.5174`, `AC 0.4899–0.5080`) and 1500-step `baseline_r0` (`0.5035 / AC 0.5041`). Single-task `r10` faces a ~600–800 step `V1 → Assoc → M1` saddle (`1/3` baseline seeds escaping).
3. **H3 Secondary fast-head distractor cue decay:** In tied/low-rank models, V1 fast-head target-vs-distractor cosine margin decayed sharply between search step `t9` and `t20` (`r10_real: 0.2500 → 0.0560`, `r0_tied: 0.3995 → 0.1248`), while PFC held near-zero cue margin (`-0.0373` to `+0.0143`).

### 3.2 Minimal Targeted Fixes & Joint 3-Task Non-Regression ([`vsearch_binding_diag.py`](../../vbjax/app/multitask/vsearch_binding_diag.py))

- **`fix_a` (recommended minimal ~10 LOC local wrapper):** Before `C_eff` spatial summation in V1, applies within-slot local dendritic coincidence sharpening `conj_gain = clip(r_m * cos(m_ret, v), 0, 1)^2` on `o_ret`, forcing high activation only when *both* color and orientation cues coincide inside the *same* retinotopic slot.
- **`fix_ab` (`fix_a` + slow-head write suppression `fix_b`):** Slow-head gating unlocks `region_rank=0` (`fix_ab_r0`) cleanly in single-task search, **but hurts continuous working memory updating in 2-Back** (`ds000148`).

| Variant & Regime (`B3`) | `ds003500` Overall AUROC | `Array-Conjunction` AUROC | Per-Seed AC (`s42, s43, s44`) | `ds000116` Oddball | `ds000148` 2-Back | Pooled V1 Lin AC |
|---|---:|---:|---|---:|---:|---:|
| Stage 1B `r10_real` checkpoint | 0.5859 | 0.5323 | single ckpt | — | — | 0.500 |
| Single-task `baseline_r0` (1500 steps) | 0.5035 ± 0.0127 | 0.5041 ± 0.0275 | `0.535, 0.468, 0.509` | — | — | 0.500 |
| Single-task `fix_ab_r0` (1500 steps) | 0.7268 ± 0.1688 | 0.7066 ± 0.1565 | `0.902, 0.698, 0.519` | — | — | 0.500 |
| Single-task `baseline_r10` (1500 steps) | 0.6887 ± 0.2183 | 0.6924 ± 0.2132 | `0.550, 0.994, 0.533` | — | — | 0.500 |
| Single-task `fix_b_r10` (1500 steps) | 0.6804 ± 0.2251 | 0.6824 ± 0.2211 | `0.531, 0.995, 0.521` | — | — | 0.500 |
| **Single-task `fix_a_r10` (1500 steps)** | 0.8713 ± 0.1798 | 0.8663 ± 0.1863 | `0.996, 0.603, 1.000` | — | — | 0.500 |
| Single-task `fix_ab_r10` (1500 steps) | 0.7883 ± 0.1517 | 0.7615 ± 0.1701 | `0.615, 0.669, 1.000` | — | — | 0.500 |
| Joint-3 `baseline_r10_joint3` (600 steps*) | 0.7318 | 0.6300 | `0.698, 0.614, 0.579` | 0.9996 | 0.9020 | 0.500 |
| Joint-3 `fix_ab_r10_joint3` (600 steps*) | 0.6931 | 0.6430 | `0.698, 0.763, 0.469` | 0.9848 | 0.7979 | 0.500 |
| **Joint-3 `fix_a_r10_joint3` (600 steps*)** | 0.7576 | 0.7225 | `0.565, 0.662, 0.941` | 0.9983 | 0.8857 | 0.500 |

*Disclosures:* **(1) Raw-input shortcut invariance holds:** `pooled_v1_linear_ac_auroc == 0.5000` across every run; the downstream probe `m1_y = 0.9998` / `assoc_y = 0.9996` (`v1_pooled = 0.9995`) reflects post-nonlinear firing rate separation after within-slot `conj_gain`. **(2) Seed escape variance remains:** Single-task `fix_a_r10` solved `2/3` seeds (`0.9964, 0.9996`) with `s43` remaining in the 2-hop saddle (`0.6029`), and in 600-step Joint-3 (`--fix-n-steps 600`, vs. `min(fix_n_steps, 800)` CLI cap), `s44` reached `AC = 0.9411` (`overall = 0.9629`) while `s42` trailed baseline (`0.5648` vs. `0.6977`). **(3) Connectivity asymmetry under slot swap:** Due to left/right Schaefer-100 structural asymmetry across `V1_NODES` (column sums `0.548–0.691`), per-trial probability differs under slot swap (`max_prob_abs_diff = 0.615–0.891`), while discrimination AUROC stays invariant (`1.0000 → 0.9925` in `fix_a_r10`; `0.9110 → 0.9152` in `fix_ab_r0`).

---

## Track B4 — Perturbation Jacobian SVD & Clinical Identifiability Check

### 4.1 Exact Jacobian SVD & Axis Collinearity Across Readouts and Capacities

Using exact `jax.jvp` forward-mode derivatives (`7/7` finite-difference, collinearity, and Moran tests passing in [`test_perturbation_identifiability.py`](../../vbjax/tests/test_perturbation_identifiability.py)) across 20 standardized intrinsic circuit axes (+10% log-scale perturbations) evaluated on `hrf_locked_holdout_r10_real`, `r0_tied`, and `behonly_all_r10_real` under both `hga_y` and gate-independent `y_only`, after projecting out nuisance baselines (`-sim_BOLD_base`, independent `CTRL`, and parcel hierarchy `h_lvl`):

| Stage 1B Arm & Readout (`glm_5contrasts_resid`) | `SV1` Var % | `SV2` Var % | Raw Shannon `r_eff` | Raw Var `r_eff_var` | Unit-Norm `r_eff` | Contrasts `q < 0.05` (CV) |
|---|---:|---:|---:|---:|---:|---:|
| `r10_real` (`hga_y`, primary) | 85.43% | 11.75% | 2.9969 | 1.3442 | 6.0179 | **0 / 8** |
| `r10_real` (`y_only`, gate-indep.) | 83.32% | 13.42% | 3.1710 | 1.4034 | 6.4757 | **0 / 8** |
| `r0_tied` (`hga_y`) | 98.19% | 0.88% | 1.7037 | 1.0371 | 5.3589 | **0 / 8** |
| `r0_tied` (`y_only`) | 98.47% | 0.71% | 1.6554 | 1.0313 | 5.2007 | **0 / 8** |
| `behonly_all` (`hga_y`) | 95.05% | 4.81% | 1.5893 | 1.1041 | 2.3347 | **0 / 8** |
| `behonly_all` (`y_only`) | 95.26% | 4.61% | 1.5778 | 1.0994 | 2.4564 | **0 / 8** |

### 4.2 Empirical Alignment on the `8 / 60` Passing Clinical Contrasts (Moran Surrogates)

| Clinical Contrast (`r10_real`, indep. `ctrl_test`) | Raw CV `r` (`hga_y`) | Resid CV `r` (`hga_y`) | Moran FDR `q` (`hga_y`) | Resid CV `r` (`y_only`) | Moran FDR `q` (`y_only`) | Resid `p95` Null (`y_only`) |
|---|---:|---:|---:|---:|---:|---:|
| `p3_schz_glm_sw_ns` | +0.4126 | +0.2838 | 0.6953 | +0.4726 | 0.3703 | 0.4688 |
| `p3_bip_glm_incong_cong` | +0.1633 | +0.1708 | 0.6953 | +0.1965 | 0.3743 | 0.3244 |
| `p5_bip_glm_risk_param` | +0.2733 | +0.1008 | 0.6953 | +0.3244 | 0.3703 | 0.3838 |
| `p3_schz_glm_incong_cong` | +0.2162 | +0.1019 | 0.8083 | -0.1851 | 0.9670 | 0.3847 |
| `p2_avhp_glm_sent_gt_rev` | +0.1154 | +0.2323 | 0.6953 | +0.2357 | 0.3743 | 0.3773 |
| `p3_schz_fc` | +0.2599 | +0.1605 | 0.9550 | +0.1021 | 0.5286 | 0.1728 |
| `p5_schz_fc` | +0.2656 | +0.2771 | 0.0799 | +0.2082 | 0.3703 | 0.2244 |
| `p2_avhm_fc` | +0.2688 | +0.2127 | 0.6953 | +0.2136 | 0.3743 | 0.2549 |

### 4.3 Critical Framing Safeguards (Why Clinical Naming Must Close)

1. **How the formal gate triggered (`low_rank_glm_triggered = false`, `zero_consistent_fdr05_contrasts_triggered = true`):** On `hrf_locked_holdout_r10_real`, Shannon spectral entropy `r_eff` (`3.00` `hga_y`, `3.17` `y_only`; unit-normalized `6.02` / `6.48`) exceeds `2.0`, so `r10_real` itself is **not** strictly rank-1 in unweighted entropy—even though `SV1` holds `85.4%` (`hga_y`) / `83.3%` (`y_only`) of perturbation variance (`r_eff_var = 1.34` / `1.40`) and reduced-capacity `r0_tied` (`1.70`) / `behonly` (`1.59`) drop `< 2.0`. The decisive trigger closing clinical disorder naming is that **`0 / 8`** passing clinical contrasts achieve Moran-null BH-FDR significance (`q < 0.05`) across `hga_y` and `y_only` after removing `-sim_BOLD_base`, `ctrl_test`, and `h_lvl` (the strongest individual signals—`p5_schz_fc` `hga_y` `r=+0.2771, q=0.0799` and `p3_schz_glm_sw_ns` `y_only` `r=+0.4726, q=0.3703`—fail both cross-readout consistency and FDR; `0/6` cross-contrast same-disorder transfer pairs pass, and `r0_tied` shows 4 in-sample subspace `q=0.036` hits that vanish under Ridge CV `0/8`).
2. **Algebraic duplicate axis & intrinsic collinearity:** Because `dend_in = W_loc @ (coupling_g * net_in)`, `coupling_g` and `W_loc_scale` have exact cosine **`+1.0000`** (verified on saved Jacobians where dropping duplicate `W_loc_scale` lifts `glm_5contrasts_raw` `r_eff` from `3.48 → 4.07`). Even after removing that redundancy, strong genuine dynamical collinearity persists (`gamma_assoc` vs. `dt_gamma_slow` `cos = +0.9861`, vs. `prec_log_beta_assoc` `+0.9192`, vs. `W_Y_scale` `-0.7148`), rendering independent single-disorder parameter identification ill-posed without task-specific BOLD sensitivity.

---

## Consolidated Architectural & Scientific Take-Aways

Together with Stages 0–2, Option B establishes a clean empirical foundation with zero remaining known leaks or shortcuts:

1. **Retire dynamic Orion `M(t)` precision gating for now:** Across both intracranial sEEG (Stage 2B + B1) and a purpose-built counterfactual `2×2` volatility benchmark (B2), dynamic `M(t)` gating fails to outperform parameter-matched static gain + base CT-MHSA adaptation (`v4` Speech `static_gain 0.2344` vs. `dual 0.2238`; `B2` `3/5` converged `static_gain NLL 0.5708` vs. `dual 0.5758`, `static_clamp 0/5` saddles). Future precision work should look at gating *direct feed-forward sensory drive `x`* cleanly and avoiding non-adaptive `M(t)` noise injection.
2. **Local feature-conjunction circuit (`fix_a`) works for retinotopic binding—only if paired with better credit assignment:** Within-slot quadratic coincidence sharpening breaks the H2 linear summation barrier (`0.500 → 0.996` when escaping the saddle) without violating shortcut bounds or hurting Oddball/2-Back, whereas slow-head write clamping (`fix_b`) creates a 2-Back working-memory regression.
3. **Stop chasing TRF-beating causal Speech stems or clinical parameter naming before solving the underlying representation gap:** A local 150 ms causal A1 stem closes only `15.4%` of the sEEG TRF gap (and helps Music `0%`), and macroscopic clinical perturbations cannot be uniquely identified or validated against Moran nulls while held-out task-specific BOLD/FC generalization itself remains null.
