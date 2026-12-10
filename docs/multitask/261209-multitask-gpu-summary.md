# Multi-Task Cortico-Thalamic MHSA: Architecture Stabilization, GPU Benchmarks & 4-Dataset Pilot

**Date:** 2026-12-09  
**Branch:** `review_mhsa_vsearch`

## 1. Overview

This document summarizes the stabilized task-general Cortico-Thalamic Multi-Head Self-Attention (`MultiTaskCTMHSA`) microcircuit, its CPU/GPU test and `pytest-benchmark` suite, Colab GPU validation experiments, and the initial unified 4-dataset GPU trainer combining public OpenNeuro neuroimaging datasets (`ds000116`, `ds000148`, `ds003500`) with strictly anonymized cohort-pooled intracranial sEEG High-Gamma Activity (`70–150 Hz`) speech epochs on `Schaefer-100`.

### Code Layout
- Core architecture: [multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py)
- Offline data prep (OpenNeuro + anonymized sEEG epochs): [data_prep.py](../../vbjax/app/multitask/data_prep.py)
- Unified 4-task GPU trainer & CLI: [trainer.py](../../vbjax/app/multitask/trainer.py), [run_train.py](../../vbjax/app/multitask/run_train.py)
- Behavioral, stability & checkpoint equivalence tests: [test_multitask_ct_mhsa.py](../../vbjax/tests/test_multitask_ct_mhsa.py), [test_multitask_trainer.py](../../vbjax/tests/test_multitask_trainer.py)
- CPU/GPU `pytest-benchmark` suite: [test_multitask_ct_mhsa_bench.py](../../vbjax/tests/test_multitask_ct_mhsa_bench.py)

---

## 2. Stabilized Core Architecture (`MultiTaskCTMHSA`)

One invariant whole-brain microcircuit operates across all $N$ cortical regions with zero task-specific recurrent layers:
1. **Exponent-2 Carandini–Heeger Naka-Rushton normalization** (`naka_rushton_n2`): exact $f(0) = 0$ and $J(0) = 0$ resting fixed-point stability with $O(1)$ gain on attenuated multi-hop cortical signals.
2. **Scale-invariant lateral inhibition** (`lateral_inhibit_normalize`): amplitude-invariant sparse `Q`/`K` normalization across cortical hops.
3. **AC-coupled transient vs. slow tonic split** (`x_ac` vs. `x_bar`): high-pass transient drives `(Q, K, V)` while slow tonic context drives signed E/I (`tanh`) head gates (`gate_ret`, `gate_err`), isolating tonic `PFC` rule cues from fast memory writes.
4. **Decoupled multi-timescale associative memory (`M`) & dual output ports**: frozen `(W_K, W_V)` with logarithmically spaced per-head decay $\tau_h$ scaled by cortical hierarchy `h_lvl`, retrieval port `W_Y` (`M @ Q`), and prediction-error port `W_E` (`relu(V - M @ K)`).
5. **Bounded dual Rényi synaptic precision gating** (`precision_mode="dual"`): divisive dampening by active dispersion in sensory cortex and bounded cohort-gated novelty gain (`∈ [0.5, 2.0]`, `prec_log_beta ∈ [-3.0, 2.5]`) in associative cortex.
6. **Canonical delay shift register & long-horizon BPTT**: exact 2-pass cached-carry parallel chunking (`collect_chunk_carries` + `rollout_parallel_chunks`) with 2-level nested checkpointing (`checkpoint_block`, `inner_checkpoint=True` default) and `accumulated_chunk_bptt`.

All 8 unit tests in [test_multitask_ct_mhsa.py](../../vbjax/tests/test_multitask_ct_mhsa.py) and the trainer round-trip test in [test_multitask_trainer.py](../../vbjax/tests/test_multitask_trainer.py) pass on both CPU and Colab GPU.

---

## 3. CPU vs. Colab NVIDIA L4 Benchmarks & `575 s` sEEG Scaling

Measured on CPU (`JAX 0.10.2`, `XLA_FLAGS=""`) vs. Colab NVIDIA L4 (`23 GB`, `JAX 0.11.1`):

| Benchmark (`dt = 25 ms`, `max_lag = 3`) | CPU (median) | Colab L4 (median) | Speedup |
|---|---:|---:|---:|
| `micro_step` (`N=76, B=16`) | `7.655 ms` | `0.424 ms` | `18.1×` |
| `micro_step` (`N=150, B=16`) | `12.429 ms` | `0.417 ms` | `29.8×` |
| `serial_1x4000` (`N=150`, `100 s` forward) | `6,562 ms` | `189.1 ms` | `34.7×` |
| `parallel_16x250` (`N=150`, `100 s` forward) | `2,451 ms` | `29.0 ms` | `84.5×` (`6.5×` vs. serial L4) |
| `bptt_grad` (`N=76, B=16, T=128`) | `3,201 ms` | `42.4 ms` | `75.5×` |
| `seeg_chunked_bptt` (`N=150, 16×250, blk=0`) | `11,127 ms` | `172.6 ms` | `64.5×` |

### Full `575 s` (`23,000` steps, `Destrieux-150`, `104`-ch sEEG) BPTT & Precision Sweep (L4)
Single-level `lax.scan` over `23,000` steps previously OOMed at `15.88 GiB` carry tape. With 2-level nested checkpointing (`inner_checkpoint=True`) and `accumulated_chunk_bptt`:

| Configuration (`23,000` steps = `575 s`) | Compile | BPTT Step | Peak VRAM | `y` Rel Err vs. `fp32` | Grad Cosine vs. `fp32` |
|---|---:|---:|---:|---:|---:|
| `fp32_nested_46x500_blk25` (`inner=True`) | `31.2 s` | `1,643.5 ms` | `3.85 GiB` | `0.0` | `1.000000` |
| `tf32_nested_46x500_blk25` (`inner=True`) | `13.5 s` | `1,561.3 ms` | `3.85 GiB` | `1e-5` | `0.999996` |
| `bf16_nested_46x500_blk25` (`inner=True`) | `13.6 s` | `1,568.5 ms` | `3.85 GiB` | `1e-5` | `0.999996` |
| `fp32_mb_2x23x500_blk0` (micro-batched) | `29.2 s` | `1,206.1 ms` | `9.99 GiB` | `0.0` | `1.000000` |
| `bf16/tf32_mb_4x23x250_blk0` (micro-batched) | `11.7 s` | `1,122.4 ms` | `6.13 GiB` | `1e-5` | `0.999903` |

---

## 4. Validation Experiments (Tests 1–4)

1. **Test 1 — Whole-Brain `Schaefer-100` 4-Task Convergence & Ablation**:
   - Exposed an unbounded `assoc_gate` / `prec_log_beta` instability on `N=100` (fixed via bounded `assoc_gate ∈ [0.5, 2.0]`).
   - Ablating the prediction-error port (`use_error_port=False`) dropped joint mean AUROC from `0.729` to `0.525` (`aud_oddball` `1.000 → 0.616`, `vis_2back` target-vs-lure `0.894 → 0.540`).
2. **Test 2 — Synthetic `575 s` (`Destrieux-150`) Teacher–Student & Carry-Refresh Sweep**:
   - Refreshing `carry_bank` every `R = 10` steps matched `R = 1` identically (`-95.17%` train MSE, held-out `75 s` unbroken serial-rollout `r = 0.9801` vs. `0.9802`) while cutting walltime `35.6%` (`1.37 s/step` vs. `2.13 s/step`).
   - Note: `conn_recovery_r` remained low (`0.061`) at 60 steps without structural sparsity regularization because unconstrained local weights `(W_Q, W_Y, W_E, W_loc)` absorb variance faster than `conn_log_mult`.
3. **Test 3 — Precision & Checkpointing Sweep**: see table in Section 3.
4. **Test 4 — Public OpenNeuro 3-Dataset Pilot (`ds000116`, `ds000148`, `ds003500`)**:
   - Per-task normalized gradient balancing (`g_k / ‖g_k‖`) resolved opposing visual task gradients (`ds003500` AUROC `0.521 → 0.9997`, `ds000116` `0.820 → 1.000`, `ds000148` `0.540 → 0.733`), and scaling to `d_model=64, n_heads=8` further lifted `ds000148` (`0.859` AUROC, `0.828` Lure–Dist GLM).

---

## 5. Initial 4-Dataset Pilot (OpenNeuro + Anonymized `40 Hz` sEEG Speech HGA)

Trained on Colab T4 (`16 GB`) using `Schaefer-100` (`d_model=64, n_heads=8`, `3.24 GiB` peak VRAM). Anonymized sEEG speech HGA (`70–150 Hz`, `40 Hz`) was pooled across `16` train vs. `5` unseen test subjects (`88/100` covered parcels, `91` shuffled `5.0 s` train epochs, `23` held-out tail epochs).

| Held-Out Metric | Human Split-Half Ceiling | `seeg_only` (`350` st, `lr=3.5e-3`) | `openneuro_only` (`350` st, `lr=3.5e-3`) | `joint_4task` (`500` st, `lr=4.5e-3`, `w_seeg=2`) |
|---|---:|---:|---:|---:|
| **`sEEG` Speech** Tail `r` (top-10, unseen cohort) | `0.3917` | `0.2644` | `-0.0120` | `0.2658` |
| `sEEG` Speech Tail `r` (aud/temp, unseen cohort) | — | `0.2094` | `-0.0067` | `0.2135` |
| `sEEG` Speech Tail `r` (all 88 parcels, unseen cohort) | `0.1776` | `0.0469` | `0.0059` | `0.0569` |
| `ds000116` Beh AUROC / GLM / P300 / FC | `— / 0.855 / 0.504 / —` | `0.523 / 0.123 / -0.155 / 0.003` | `1.000 / 0.828 / 0.512 / 0.867` | `1.000 / 0.836 / 0.520 / 0.885` |
| `ds000148` Beh / Tgt-vs-Lure / GLM-TD / GLM-LD / FC | `— / — / 0.948 / 0.940 / —` | `0.468 / 0.527 / 0.176 / -0.023 / 0.078` | `0.820 / 0.705 / 0.781 / 0.794 / 0.713` | `0.826 / 0.777 / 0.889 / 0.857 / 0.758` |
| `ds003500` Beh AUROC / GLM-AS / FC | `— / 0.960 / —` | `0.459 / 0.410 / 0.145` | `1.000 / 0.960 / 0.890` | `1.000 / 0.959 / 0.919` |

### Open Methodological Caveats (Addressed in Section 6)
- **Step/LR mismatch**: `joint_4task` ran `500` steps at `lr_max=4.5e-3` whereas `seeg_only` and `openneuro_only` ran `350` steps at `lr_max=3.5e-3` on a single seed (`42`).
- **sEEG edge-ringing & leakage**: Computing `parcel_split_r` and z-scores *before* stripping `filtfilt`/`hilbert` margins (`margin=50`) inflated `parcel_split_r` `5×` (`0.178` vs. true `0.035`).
- **OpenNeuro shortcuts & memorization**: `2.99M` untied per-region weights memorized static train maps (`TRAIN cos = 0.995–0.9996`, including memorizing `-0.569` split noise on `Conj − Feat` to `+0.998`); `ds000116` had a fixed target identity + `1.25×` gain shortcut and `ds003500` injected `load_vec`/`conj_vec` directly into `VisExtra`/`FEF`.

---

## 6. Adversarial Audit Fixes & Strictly Matched 7-Arm Controls (`speech + music + rest + TRIBE v2`)

Following an independent adversarial scientific review, we rebuilt [data_prep.py](../../vbjax/app/multitask/data_prep.py) and [trainer.py](../../vbjax/app/multitask/trainer.py) with:
- **Leak-free causal 3-condition sEEG (`speech`, `music`, `rest`)**: causal `sosfilt` (zero future smearing), `margin=100` stripped *before* any standardization/stats, train-only normalization/word-frequency/shared `16`-PC `TRIBEv2` SVD, exact floating-point `44.1 kHz` frame hopping (locking both `speech` and `music` `A1` HGA to `+100 ms` physiological latency; `rest` inter-cohort `r = 0.0094`), train-only `parcel_weight` and internal train-half `top10_train_idx`.
- **Shortcut-free OpenNeuro + parameter tying**: equal `1.0×` randomized-identity oddball (`ds000116`), pure `V1` distractor/conjunction competition (`ds003500`), tied `48K`-param microcircuit option (`tie_regions=True`), re-normalized combined gradients (`gnorm=1.0`), and serialized `W_K`/`W_V` checkpoints.

All 7 neural arms below ran with **strictly identical** `400` steps, `lr_max=3.5e-3`, `seed=42`, and `gnorm=1.0` on Colab L4/T4 (JSON reports in `docs/multitask/results/`):

| Arm / Baseline | Params | `sEEG Speech` `top10` (`cov`) | `sEEG Music` `top10` (`cov`) | `ds000116` Beh / GLM / P300 | `ds000148` Beh / Lure / GLM-LD | `ds003500` Beh / Arr-Sng / Conj-Feat |
|---|---:|---:|---:|---|---|---|
| *Human split-half ceiling (val tail)* | — | *`0.1759` (`0.0336`)* | *`0.1204` (`0.0287`)* | *`— / 0.855 / 0.504`* | *`— / — / 0.940`* | *`— / 0.960 / -0.569`* |
| Lag-0 Linear Ridge (`fast16`) | `1.6K` | `0.1852` (`0.0341`) | `0.0088` (`0.0069`) | — | — | — |
| Causal Linear TRF `500 ms` (`fast16`) | `33.6K` | `0.2749` (`0.0475`) | `0.1213` (`0.0218`) | — | — | — |
| Causal Linear TRF `500 ms` (`+TRIBE`) | `67.2K` | `0.2751` (`0.0458`) | `0.1128` (`0.0166`) | — | — | — |
| `seeg_only_tied_fast16` | `47K` | `0.2491` (`0.0443`) | `0.1159` (`0.0159`) | `0.417 / 0.160 / -0.374` | `0.568 / 0.576 / 0.120` | `0.475 / 0.578 / -0.043` |
| `seeg_only_tied_tribe` | `48K` | `0.2171` (`0.0322`) | `0.1097` (`0.0159`) | `0.438 / 0.104 / -0.238` | `0.594 / 0.529 / 0.192` | `0.467 / 0.642 / +0.024` |
| `openneuro_only_tied_sup` | `48K` | `0.0025` (`0.0120`) | `0.0070` (`-0.0066`) | `0.500 / 0.435 / 0.341` | `0.694 / 0.568 / 0.792` | `0.573 / 0.941 / -0.568` |
| `openneuro_only_tied_behonly` (0 brain sup) | `48K` | `0.0077` (`-0.0046`) | `-0.0090` (`-0.0062`) | `0.451 / 0.074 / 0.563` | `0.589 / 0.611 / -0.012` | `0.486 / 0.711 / +0.137` |
| `joint_5task_tied_real` (Real SC) | `48K` | `0.2166` (`0.0317`) | `0.1043` (`0.0230`) | `0.433 / 0.175 / 0.364` | `0.523 / 0.598 / 0.749` | `0.480 / 0.886 / -0.275` |
| `joint_5task_tied_shuffled_sc` (Ctrl) | `48K` | `0.1280` (`0.0129`) | `0.0599` (`-0.0036`) | `0.282 / 0.368 / 0.589` | `0.669 / 0.457 / 0.716` | `0.639 / 0.799 / -0.244` |
| `joint_5task_untied_real` (Untied) | `2.99M` | `0.1743` (`0.0265`) | `0.0666` (`0.0129`) | `1.000 / 0.837 / 0.489` | `0.995 / 1.000 / 0.862` | `0.905 / 0.935 / -0.132` |

### Key Scientific Findings from Matched Controls
1. **Transfer is neutral under matched optimization**: `joint_5task_tied_real` matches `seeg_only_tied_tribe` neutrally on sEEG (`0.217` speech, `0.104` music).
2. **Real human structural connectivity is load-bearing**: Shuffling `Schaefer-100` SC drops sEEG speech `−41%` (`0.217 → 0.128`), music `−43%` (`0.104 → 0.060`), and `ds000148` lure rejection (`0.598 → 0.457`).
3. **Emergent zero-supervision brain alignment**: `openneuro_only_tied_behonly` hits `+0.563` 34-ch EEG P300 and `+0.711` `Array − Single` fMRI with zero brain supervision and zero shortcuts.
4. **Capacity–regularization trade-off motivates low-rank region sharing**: `48K` tied generalizes best on sEEG (`0.249 / 0.116`) while `2.99M` untied solves all 3 shortcut-free behavioral tasks (`0.905–1.000`) but overfits sEEG (`0.174 / 0.067`).
5. **Coarse `2 Hz` TRIBE latents did not help `40 Hz` HGA**: `fast16` beat `fast16 + TRIBE` in both linear TRF and CT-MHSA.

---

## 7. Low-Rank Region Sharing (`region_rank > 0`) & Autocorrelation-Adjusted sEEG Significance

To bridge the `48K` tied vs. `2.99M` untied capacity trade-off, [trainer.py](../../vbjax/app/multitask/trainer.py) now supports low-rank regional specialization:
$$W[n] = W_{\text{base}} + \sum_{r=1}^{R} A_{n, r}\,\Delta W_r$$
with `region_embed` $A \in \mathbb{R}^{100 \times R}$ (mode 0 seeded along Yeo-17 cortical hierarchy `h_lvl`) and gentle L2 regularization (`basis_l2=1e-3`). All 6 matched arms (`400` steps, `lr_max=3.5e-3`, `seed=42`, `gnorm=1.0`, `fast16`) ran on Colab L4 (`results/*_r*_report.json`):

| Arm | Params | `sEEG Speech` `top10` / `aud` / `cov` | `sEEG Music` `top10` / `aud` | `ds000116` Beh / GLM / P300 | `ds000148` Beh / Lure / GLM-LD / FC | `ds003500` Beh / Arr-Sng / Conj-Feat / FC |
|---|---:|---|---|---|---|---|
| `joint_5task_r4_real` | `166K` | `0.2349` / `0.1666` / `0.0404` | `0.0972` / `0.0535` | `0.990 / 0.793 / 0.433` | `0.848 / 0.675 / 0.884 / 0.684` | `0.921 / 0.932 / -0.379 / 0.726` |
| **`joint_5task_r6_real`** | **`226K`** | **`0.2283` / `0.1642` / `0.0407`** | **`0.0963` / `0.0644`** | **`1.000 / 0.814 / 0.471`** | **`0.993 / 0.993 / 0.881 / 0.647`** | **`0.960 / 0.941 / -0.314 / 0.702`** |
| `joint_5task_r6_shuffled_sc` | `226K` | `0.2305` / `0.1617` / `0.0429` | `0.0944` / `0.0455` | `1.000 / 0.832 / 0.479` | `0.998 / 1.000 / 0.868 / 0.573` | `0.962 / 0.935 / -0.583 / 0.680` |
| `joint_5task_r6_behonly_seeg` | `226K` | `0.2346` / `0.1542` / `0.0358` | `0.1190` / `0.0803` | `0.507 / -0.069 / 0.226` | `0.460 / 0.495 / 0.245 / 0.224` | `0.432 / 0.623 / -0.231 / 0.131` |
| `openneuro_only_r6` | `226K` | `-0.0018` / `-0.0371` / `-0.0017` | `-0.0201` / `-0.0309` | `1.000 / 0.856 / 0.496` | `0.907 / 0.776 / 0.891 / 0.736` | `0.951 / 0.948 / -0.514 / 0.799` |
| `seeg_only_r6_fast16` | `226K` | `0.2475` / `0.1709` / `0.0500` | `0.1116` / `0.0877` | `0.541 / 0.148 / -0.124` | `0.526 / 0.553 / 0.319 / 0.142` | `0.552 / 0.289 / +0.191 / 0.139` |

- **Pareto breakthrough**: `joint_5task_r6_real` (`226K`, `13×` smaller than `2.99M` untied) solves all 3 shortcut-free OpenNeuro tasks (`0.960–1.000` AUROC, `0.993` lure rejection) while beating untied on unseen-patient sEEG (`0.228 vs 0.174` speech `top10`, `0.164 vs 0.096` speech `aud`, `0.096 vs 0.067` music `top10`).
- **SC-control caveat**: Unconstrained `region_embed (100, 6)` lets `shuffled_sc` compensate on speech `top10` (`0.231 vs 0.228`), motivating a **connectome-harmonic basis** constraint; real SC still wins on music `aud` (`0.064 vs 0.046`), `ds000148/ds003500` FC (`0.647/0.702 vs 0.573/0.680`), and resisting `Conj − Feat` noise memorization (`-0.314 vs -0.583`).
- **Autocorrelation-adjusted significance** ([r6_val_sig_stats.json](results/r6_val_sig_stats.json), `23` independent `4.5 s` held-out unseen-patient epochs, `2,000`-shift circular permutation, Bartlett `N_eff`):
  - Speech `top10_mean`: `r = +0.228 ± 0.012`, `t(22) = 18.32`, `p = 8.3e-15` (`7/10` parcels sig.); `aud_mean`: `r = +0.164 ± 0.012`, `t(22) = 13.18`, `p = 6.4e-12` (`4/8` parcels sig.).
  - Music `top10_mean`: `r = +0.096 ± 0.017`, `t(22) = 5.47`, `p = 1.7e-5` (`5/10` parcels sig.); `aud_mean`: `r = +0.064 ± 0.020`, `t(22) = 3.19`, `p = 4.2e-3` (`3/8` ep-sig., `N_eff = 384–634` vs `4,140` raw due to slow phrase envelopes).

![Predicted vs. Empirical sEEG HGA Scatters and Significance](seeg_pred_vs_real_scatter_r6.png)

---

## 8. Virtual Electrophysiology vs. Guilleminot & Morillon (2025)

Using [orion_eval.py](../../vbjax/app/multitask/orion_eval.py), we aligned the unbroken chronological `570 s` `joint_5task_r6_real` rollout (`dual` vs. `precision_mode="none"` ablation) and `16`-patient empirical HGA to `1,344` word onsets scored by strictly causal French GPT-2 (`asi/gpt-fr-cased-small`, 20 Rényi orders $\omega \in [0.01, 10]$ + Surprisal; full JSON in [orion_alignment_results.json](results/orion_alignment_results.json)):

1. **Rényi $\omega$-tuning**: `Emp16 HGA` (`8` sig. parcels) reproduces the anatomical Dispersion→Strength gradient (`[10, 11, 41]` peri-auditory $\omega^* \le 0.30$ vs. `[89] RH_DefaultA_PFCd_1` $\omega^* = 10.0$ at `65 mm` from A1). `CT-MHSA dual` captures the low-$\omega$ Dispersion lobe (`52` sig. parcels in HGA, `86` in internal `m_dispersion`) with `0/52` high-$\omega$ Strength parcels — cleanly diagnosing the missing contextual lexical input stream.
2. **Prosodic-controlled dynamics**: Residualizing pre-word pause and word duration, `CT-MHSA dual` sensory HGA mirrors `Emp16` from negative pre-word Dispersion (`-0.103 / -0.044`; internal `m_dispersion = -0.151`, $p = 2.6\times 10^{-8}$) to positive late (`250–600 ms`) Surprisal (`+0.097 / +0.147`, $p < 10^{-7}$).
3. **PID Synergy & Dual-Precision Quadrant Shift**: PID synergy peaks inside Orion's `200–350 ms` window (`Emp16 assoc +300 ms`; `CT-MHSA dual sens +200 ms, assoc +225 ms`). Enabling `precision_mode="dual"` shifts `200–500 ms` quadrant interactions in Orion's predicted opposite directions vs. `none`: `-42% / -50%` sensory dampening (`pred / hga_dend`) and positive associative flip (`-1.7 → +2.7`).
4. **FIT Time × Delay contrast**: `Emp16 HGA` shows a pre-word top-down Associative → Sensory Dispersion stripe (`~ -100 ms → +50..+100 ms`), whereas `CT-MHSA dual` (`fast16` only) is dominated by a `t = 0 ms` bottom-up Sensory → Associative diagonal (`12.1 mbits`) — providing a falsifiable target for adding causal prior-word contextual embeddings.

![Virtual Electrophysiology Alignment vs. Guilleminot & Morillon (2025)](orion_virtual_ephys_r6.png)
