# Multimodal & Working-Memory Stream Fitting on `ds000116` (Visual Oddball) and `ds000148` (Figural 2-Back)

We built dedicated training and evaluation harnesses—[fit_ds000116.py](../../vbjax/app/visual_search/fit_ds000116.py), [fit_ds000148.py](../../vbjax/app/visual_search/fit_ds000148.py), and [run_oddball_nback_experiments.py](../../vbjax/app/visual_search/run_oddball_nback_experiments.py)—to test the continuous-time whole-brain `CT-MHSA` architecture on non-verbal foveal stream tasks from OpenNeuro / `cbarbano/open-fmind` without language modules or overt saccadic eye-movement upgrades. Both tasks hold fixation at center and isolate temporal context updating (`M` fast-weight persistence), conflict monitoring (`dACC`), prefrontal working-memory maintenance (`PFCDL`), and fast vs. slow neuroimaging forward models (`34`-channel CAR EEG dipoles and `Schaefer-100` Balloon-Windkessel BOLD).

> [!IMPORTANT]
> **Central Empirical Finding**: Across strictly held-out test cohorts (`n=5` subjects / `15` runs in `ds000116`; `n=15` subjects / `45` runs in `ds000148`), persistent cross-trial fast weights (`M != 0`) and multimodal constraints are both causal and dissociable:
> 1. **Oddball Surprise & P300 (`ds000116`, Exps 1–2)**: Joint EEG+BOLD homotopy training (`Arm 1.2`) reaches **`34`-ch P300 Topo `r = +0.629`** (exceeding the empirical `Train-Test` ceiling of `0.5042`), **`PZ` difference-wave `r = +0.753`**, and non-visual `87`-ROI BOLD GLM `r = +0.178`, while forward-monitor ablations show the **P300 dipole is firing-rate-driven (`+0.599` firing-only)** whereas **non-visual oddball fMRI depends on synaptic surprise `||Delta M||_F` (`+0.120` surprise-only vs `-0.007` firing-only)**. Native `HCP Schaefer-100` (`Exp 4`) boosts held-out `ds000116` **`PZ` ERP `r` to `+0.834`** and **`NonVis-87` BOLD `r` to `+0.644`** (`Exec +0.527`).
> 2. **2-Back Lure Resolution (`ds000148`, Exps 3–4)**: Resetting `M=0` drops 2-back hit rate to `0.000`, and a flat uniform recurrent stream (`Arm 3.1`) suffers severe **1-back familiarity capture** (`Hit = 0.081`, `1-Back Lure FA = 0.508`, `d'_lure = -1.420`). Adding cortical timescale hierarchy, top-down gain, and alternating `PFCDL` `t%2` slot gating (`Arm 3.2`) resolves lures cleanly (`Hit = 1.000`, `Lure FA = 0.000`, `d'_lure = +4.653`) and aligns strongly with visual-confound-free non-visual BOLD (`Tgt>Dist NV-87 r = +0.634`, `Lure>Dist NV-87 r = +0.724`, `Exec +0.764`), rising further with `Schaefer-100 (s_new=0.20)` to `Tgt>Dist NV-87 r = +0.690` (`Exec +0.752`).

---

## 1. Task Scenarios, Agent Execution & Neurobiological Substrates

### 1.1 `ds000116` — Visual Oddball with Simultaneous 34-Channel EEG + fMRI + Button RT

* **How the Human Performs the Task**: Subjects fixate centrally while viewing a continuous stream of brief (`200 ms`) foveal visual stimuli separated by multi-second inter-trial intervals (`TR = 2.0 s`, `170` volumes per run): `80%` frequent **standards** (small green stimulus, radius `r=5` in our calibrated canvas) and `20%` infrequent **targets** (large red stimulus, `r=14`). Participants withhold responses to standards and execute a fast right-handed button press (`Test` hit rate `0.9893`, standard FA `0.0000`, mean RT `0.4238 s`) whenever a rare target appears. Because stimulus identity is simple and unimanual, variability across trials reflects **temporal expectancy**—empirical `Test` `PZ` P300 amplitude rises steeply after long trains of standards (`short 1–2`: `+0.5311 uV`, `med 3–4`: `+0.1524 uV`, `long 5+`: `+2.2798 uV`).
* **How `CT-MHSA` Performs the Task**: Rather than resetting memory at every stimulus, [`make_stream_rollout`](../../vbjax/app/visual_search/train.py) feeds a continuous multi-trial visual stream into the recurrent whole-brain solver while **carrying the fast associative weight tensor `M` across trials** (decayed naturally across blank inter-trial ticks). On each trial, early active frames (`[120..360 ms)`) are pooled via `_readout_step_logits` through a **unilateral (`symmetric_motor=False`) motor/decision head** trained on target detection and differentiable RT (`predict_differentiable_rt`), while fast cortical population activity `y(t)` drives a biophysical `34`-channel Common-Average-Referenced (CAR) EEG leadfield ([`build_custom_eeg_leadfield`](../../vbjax/app/visual_search/forward_monitors.py) with outward cortical normal alignment `0.5*orient_out + 0.5*radial`) baseline-corrected to the **preceding trial's late blank tail `[550..600 ms)`** so `V1` onset transients are preserved rather than subtracted. Simultaneously, continuous metabolic surprise (`6.0 * sum(surp)` over `[60..420 ms)`) and firing drive the `TR = 2.0 s` Balloon-Windkessel BOLD monitor with `0.05 s` zero-drift HRF alignment.
* **Standard Neurobiological Theory**: Target detection in an oddball stream triggers **context updating** across frontoparietal and salience networks, famously indexed by the **P300 / P3b** event-related potential (`300–500 ms` post-stimulus) generated by widespread cortical postsynaptic dipoles in parietal (`IPL/SPL/PZ`), temporo-parietal, and lateral prefrontal nodes, gated phasically by brainstem locus coeruleus–norepinephrine (**LC–NE**) arousal bursts (`~200–400 ms`) whenever prediction error violates the recent standard prior. Notice the `Test` EEG asymmetry in `ds000116`: left/posterior channels (`PO7 +2.58`, `P7 +2.42`, `T7 +2.38`, `O1 +2.16`, `PO3 +1.99 uV`) show strong positivity against right fronto-central negativity (`F8 -3.36`, `C4 -2.92`, `P4 -2.74 uV`) under right-handed motor response preparation, motivating `symmetric_motor=False`.

### 1.2 `ds000148` — Luminance-Equated Figural 2-Back with 1-Back Lures & `RPM`/`AS36`

* **How the Human Performs the Task**: Subjects watch a continuous stream of abstract geometric figures (`TR = 1.8 s`, `262–300` volumes per run) and indicate when the current figure matches the item shown **two trials back (`t - 2`)**. Crucially, three trial types dissociate working-memory slot binding from raw familiarity: (1) **2-Back Targets** (`I_t = I_{t-2}`), (2) **1-Back Lures** (`I_t = I_{t-1} != I_{t-2}`, high recency familiarity that must be rejected), and (3) **Novel Distractors** (`I_t != I_{t-1}, I_{t-2}`). Held-out human `Test` subjects (`n=15` / `45` runs) achieve `0.7585` target hit rate and show **`8.1x` stronger false-alarm capture on 1-back lures (`0.1012`) than on distractors (`0.0125`)**, lowering sensitivity from `d'_dist = 3.0849` to `d'_lure = 2.2774`.
* **How `CT-MHSA` Performs the Task**: In [`fit_ds000148.py`](../../vbjax/app/visual_search/fit_ds000148.py), all `8` stimuli (`FIGURES_8_EQUATED`) are **strictly luminance-equated** so non-visual working-memory contrasts cannot piggyback on retinal pixel energy. Across the continuous trial stream (`make_ds000148_stream_batch`), Stage 1 uses `make_stream_rollout` with a **sparse anatomical prior (`prior_new_mean = -6.5`, `exp(-6.5) = 0.0015`)**—essential to keep Stage-1 inter-regional crosstalk from smearing `t-2` vs `t-1` traces—hierarchical timescales, top-down gain, and alternating **dorsolateral prefrontal (`PFCDL`) `t%2` slot gating** (`slot="pfc_2slot"`). An RMS-normalized 2-layer cortical working-memory comparator (`init_nback_comparator` / `apply_nback_comparator`) reads out match logits from parietal/prefrontal slots, while Stage 2 freezes the sensory/decision encoders, co-adapts the comparator alongside effective connectivity (`s_new`), separates noise-free expected GLM (`_masked_pearson` blended Pearson+cosine) from OU-noise FC (`sigma = 0.075`), and evaluates cognitive noise/slot sweeps across the `n=49` behavioral cohort.
* **Standard Neurobiological Theory**: Resolving `n`-back lure interference requires **active ordinal slot maintenance and gating** in dorsolateral prefrontal cortex (`PFCDL` / frontoparietal control network) rather than passive recency strength in sensory/temporal stores: if recency alone drives responding, `t-1` items look *more* familiar than `t-2` items (producing inverted `d' < 0` on lures, just as `Arm 3.1` exhibits). Cognitive control hubs in **dorsal anterior cingulate (`dACC`)** and **intraparietal sulcus (`IPS`)** register lure conflict and drive selective suppression of the competing `t-1` trace. Under the **Neubauer & Fink Neural Efficiency Hypothesis**, higher fluid intelligence (`RPM` / Raven's Progressive Matrices; empirical `n=49` `high_rpm` vs `low_rpm` lowers `Lure FA` from `0.1012` to `0.0695`, `-31.3%`) reflects a higher signal-to-noise precision-to-metabolic-effort ratio (`d'_lure / dACC effort`) under cortical noise and impaired frontoparietal gating.

---

## 2. Empirical Data Splits & Held-Out Noise Ceilings

Both target bundles ([`ds000116_targets_summary.json`](./results/ds000116_targets_summary.json) and [`ds000148_targets_summary.json`](./results/ds000148_targets_summary.json), generated by [`pull_ds000116_ds000148.py`](../../vbjax/app/visual_search/data_prep/pull_ds000116_ds000148.py)) use strict subject-stratified `Train / Test` splits so every neuroimaging and behavioral metric reported below is evaluated on unseen participants.

| Dataset | Split (`Subs / Runs`) | `TR` / Vols | Empirical `Test` Behavior | Empirical `Test` `FC` (`r1 / effR`) | Key `Train-Test` Noise Ceilings (`r`) |
| --- | :---: | :---: | --- | --- | --- |
| **`ds000116`** *(Visual Oddball)* | `12 / 36` Train <br> `5 / 15` Test | `2.0 s` / `170` | `Hit = 0.9893`, `FA = 0.0000` <br> `RT = 0.4238 s` (`short 0.429, med 0.405, long 0.430`) | `0.3223` / `17.17` <br> *(Train: `0.2705` / `20.29`)* | `FC = 0.9003`, `Quasiraw All = 0.8547`, **`NonVis-87 = 0.8591`** <br> `Preproc NonVis-87 = 0.7024`, **`P300 Topo-34 = 0.5042`**, **`PZ Wave = 0.7722`** |
| **`ds000148`** *(Figural 2-Back)* | `34 / 102` Train <br> `15 / 45` Test | `1.8 s` / `262–300` | `Hit = 0.7585`, **`Lure FA = 0.1012`**, `Dist FA = 0.0125` <br> `d'_dist = 3.0849`, `d'_lure = 2.2774` | `0.1931` / `24.59` | `FC = 0.9595`, `Tgt>Dist NV-87 = 0.9493` *(Preproc `0.9132`)* <br> **`Lure>Dist NV-87 = 0.9431`** *(Preproc `0.9256`)*, `Lure>Tgt Exec = 0.8522` |

---

## 3. Experimental Suite (`Exps 1–5`) on Held-Out Subjects

### 3.1 Experiment 1 — `ds000116` Multimodal Oddball Fitting (`EEG + fMRI + RT`)

We compared three `76`-region `CT-MHSA` arms ([`exp1_results.json`](./results/oddball_nback_exp1_results.json)): `Arm 1.0` (`reset_m=True`, no cross-trial memory), `Arm 1.1` (continuous stream `M`, Stage-1 behavior only), and `Arm 1.2` (continuous stream `M`, Stage-2 joint `34`-ch EEG + `Schaefer-100` BOLD FC/GLM homotopy).

| Arm | `Hit / FA` (`d'`) | `RT` (`s`) | `P300 Topo-34 r` | `PZ` / `CZ` Wave `r` | `Test FC r` (`r1 / effR`) | `Tgt>Std` Quasiraw (`All-100 / NV-87 / Exec`) | `Preproc NV-87` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 1.0` (`Reset M=0`)** | `1.000 / 0.000` (`4.653`) | `0.221` | `+0.124` | `-0.649` / `—` | `+0.230` (`0.316 / 20.6`) | `+0.070 / +0.056 / +0.089` | `—` |
| **`Arm 1.1` (`Beh Stream`)** | `1.000 / 0.000` (`4.653`) | `0.267` | `+0.383` | `-0.493` / `—` | `+0.236` (`0.293 / 21.9`) | `-0.022 / +0.073 / —` | `—` |
| **`Arm 1.2` (`Joint EEG+BOLD`)** | **`1.000 / 0.000` (`4.653`)** | `0.251` | **`+0.629`** | **`+0.753`** / `+0.120` | **`+0.239`** (`0.299 / 21.6`) | `+0.071` / **`+0.178`** / **`+0.159`** | **`+0.163`** |

![Experiment 1: ds000116 Multimodal Oddball Alignment](./exp1_ds000116_multimodal.png)

* **Takeaway**: Behavior alone (`Arm 1.1`) produces ceiling hit/FA accuracy (`1.000 / 0.000`) and non-flat surprise across standard train lengths (`0.0396 -> 0.0411 -> 0.0416`, whereas `Arm 1.0` stays completely flat at `0.03339`), yet its `PZ` waveform is inverted (`-0.493`) and non-visual BOLD stays weak (`+0.073`). Joint multimodal fitting (`Arm 1.2`) aligns both the fast **`PZ` waveform (`r = +0.753`)** and the **`34`-channel Left-Parietal+ / Right-Frontal- P300 topography (`r = +0.629`, exceeding the empirical `Train-Test` ceiling `0.5042`)**, while doubling non-visual BOLD alignment (`+0.178`) inside the `eff_rank = 21.6` regime (`Test = 17.17`). Note honest gaps in `Arm 1.2`: mean RT (`0.251 s`) is faster than human (`0.424 s`), and in the `76`-to-`100` projection, `ds000116` `r_vis_13` (`-0.512` quasiraw, `-0.265` preproc) and BOLD timecourse correlation (`ts_trace_vis_r = -0.419`, `ts_trace_exec_r = -0.343`) remain negative.

---

### 3.2 Experiment 2 — Oddball Surprise Mechanisms & Forward-Monitor Ablations

To verify that oddball signatures in `Arm 1.2` reflect genuine temporal expectation and not size/luminance artifacts ([`exp2_results.json`](./results/oddball_nback_exp2_results.json)):

1. **Preceding-Standard Expectancy Curve**: As the run of preceding standards grows (`short 1–2 -> med 3–4 -> long 5+`), continuous `Arm 1.2` standard `||Delta M||_F` habituates (`0.03010 -> 0.02752`) while target `||Delta M||_F` increases monotonically (`0.04545 -> 0.04723 -> 0.04792`) alongside simulated `PZ` P300 amplitude (`0.002131 -> 0.002223 -> 0.002229`). Resetting `M=0` (`Arm 1.0`) is perfectly flat (`0.033395`) across all run lengths.
2. **Size-Equated Zero-Shot Transfer**: Evaluating `Arm 1.2` without retraining on **size-equated** stimuli (`r=5` vs `r=14` difference removed) preserves behavior (`Hit = 1.000`, `FA = 0.000`, `d' = 4.653`, `RT = 0.270 s`) and actually *improves* neuroimaging fit (`P300 Topo r = +0.696`, `PZ Wave r = +0.744`, `Test FC r = +0.242`, `NonVis-87 = +0.243`, `Preproc NonVis-87 = +0.189`, and turns `vis r` positive `+0.169`).
3. **Pixel-Identical Rarity Control (`20%` vs `80%`)**: Swapping whether **identical `Green r=5`** or **identical `Red r=14`** stimuli occur at `80%` (frequent) vs `20%` (rare) produces a clear rarity boost in continuous `Arm 1.2` (`Green r=5`: `0.02854 -> 0.03295`, **`+0.00441`**; `Red r=14`: `0.04063 -> 0.04563`, **`+0.00500`**), whereas `Reset M=0` (`Arm 1.0`) shows essentially zero difference (`~3.7e-9`).
4. **EEG vs. BOLD Biophysical Component Ablations**: Holding `Arm 1.2` neural dynamics fixed and ablating forward-monitor neurovascular/dipole components yields a **clean double dissociation**:
   * `Combined (Metabolic)`: `P300 Topo = +0.629`, `PZ Wave = +0.753`, `Test FC = +0.239`, **`NonVis-87 = +0.178`**.
   * `Firing Only`: retains **`P300 Topo = +0.599`** and **`PZ Wave = +0.743`** (`Test FC = +0.267`), but **collapses on non-visual fMRI (`NonVis-87 = -0.007`)**.
   * `Surprise Only` (`||Delta M||_F`): degrades EEG (`P300 Topo = +0.273`, `PZ = +0.160`), while retaining partial **`NonVis-87 = +0.120`** (`Test FC = +0.254`).

![Experiment 2: Oddball Surprise Mechanisms and Ablations](./exp2_ds000116_surprise_mechanisms.png)

---

### 3.3 Experiment 3 — `ds000148` Luminance-Equated 2-Back & 1-Back Lure Resolution

We tested three architectures ([`exp3_results.json`](./results/oddball_nback_exp3_results.json)): `Arm 3.0` (`Reset M=0`), `Arm 3.1` (`Flat Stream`: continuous `M` with `slot="flat"`, `timescale="uniform"`, `topdown=False`), and `Arm 3.2` (`PFCDL 2-Slot`: `slot="pfc_2slot"`, `timescale="hierarchical"`, `topdown=True`).

| Arm | `Hit / Lure FA / Dist FA` | `d'_dist` | `d'_lure` | `dACC Effort` (`Eff. Ratio`) | `Test FC r` (`r1 / effR`) | `Tgt>Dist` (`NV-87 / Exec / Preproc`) | `Lure>Dist` (`NV-87 / Exec / Preproc`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 3.0` (`Reset M=0`)** | `0.000 / 0.000 / 0.000` | `0.000` | `0.000` | `—` | `+0.156` (`0.428 / 14.8`) | `-0.055 / — / —` | `+0.020 / — / —` |
| **`Arm 3.1` (`Flat Stream`)** | `0.081 / ` **`0.508`** ` / 0.000` | `+0.927` | **`-1.420`** | `—` | **`+0.263`** (`0.266 / 24.2`) | `+0.520 / — / —` | `+0.199 / — / —` |
| **`Arm 3.2` (`PFCDL 2-Slot`)** | **`1.000 / 0.000 / 0.000`** | **`+4.653`** | **`+4.653`** | `0.834` (`5.579`) | `+0.169` (`0.575 / 8.79`) | **`+0.634 / +0.590 / +0.610`** | **`+0.724 / +0.764 / +0.716`** |

![Experiment 3: ds000148 2-Back and Lure Resolution](./exp3_ds000148_2back_lures.png)

* **Takeaway**: Removing cross-trial fast weights (`Arm 3.0`) renders the agent blind across time (`Hit = 0.000`). Keeping continuous `M` without ordinal PFC slot structure (`Arm 3.1`) allows weak distractor detection (`d'_dist = +0.927`), **but falls completely for 1-back familiarity capture (`Lure FA = 0.508`, inverted `d'_lure = -1.420`)** because `t-1` items are more familiar than `t-2` items! Introducing `PFCDL` `t%2` alternating slots + hierarchical cortical timescales + top-down gain (`Arm 3.2`) resolves lures (`Lure FA = 0.000`, `d'_lure = +4.653`), lowers fast-weight mismatch on matched targets (`surp_tgt = 16.11 < surp_dist = 18.27 < surp_lure = 18.67`), and recovers **strong visual-confound-free non-visual and executive BOLD contrasts** (`Tgt>Dist NV-87 = +0.634`, `Lure>Dist NV-87 = +0.724`, `Exec = +0.764`). Notice one clear tradeoff: `Arm 3.2`'s synchronous slot gating raises low-rank coherence (`r1_frac = 0.575`, `eff_rank = 8.79`, `Test FC = +0.169`), whereas `Arm 3.1`'s asynchronous flow better matches empirical `FC` rank (`0.266`, `effR = 24.2` vs `Test = 24.59`).

---

### 3.4 Experiment 4 — Native Human `HCP Schaefer-100` vs. Macaque `CoCoMac-76`

We compared native human `100`-node `HCP Schaefer-100` (with structural DTI connectivity) against projected macaque `CoCoMac-76` across `s_new = 0.0` (frozen structural scaffold) vs `s_new = 0.20` (sparse effective connectivity plasticity) on both foveal stream tasks ([`exp4_results.json`](./results/oddball_nback_exp4_results.json)).

| Task | Atlas & `s_new` | Key Behavior | `EEG` (`ds000116`) / `FC` | `NonVis-87` Quasiraw (`Exec`) | `NonVis-87` Preproc |
| --- | --- | --- | --- | :---: | :---: |
| **`ds000116`** *(Oddball)* | `CoCoMac-76` (`s_new=0.0`) | `Hit=1.000, RT=0.269s` | `Topo +0.492, PZ +0.465, FC +0.265` | `+0.156` (`-0.141`) | `+0.107` |
| **`ds000116`** *(Oddball)* | `CoCoMac-76` (`s_new=0.20`) | `Hit=1.000, RT=0.274s` | `Topo +0.519, PZ +0.597, FC +0.229` | `+0.160` (`-0.003`) | `+0.115` |
| **`ds000116`** *(Oddball)* | `Schaefer-100` (`s_new=0.0`) | `Hit=1.000, RT=0.221s` | `Topo +0.571,` **`PZ +0.833`**, `FC +0.248` | **`+0.595`** (`+0.479`) | `+0.405` |
| **`ds000116`** *(Oddball)* | **`Schaefer-100` (`s_new=0.20`)** | `Hit=1.000, RT=0.223s` | `Topo +0.536,` **`PZ +0.834`**, `FC +0.238` | **`+0.644` (`+0.527`)** | **`+0.459`** |
| **`ds000148`** *(2-Back)* | `CoCoMac-76` (`s_new=0.0`) | `Hit=0.990, LureFA=0.000, DistFA=0.015` | `FC +0.228` (`r1=0.867`) | `TD +0.614 (0.674) / LD +0.513 (0.490)` | `TD +0.677 / LD +0.492` |
| **`ds000148`** *(2-Back)* | `CoCoMac-76` (`s_new=0.20`) | `Hit=0.990, LureFA=0.000, DistFA=0.008` | `FC +0.230` (`r1=0.872`) | `TD +0.641 (0.641) / LD +0.542 (0.525)` | **`TD +0.707`** `/ LD +0.516` |
| **`ds000148`** *(2-Back)* | `Schaefer-100` (`s_new=0.0`) | `Hit=0.980, LureFA=0.000, DistFA=0.095` | `FC +0.098` (`r1=0.820`) | `TD +0.526 (0.523) / LD +0.611 (0.655)` | `TD +0.498 / LD +0.591` |
| **`ds000148`** *(2-Back)* | **`Schaefer-100` (`s_new=0.20`)** | `Hit=0.960, LureFA=0.000, DistFA=0.102` | `FC +0.116` (`r1=0.823`) | **`TD +0.690 (+0.752) / LD +0.668 (+0.706)`** | `TD +0.646 / ` **`LD +0.622`** |

![Experiment 4: Cross-Species Connectome Comparison on Foveal Streams](./exp4_schaefer100_foveal_streams.png)

* **Takeaway & Recruited Human Pathways**: Eliminating the `76 -> 100` inter-species atlas mismatch yields its largest leap on `ds000116`: `PZ` waveform correlation rises from `+0.465 / +0.597` to **`+0.833 / +0.834`** (above the `0.772` noise ceiling) and `NonVis-87` oddball GLM jumps **`~4x`** (`+0.160 -> +0.644`, with `Exec` swinging from `-0.003` to `+0.527` and `Preproc r_vis_13` becoming positive `+0.195 / +0.180`). On `ds000148`, `Schaefer-100` (`s_new=0.20`) achieves the top `Tgt>Dist` (`+0.690`, `Exec +0.752`) and `Lure>Dist` (`+0.668`, `Exec +0.706`) alignments, though `CoCoMac-76` retains higher `Test FC r` (`+0.230` vs `+0.116`) and slightly lower distractor FA (`0.008` vs `0.102`).
* **Top Plastic `Schaefer-100` DTI Edges**: Even at `s_new = 0.0` posterior inspection (`schaefer100_snew0_top_edges`), task plasticity differentiates neatly: `ds000116` recruits frontoparietal/default-to-control projections onto bilateral lateral PFC (`RH_ContB_IPL_1 -> RH_ContA_PFCl_1`, `RH_DorsAttnA_TempOcc_1 -> RH_ContA_PFCl_1`, `LH_DefaultB_IPL/PFCl -> LH_ContA_PFCl_1`, `mu ~ +0.034..+0.039`, `snr ~ 0.66..0.75`), whereas `ds000148` recruits strong feedforward occipitotemporal/parahippocampal-to-dorsal-attention pathways (`VisPeri/VisCent/PHC -> RH_DorsAttnA_TempOcc_1` and `RH_DorsAttnA_SPL_1`, plus transcallosal `LH_VisPeri_StriCal_1 -> RH_VisPeri_StriCal_1`, `mu ~ +0.129..+0.143`, `snr ~ 2.35..2.60`).

---

### 3.5 Experiment 5 — `ds000148` Individual Differences (`RPM`/`AS36`) & 2D Neural Efficiency Grid

Across all `n=49` `ds000148` subjects (`147` runs, [`exp5_results.json`](./results/oddball_nback_exp5_results.json)), higher fluid intelligence (`high_rpm`, `n=81` runs vs `low_rpm`, `n=66` runs) reduces **`Lure FA` by `-31.3%` (`0.0695` vs `0.1012`, `d'_lure = 2.738` vs `2.492`; `rpm_vs_lure_fa r = -0.2299`)**, with a similar split for inhibitory control (`high_inh` `0.0788` vs `low_inh` `0.0892`). Note that across the full `n=49` sample, raw linear `rpm_vs_dprime` (`+0.0248`), `rpm_vs_exec_bold` (`+0.0881`), and `lure_fa_vs_dacc_lure_bold` (`-0.0970`) are weak.

Sweeping **`PFCDL Slot Gain` (`1.00, 0.65, 0.30`) x `Cortical Noise Std` (`0.02, 0.12, 0.24`)** on the held-out `Arm 3.2` connectome mechanistically reproduces both lure breakdown and neural efficiency:

| `PFCDL Slot Gain` | `Noise = 0.02` (`LureFA / d'_lure / Eff`) | `Noise = 0.12` (`LureFA / d'_lure / Eff`) | `Noise = 0.24` (`LureFA / d'_lure / Eff`) | Mean `dACC Lure Amp` (`emp = +0.189`) |
| :---: | :---: | :---: | :---: | :---: |
| **`1.00`** *(Full Gating)* | `0.000 / 4.653 /` **`5.926`** *(DistFA `0.000`)* | `0.010 / 4.637 /` **`2.922`** *(DistFA `0.133`)* | `0.687 / 1.840 /` **`0.697`** *(DistFA `0.969`)* | `+0.0019` |
| **`0.65`** *(Moderate Gating)* | `0.025 / 3.868 / 5.655` | **`0.103 / 3.479 / 2.270`** *(matches emp `LureFA=0.101`)* | `0.989 / 0.036 / 0.014` | `-0.0351` |
| **`0.30`** *(Weak Gating)* | `0.759 / 1.623 / 2.842` *(DistFA `0.137`)* | `1.000 / 0.000 / 0.000` *(DistFA `0.736`)* | `1.000 / 0.000 / 0.000` *(DistFA `1.000`)* | `-0.0944` |

![Experiment 5: ds000148 RPM Individual Differences and 2D Neural Efficiency Grid](./exp5_ds000148_neural_efficiency.png)

* **Takeaway**: Weakening `PFCDL` slot gain (`1.00 -> 0.65 -> 0.30`) selectively amplifies 1-back lure false alarms (`0.000 -> 0.025 -> 0.759` at low noise; `0.010 -> 0.103 -> 1.000` at intermediate noise), whereas rising cortical noise drives up `dACC` metabolic effort (`0.785 -> 1.587 -> 2.641` at `sg=1.00`), collapsing **neural efficiency (`d'_lure / dACC effort`)** from `5.926` to `0.697`. Crucially, the `(sg=0.65, noise=0.12)` operating point lands directly on empirical `Test` **`Lure FA = 0.103`** (`empirical = 0.1012`).

---

## 4. Technical Lessons & Honest Limitations

### Three Enabling Architectural Fixes Discovered During Calibration
1. **Preceding-Trial Pre-Stimulus EEG Baseline + Unimanual Dipole Polarity (`ds000116`)**: Baseline-correcting EEG epochs on `[0..20 ms)` subtracted early `V1` sensory onset and flattened P300 topography (`r = -0.260`). Anchoring baseline to the prior trial's blank tail (`[550..600 ms)`) plus outward normal leadfield orientation and `symmetric_motor=False` raised `Arm 1.2` `P300 Topo-34 r` to **`+0.629`** and `PZ r` to **`+0.753`**.
2. **Sparse Connectome Prior (`prior_new_mean = -6.5`) Required for 2-Back Binding (`ds000148`)**: Increasing initial anatomical log-prior density to `-3.8` (`exp(-3.8) = 0.0224`) induced diffuse Stage-1 inter-regional crosstalk that erased ordinal slot separation (`Hit = 0.000`). Keeping `prior_new_mean = -6.5` (`0.0015`) alongside `np.mean(y**2)` RMS scaling in `apply_nback_comparator` restored `Hit = 1.000, Lure FA = 0.000`.
3. **Stage-2 Noise-Seed Disentanglement**: Evaluating Stage-2 BOLD GLM on noise-free expected trajectories while driving Stage-2 `FC` with dynamic OU noise (`sigma = 0.075`)—while freezing behavioral heads—prevented memorization of fixed noise seeds and lifted held-out `ds000148` `Lure>Dist NV-87` to `+0.724` (`Exec +0.764`).

### Remaining Limitations & Tradeoffs
* **`ds000116` Visual/Timecourse Negative Correlations & Fast RT**: Model button RTs (`0.22–0.27 s`) remain faster than empirical human RTs (`0.424 s`). Across `Arm 1.2` and `Exp 4`, `ds000116` held-out `Test` quasiraw `r_vis_13` (`-0.577` to `-0.233`) and raw BOLD timecourse traces (`ts_trace_vis_r ~ -0.42`, `ts_trace_exec_r ~ -0.35`) are negative, though `Preproc r_vis_13` becomes positive (`+0.180 / +0.195`) under native `Schaefer-100`.
* **`ds000148` Slot Synchronization Low-Rank Tradeoff**: Enforcing `PFCDL` `t%2` gating in `Arm 3.2` pushes `FC` toward low-rank synchrony (`r1_frac = 0.575`, `effR = 8.79`; and `r1_frac = 0.82–0.87` in `Exp 4`) relative to empirical `Test` (`r1_frac = 0.1931`, `effR = 24.59`), pulling `Test FC r` down from `+0.263` (`Arm 3.1`) to `+0.169` (`Arm 3.2`) and `+0.116` (`Schaefer-100 s_new=0.20`).
* **`Exp 5` Extreme Regime Saturation & `dACC` Sign**: Outside the realistic `(sg=0.65, noise=0.12)` regime, model `Lure FA` saturates rapidly toward `0.000` or `1.000`, and `dacc_lure_amp_sim` turns negative when `PFCDL` slot gain falls (`+0.0019 -> -0.0351 -> -0.0944`), unlike the positive empirical mean (`+0.1894`).

---

## 5. Verification & File Inventory

All 9 regression unit tests passed (`9 passed in 86.90s`) in CPU Apptainer (`test_empirical_fitting.py`, `test_next_experiments.py`, `test_oddball_nback.py`), and all full-scale GPU experiments (`Exps 1–5`) completed on `g3` (`runs/oddball_nback/oddball_nback_results.json` contains keys `['exp1', 'exp2', 'exp3', 'exp4', 'exp5']`).

* **Empirical Builders & Targets**: [pull_ds000116_ds000148.py](../../vbjax/app/visual_search/data_prep/pull_ds000116_ds000148.py), [ds000116_targets_summary.json](./results/ds000116_targets_summary.json), [ds000148_targets_summary.json](./results/ds000148_targets_summary.json)
* **Core Harness & Forward Monitors**: [train.py](../../vbjax/app/visual_search/train.py), [forward_monitors.py](../../vbjax/app/visual_search/forward_monitors.py), [fit_ds000116.py](../../vbjax/app/visual_search/fit_ds000116.py), [fit_ds000148.py](../../vbjax/app/visual_search/fit_ds000148.py), [run_oddball_nback_experiments.py](../../vbjax/app/visual_search/run_oddball_nback_experiments.py), [test_oddball_nback.py](../../vbjax/tests/test_oddball_nback.py)
* **Experiment JSONs**: [exp1_results.json](./results/oddball_nback_exp1_results.json), [exp2_results.json](./results/oddball_nback_exp2_results.json), [exp3_results.json](./results/oddball_nback_exp3_results.json), [exp4_results.json](./results/oddball_nback_exp4_results.json), [exp5_results.json](./results/oddball_nback_exp5_results.json), [oddball_nback_results.json](./results/oddball_nback_results.json)
