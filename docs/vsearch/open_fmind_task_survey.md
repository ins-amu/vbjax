# Open-fMIND Task fMRI Survey & Adaptation Roadmap for Cognitive TVB Modeling

We explored [`cbarbano/open-fmind`](https://huggingface.co/datasets/cbarbano/open-fmind) (`322` public OpenNeuro datasets, `11,379` subjects, `45,731` functional runs, `52` MNI152 parcellations spanning `7`–`1,024` ROIs), created `/mnt/tngark/open_fmind/` (`161 MB` stored on `/mnt/tngark`), downloaded global metadata + parquet indices, streamed **`preproc` `schaefer10017n`** connectivity (`1,330` Pearson correlation matrices) and sample BOLD timeseries (`48` runs), and paired them with source BIDS `*_events.tsv` and `task-*_bold.json` specifications from OpenNeuro S3 via [explore_and_fetch_top5.py](../../vbjax/app/visual_search/data_prep/explore_and_fetch_top5.py) and [top5_summary.json](./results/top5_summary.json).

> [!IMPORTANT]
> **Critical Practical Finding**: `open-fmind` distributes uniformly fMRIPrep-preprocessed parcellated BOLD timeseries, functional connectivity matrices, and confound regressors, **not** BIDS `*_events.tsv` behavioral logs or stimulus media. Fitting a task-performing TVB/CT-MHSA agent therefore requires joining `open-fmind` runs (`dataset/sub/ses/task/run`) with OpenNeuro S3 `*_events.tsv` + `task-*_bold.json` (and `stimuli/*.jpg` for `ds003500`), as automated in `/mnt/tngark/open_fmind/top5_tasks/`.

---

## 1. Empirical FC Spectrum Benchmark vs. Track 3 `CT-MHSA`

Computing the exact same correlation-matrix eigenvalue metrics used in [`forward_monitors.py`](../../vbjax/app/visual_search/forward_monitors.py) across all `1,330` extracted `preproc/connectivity/atlas-schaefer10017n` matrices shows how directly our Track 3 homotopy regularization bridges simulated whole-brain dynamics to human task fMRI:

| Source / Regime | Cortical ROIs ($N_{\text{act}}$) | `r1_frac` ($\lambda_1 / \sum \lambda$) | Effective Rank (`eff_rank`) | Fractional Rank ($\text{eff\_rank} / N_{\text{act}}$) |
| --- | :---: | :---: | :---: | :---: |
| **Track 3 Arm 3A** *(Unconstrained `CT-MHSA`)* | `37` | `0.908` | `1.59` | `4.3%` *(global collapse)* |
| **Track 3 Arm 3C** *(Annealed Homotopy)* | `37` | `0.593` | `4.82` | **`13.0%`** |
| **Track 3 Arm 3B** *(Hard Biophysical Cold-Start)* | `37` | `0.391` | `7.16` | **`19.4%`** |
| **Empirical `ds003500`** *(Feat/Conj Search & Inh, `223` runs)* | `100` | `0.303` | `20.62` | **`20.6%`** |
| **Empirical `ds000119`** *(Pro/Anti-Saccade, `279` runs)* | `100` | `0.378` | `13.35` | **`13.4%`** |
| **Empirical `ds001634`** *(4×4 Cued WM Study 1, `57` runs)* | `100` | `0.295` | `15.42` | **`15.4%`** |
| **Empirical `ds001715`** *(Attend vs Act Drift-Diff, `408` runs)* | `100` | `0.336` | `16.10` | **`16.1%`** |
| **Empirical `ds001907`** *(ANT Healthy/PD, `108` runs)* | `100` | `0.260` | `18.77` | **`18.8%`** |
| **Empirical `ds000116`** *(Visual Oddball EEG-fMRI, `51` vis runs)* | `100` | `0.286` | `19.38` | **`19.4%`** |

*Takeaway for TVB fitting*: Unconstrained active agents (`Arm 3A`, `4.3%`) underperform empirical dimensionality (`13.4%–20.6%`) by roughly `3–4×`, whereas **annealed biophysical homotopy (`Arm 3C`, `13.0%`) and structural/metabolic diversification (`Arm 3B`, `19.4%`) land directly inside the empirical task-fMRI spectral regime**.

---

## 2. Top 5 Open-fMIND Task Datasets (Plus Multimodal EEG-fMRI Companion)

| Rank | OpenNeuro ID & Paradigm | Subjects / Runs (`schaefer10017n`) | `TR` / Med. Vols | Med. `FD` (mm) | Empirical `FC` (`r1` / `effR`) | Alignment to Current `CT-MHSA` |
| :---: | --- | :---: | :---: | :---: | :---: | --- |
| **1** | **`ds003500`** — *Booth, Burman, Gitelman & Mesulam* (`Feat19Sel`, `Conj19Sel`, `Feat1/9Inh`, `Conj1/9Inh`; Adults, Controls, ADHD) | `38` subs / `223` runs | `3.0 s` / `156` | `0.102` | `0.303` / `20.62` | **Near-exact match**: Feature (`yellow`) vs Conjunction (`red triangle` among `blue triangles` & `red trapezoids`), `N=1` vs `N=9` (`3×3` grid), present/absent + Go/No-Go |
| **2** | **`ds000119` (+ `ds000121`)** — *Velanova, Wheeler & Luna* (`visualguidedsaccade`, Pro/Anti-Saccade; `ds000121` `incentiveantisaccade`) | `72` subs / `279` runs *(`+28/106`)* | `1.5 s` / `244` *(`202`)* | `0.156` *(`0.152`)* | `0.378` / `13.35` *(`0.360/13.14`)* | **Direct oculomotor / `FEF` testbed**: trial-level cue (`ANTICUE`/`VGS`) + peripheral dot (`cue_position`) + real eye-tracking `score` and `latency` (RT) |
| **3** | **`ds001634` (+ `ds001635`)** — *Soreq, Leech & Hampshire (2019)* (`WM`: Cued `Spatial/Fractal/Number` `4×4` Grid, `10s` Delay, Probe) | `19` subs / `57` runs *(`+16/48`)* | `2.0 s` / `343` *(`317`)* | `0.076` *(`0.079`)* | `0.295` / `15.42` *(`0.309/15.55`)* | **Direct `Track 2C` Match**: `Cue -> Encode (10s) -> Maintain (10s) -> Probe -> Rest`, varying load (`3/5/7` items) & cortical WM persistence |
| **4** | **`ds001715`** — *Shenhav et al. (2018)* (`dts`: Attention Selection vs. Action Selection Evidence Accumulation) | `34` subs / `408` runs | `2.4 s` / `160` | `0.105` | `0.336` / `16.10` | **Feature-attention + DDM match**: blockwise `MotionReward`/`ColorReward` task cue + signed trial coherences + RT & binary `Choice_isRight` |
| **5** | **`ds001907`** — *Day et al. (2016)* (`ANT` + `rest`: Alerting, Spatial Cue Orienting, Executive Flanker in Healthy Aging & PD) | `9` subs* / `108` `ANT` runs | `2.4 s` / `149` | `0.118` | `0.260` / `18.77` | **Posner cueing + aging/PD structural lesion benchmark**: `SpatialCue`/`CenterCue`/`NoCue` $\times$ `Congruent`/`Incongruent` |
| *Bonus* | **`ds000116`** — *Walz, Goldman & Sajda* (`visualoddball` / `auditoryoddball` EEG-fMRI; raw EEG at `legacy.openfmri.org`) | `17` subs / `51` vis (`50` aud) runs | `2.0 s` / `170` | `0.124` | `0.286` / `19.38` *(vis)* | **Simultaneous EEG+fMRI**: `80%` standard vs `20%` target visual oddball with button `RT` (`200 ms` stim) |

*\*Note: `ds001907` contains `46` participants on OpenNeuro; `9` participants (`108` `ANT` + `18` `rest` runs) are present in Open-fMIND `preproc`.*

---

## 3. Detailed Per-Dataset Tasks & Required Code Changes (`data.py`, `model.py`, `train.py`, `forward_monitors.py`)

### Cross-Cutting Infrastructure Needed for All 5 Datasets
1. **Parcellation Bridging (`connectivity_76` vs. `open-fmind` `schaefer10017n` / `glasser` / `destrieux`)**:
   - Our `schaefer10017n` sidecars contain explicit 100 ROI names covering bilateral `VisCent_Striate` / `VisPeri` (V1/V2), `DorsAttnA_SPL/ParOcc` (`PCIP`/`PCS`), `DorsAttnB_FEF` (`FEF`), `ContA/ContB_PFCl` (`PFCDL`), `SalVentAttnB_PFCmp` (`CCA`), and ventral occipito-temporal (`TCI`).
   - Two clean paths in `model.py`: (a) remap or train CT-MHSA directly on `100`-node `schaefer10017n` using a Schaefer-100 structural connectome prior (`C_anat`, `L_ij`) plus our bilateral ROI index constants, **or** (b) keep the `76`-node Kötter–Stephan connectome (`model.py`) and add a `100 × 76` spatial projection / regional cluster correspondence matrix in `forward_monitors.py` to compare simulated `bold_sub` / `fc_sub` against empirical `open-fmind` FC and task contrasts.
2. **Real-Time Continuous Block/Event Timeline & HRF Alignment (`forward_monitors.py`, `train.py`)**:
   - Currently `integrate_bold_and_fc` simulates synthetic `87.5 s` concatenations of independent `6`-fixation search episodes. Fitting empirical Open-fMIND runs (`~320–680 s` at `TR = 1.5–3.0 s`) requires an **event-driven continuous scanner rollout**: feed `onset` + `duration` from BIDS `*_events.tsv` (explicitly modeling ITI resting fixation ticks where `images = 0` so Balloon-Windkessel states decay smoothly across `1.5–10 s` waits), sample `bold_sub` at exact slice-timed `TR` intervals (`k * TR`), apply bandpass/z-score matching `preproc`, and compute both **run-level FC loss (`fc_div`)** and **trial/block-level BOLD GLM contrast losses** (e.g., `Conj - Feat`, `Many - One`, `Anti - Pro`, `HighLoad - LowLoad`).

### Dataset-Specific Adaptation Plan

1. **Rank #1 — `ds003500` (`Feat19Sel`, `Conj19Sel`, `Feat1/9Inh`, `Conj1/9Inh`)**
   - **Empirical Structure**: `12` alternating blocks of `18` trials (`1400 ms` stimulus + `450/600/750 ms` ITI, `2600 ms` block instruction `'One'/'Many'` or `'Go'/'Stop'`); actual JPEG arrays live in `openneuro.org/ds003500/stimuli/*.jpg`. `223` runs include `11` adults, `12` ADHD children, and `15` controls.
   - **Changes Needed**:
     - `data.py`: Add `make_ds003500_generator` rendering (or loading `ds003500/stimuli/*.jpg` resized to `64×64`) `N=1` centered shapes vs `3×3` (`N=9`) arrays of triangles/trapezoids in `{yellow, red, blue}` with `target_present` labels, and extend `task_ids` from feature/conjunction to `Go/NoGo` (`Inh` tasks) + `One/Many` (`Sel` tasks).
     - `model.py` / `train.py`: Support binary **Present vs. Absent** plus **No-Go response suppression** (withhold motor output or output explicit `NoGo` logit when `Go/NoGo` cue is `'Stop'` and target appears), plus **RT/Accuracy behavioral calibration** matching block `response_time_avg`, `false-pos`, and `false-neg` in `events.tsv` alongside run-level `BOLD` contrasts (`Array9 - Single1` and `ADHD vs Control` prior/timescale modulation).

2. **Rank #2 — `ds000119` (`visualguidedsaccade`) & `ds000121` (`incentiveantisaccade`)**
   - **Empirical Structure**: Blocked `VGS` (pro-saccade toward target) vs `ANTI` (`ANTICUE` `3.0 s` warning $\to$ `1.5 s` peripheral dot `cue_position` at `±3°/±6°/±9°`), with real oculomotor `score` (`0` = prosaccade error, `1` = correct) and saccadic `latency` (`~0.4–0.6 s`) per trial (`TR = 1.5 s`).
   - **Changes Needed**:
     - `data.py`: Replace `5×5` bars with a fixation cross (`white -> red` for `ANTI`, color cue for `VGS`, `$`/`#` reward ring for `ds000121`) followed by a transient (`75–150 ms`) peripheral dot at normalized horizontal eccentricity `x ∈ [-0.75, +0.75]`.
     - `model.py` / `train.py`: In **bilateral `76`-region mode (`bilateral_mode=True`)**, enforce balanced contralateral `rFEF / lFEF` motor mapping during warmup so saccades don't collapse to one hemifield, supervise gaze endpoint toward `+x_dot` (`VGS`) vs **mirror `-x_dot`** (`ANTI`), and fit empirical error rates + saccade latencies while projecting `rCCA` / `rFEF` activity through `make_bold` (`TR = 1.5 s`) against `ds000119`/`ds000121` `Anti > Pro` and `Reward > Neutral` BOLD/FC.

3. **Rank #3 — `ds001634` & `ds001635` (Cued Multi-Domain Visual Working Memory)**
   - **Empirical Structure**: `Cue (~3–5 s)` (`Num`, `Frac`, `Spat`) $\times$ `Load (Low=3, Med=5, High=7)` on a `4×4` grid $\to$ `Encode (10 s)` $\to$ `Maintain (10 s)` blank screen $\to$ `Probe (<=10 s)` changed item detection $\to$ `Rest (~10 s)` (`TR = 2.0 s`, `300–357` volumes).
   - **Changes Needed**:
     - `data.py`: Generate `4×4`-slot compound arrays (`Spatial` occupancy, colored/shaped `Fractal` glyphs, `Number` dot counts) paired cleanly across `Encode` and `Probe` frames with `1` changed slot in the cued domain.
     - `model.py` / `train.py`: Extend `cue_mode="transient_precue"` across multi-second blank `Maintain` intervals (`~5–10` discrete recurrent steps with scaled `dt` or adjusted `leak_override` in prefrontal `PFCDL`/`ContA`), feed `Encode -> Maintain (blank) -> Probe` sequences into `make_rollout`, and match both behavioral accuracy/RT and empirical **stage-specific BOLD (`Encode` vs `Maintain` vs `Probe`)** and FC matrices.

4. **Rank #4 — `ds001715` (`dts`: Attention vs. Action Evidence Accumulation)**
   - **Empirical Structure**: `408` runs (`TR = 2.4 s`), blockwise reward cues (`MotionReward`, `ColorReward`), trial-level bimodal noisy stimulus (`SignedMotionCohRight`, `SignedColorCohRight` ∈ `[-4..+4]`), binary choice `Choice_isRight`, and `RT` (`~1.5–2.8 s`).
   - **Changes Needed**:
     - `data.py`: Replace spatial saccade scenes with noisy bimodal random-dot/color-patch stimulus sequences (`T = 8–12` frames, no saccade required or foveal fixation only) parameterized by signed coherence levels `[-4..+4]`.
     - `model.py` / `train.py`: Focus on the `task_embed` (`MotionReward`/`ColorReward` attention weighting) $\times$ `use_topdown_gain` gating into sensory `V1/MT` vs `V4/Color` channels, convert confidence-threshold stopping step $\to$ predicted `RT` (`ms`), and fit joint behavioral `Choice + RT` distributions plus `dACC`/`CCA` conflict/uncertainty BOLD regressors (`|coh_relevant|` vs `|coh_irrelevant|`).

5. **Rank #5 — `ds001907` (`ANT` + `rest`) & Companion `ds000116` (EEG-fMRI Visual Oddball)**
   - **Empirical Structure**: `ds001907` alternates `0.2 s` cues (`NoCue`, `CenterCue`, `SpatialCue`) with `2.0 s` flanker arrows (`Congruent` vs `Incongruent`) alongside within-subject `rest` scans (`TR = 2.4 s`) in Healthy Aging vs. Parkinson's cohorts; `ds000116` runs `200 ms` visual oddball targets (`20%`) vs standards (`80%`) with simultaneous EEG + fMRI (`TR = 2.0 s`).
   - **Changes Needed**:
     - `data.py`: Implement peripheral/central `SpatialCue` flash + central-flanker arrow strings (`<<<<<`, `<<><<`) for `ds001907`, and `80/20` rare shape/color stream for `ds000116`.
     - `model.py` / `train.py` / `forward_monitors.py`: In `ds001907`, test spatial covert/overt orienting + executive flanker inhibition under age/PD subcortical-to-cortical coupling/velocity perturbations (`Exp 1B`-style) and compare task vs within-subject `rest` FC matrices (`r1_frac`, `eff_rank`). In `ds000116`, jointly apply `monitor_eeg_window` (comparing simulated `CPz`/`P300` target-minus-standard difference against legacy EEG) and `integrate_bold_and_fc` (`TR = 2.0 s`) to simultaneously constrain fast dipole and slow hemodynamic readouts.

---

## 4. Executed Foveal Stream Prototyping (`ds000116` & `ds000148`)

Following the survey above, we built prototype continuous-stream harnesses ([fit_ds000116.py](../../vbjax/app/visual_search/fit_ds000116.py), [fit_ds000148.py](../../vbjax/app/visual_search/fit_ds000148.py), and [run_oddball_nback_experiments.py](../../vbjax/app/visual_search/run_oddball_nback_experiments.py)) backed by subject-stratified empirical bundles ([pull_ds000116_ds000148.py](../../vbjax/app/visual_search/data_prep/pull_ds000116_ds000148.py)) for two non-verbal foveal tasks requiring neither language decoding nor saccade machinery (`Exps 1–5`, full report in [empirical_fitting_ds000116_ds000148.md](./empirical_fitting_ds000116_ds000148.md)):

| Dataset & Paradigm | Empirical Held-Out Benchmark | Best `CT-MHSA` (`Exps 1–5`) Summary | Key Architectural Mechanism |
| --- | --- | --- | --- |
| **`ds000116`** <br> *(Visual Oddball EEG+fMRI, `12/36` Train, `5/15` Test, `TR = 2.0 s`)* | `Hit=0.9893, FA=0.0000, RT=0.4238s` <br> `FC r1/effR = 0.3223 / 17.17` <br> `Ceilings: Topo-34=0.5042, PZ=0.7722, NV-87=0.8591` | **`Arm 1.2`**: `Hit=1.000, RT=0.251s, P300 Topo-34 r=+0.629, PZ Wave r=+0.753, Test FC=+0.239 (effR=21.6), NonVis-87=+0.178` <br> **`Schaefer-100 s_new=0.20` (`Exp 4`)**: **`PZ r=+0.834, NonVis-87=+0.644 (Exec=+0.527)`** | Cross-trial `M` persistence (`make_stream_rollout`) + prior-trial `[550..600ms)` EEG baseline + `symmetric_motor=False` + firing P300 vs surprise `||Delta M||_F` BOLD dissociation (`Exp 2`) |
| **`ds000148`** <br> *(Luminance-Equated Figural 2-Back + Lures & `RPM`, `34/102` Train, `15/45` Test, `TR = 1.8 s`)* | `Hit=0.7585, LureFA=0.1012, DistFA=0.0125 (8.1x capture)` <br> `d'_dist=3.0849, d'_lure=2.2774` <br> `Ceilings: Tgt>Dist NV=0.9493, Lure>Dist NV=0.9431` | **`Arm 3.2` (`PFCDL 2-Slot`)**: **`Hit=1.000, LureFA=0.000, d'_lure=+4.653, Tgt>Dist NV-87=+0.634, Lure>Dist NV-87=+0.724 (Exec=+0.764)`** <br> **`Schaefer-100 s_new=0.20` (`Exp 4`)**: **`Tgt>Dist NV-87=+0.690 (Exec=+0.752), Lure>Dist NV-87=+0.668 (+0.706)`** | Sparse anatomical prior (`prior_new_mean = -6.5`), `PFCDL` `t%2` alternating slots + timescale hierarchy (eliminating `Arm 3.1` 1-back familiarity capture `LureFA=0.508`), `Exp 5` `(sg=0.65, noise=0.12)` reproduces `LureFA=0.103` |
