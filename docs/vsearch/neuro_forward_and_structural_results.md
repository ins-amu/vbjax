# CT-MHSA Tracks 3 → 2 → 1: Neurological Forward Monitors, Cognitive Regimes, & Structural Sensitivity Report

All three tracks were implemented, tested (`17 / 17` GPU tests passing on `g3` `[CudaDevice(id=0)]` in `224.33 s`), and executed sequentially in the requested order (**Track 3 → Track 2 → Track 1**) on `g3` (`NVIDIA RTX A4000`, single-task `--ntasks=1` after diagnosing and fixing an initial HT duplicate-task Slurm interaction). Source, test, and specification changes are committed in [`de0e284`](../../mhsa_spec_261201.md) on branch `review_mhsa_vsearch`.

---

## Executive Summary of Findings

1. **Track 3 (Forward EEG/BOLD + Neurobiological Homotopy — [track3_results.json](./results/track3_results.json))**:
   - **EEG Fixation-Related Potentials (`dt = 5 ms`)**: Occipito-parietal `PO8` (`N2pc` analogue) cleanly separates `Target-Hit` (`~90 ms` peak) from `Distractor` and `Empty` fixations, and centro-parietal `CPz` (`CPP/P300`) exhibits late Hit positivity (`Hit - Dist = +0.0011`) correlated with single-fixation belief jumps (`r = +0.124`).
   - **Why BOLD Needs Circuit-Level Constraints Too**: On unconstrained `vsearch_feature_v2`, switching from `surprise_global` to un-z-scored `metabolic` drive slightly reduces global dominance (`r1_frac: 0.926 -> 0.904`, `eff_rank: 1.44 -> 1.64`) but leaves whole-brain BOLD synchronous because unconstrained weights synchronize all `37` active cortical nodes around the trial rhythm. Introducing **cortical timescale hierarchy + differentiable FC-diversity & structure-function regularization (`arm3b/3c`)** breaks the global mode (`r1_frac: 0.908 -> 0.391`, `eff_rank: 1.59 -> 7.16`, `r(FC, C_anat): +0.165 -> +0.588`).
   - **Annealed Homotopy Solves the Rigidity–Competence Trade-off**: Hard Step-0 biophysical constraints (`arm3b`) cripple behavioral accuracy (`N=4 AccT = 0.746, Hit12 = 0.512`), whereas **two-stage annealed homotopy (`arm3c`)** achieves **`N=4 AccT = 0.867, Hit12 = 0.711, N=8 AccT = 0.801, Probe A = 1.000, Probe B = +0.847`** while pruning 100% of non-anatomical edges (`max_new_edge = 0.00e+00`), halving metabolic activity (`0.0832 -> 0.0412`), cutting `r1_frac` (`0.908 -> 0.593`), and tripling BOLD effective rank (`1.59 -> 4.82`, `r(FC, C_anat) = +0.405`).

2. **Track 2 (Harder Cognitive Task Regimes — [track2_results.json](./results/track2_results.json))**:
   - **Conjunction Upgrade (Zero Orientation Leakage)**: Adding integer-exact peripheral radial moments (`use_periph_radial`) + prefrontal top-down sensory gain (`use_topdown_gain`) lifts Conjunction `N=4` from baseline `AccT = 0.631 / Hit12 = 0.252` to **`AccT = 0.752 / Hit12 = 0.482`** (`N=8: 0.707 / 0.379`, `Probe B = +0.344`) while preserving **bit-exact `0.000000` orientation invariance** (`max|periph(H) - periph(V)| == 0.0`).
   - **Target-Absent 3-Class Search**: `feat_3class` detects absence instantaneously via parallel color exclusion (`Abs = 1.000`, `stop_absent ~ 1.02`, slope `-0.008 steps/item`), while radial+topdown `conj_3class_guided` learns strong absent-evidence rejection (`N=8 Abs = 0.960`) that accelerates confidence stopping (`stop_absent: 7.92 -> 2.53` steps).
   - **Transient Pre-Cue Working Memory**: With `task_embed` presented only during a `50 ms` pre-trial cue and zeroed (`cue_scale = 0.0`) throughout `t = 0..6`, fast-leaking cortex (`leak=0.22`) fails (`N=4 AccT = 0.602, N=8 = 0.516, rPFCDL ||M||_t6/||M||_cue = 0.203`), whereas **cortical timescale hierarchy** retains **`62.2%`** of `rPFCDL ||M||_F` at fixation `t = 6` (`>2x` over `uniform_std` `29.4%`) and achieves **`N=4 AccT = 0.969 / Hit12 = 0.918`**, **`N=8 AccT = 0.922 / Hit12 = 0.840`**.

3. **Track 1 (Structural Sensitivity, Virtual Lesions, & Bilateral Neglect — [track1_results.json](./results/track1_results.json))**:
   - **Topology**: Variational TVB (`0.992`) and random ER (`0.977`, direct cross-lobe shortcuts) outperform pure unmodified `C_anat` (`0.820`) and degree-preserved Maslov–Sneppen rewiring (`0.895`), while severing V1/V2 long-range efferents collapses the agent (`0.496 / Hit12 = 0.098`).
   - **Conduction Delays**: Zero-shot slowdown from `v_c = 10 -> 1.5 mm/ms` monotonically degrades `AccT` (`0.875 -> 0.797`) and `Step1` (`3.33 -> 4.14`), shifts EEG frontal `F4` peak latency from `5 ms` to `80 ms` (`v_c <= 5.0`), and partially recovers after `600` plastic steps (`0.836 -> 0.863`).
   - **Neuropsychological Double Dissociation**: Ventral `rTCI [31]` lesion yields **visual agnosia** (spares target foveation `Hit12 = 0.609` vs intact `0.594`, collapses `AccT = 0.496` & `Probe A = 0.492`), whereas dorsal `rPCIP+rPCS [14,16]` (`Hit12 = 0.396`) and `rFEF [7]` (`Hit12 = 0.000`) yield **optic ataxia / oculomotor apraxia** while completely sparing forced-foveation perception (`Probe A = 1.000`).
   - **76-Region Bilateral Unilateral Neglect**: Unilateral right dorsal lesion collapses left-hemifield target foveation (`0.289 -> 0.066`), shifts gaze rightward (`-0.556 -> +0.005`), and abolishes left-target contralateral `PO8-PO7` EEG lateralization (`+0.0328 -> +0.0035`) while heightening right-target lateralization (`+0.0605`); left dorsal lesion zeroes right-hemifield foveation (`0.000`) and biases gaze leftward (`-0.617`).

---

## Track 3: Differentiable Forward Signals & Neurobiological Homotopy

### 3.1 EEG Fixation-Related Potentials & Balloon-Windkessel BOLD / FC

![Track 3 EEG Fixation-Related Potentials](./track3_eeg_frp_waveforms.png)

![Track 3 BOLD FC Spectrum and Contrasts](./track3_bold_fc_and_glm.png)

| BOLD Condition (`87.5 s`, `dt_sec=0.005`, `37` active cortical nodes) | Top-3 Eigenvalues ($\lambda_1, \lambda_2, \lambda_3$) | `r1_frac` | Effective Rank | $r(\text{FC}, C_{\text{anat}})$ |
| --- | --- | :---: | :---: | :---: |
| `Feat_N4_surprise_global` *(legacy z-score drive)* | `34.26, 1.81, 0.35` | `0.926` | `1.44` | `+0.173` |
| `Feat_N1_metabolic` | `34.15, 1.20, 0.82` | `0.923` | `1.49` | `+0.038` |
| `Feat_N4_metabolic` | `33.46, 1.32, 0.74` | `0.904` | `1.64` | `+0.116` |
| `Feat_N8_metabolic` | `33.91, 1.27, 0.65` | `0.916` | `1.55` | `+0.119` |
| `Conj_N1_metabolic` | `34.11, 1.02, 0.84` | `0.922` | `1.51` | `+0.084` |
| `Conj_N8_metabolic` | `33.00, 2.09, 0.65` | `0.892` | `1.69` | `+0.075` |

> [!NOTE]
> Regional BOLD contrast `Feat(N=8 - N=1)` is uniformly positive across sensory and dorsal regions (`rV1 +0.0913`, `rPCS +0.0391`, `rTCI +0.0329`, `rFEF +0.0216`, `rCCA +0.0514`), whereas `(Conj - Feat)@N=8` is negative because prior `vsearch_conjunction_v2` drifts on empty periphery (`Hit12=0.256`) while Feature actively engages targets (`Hit12=0.975`).

*TVB Interpretation*: Forward simulation exposes a sharp temporal-scale dissociation in task-performing whole-brain models. Fast (`5 ms`) laminar current-dipole EEG cleanly separates cognitive events at fixation scale (`PO8` N2pc selection at `90 ms`, `CPz` P300/CPP belief-update correlation `r = +0.124`), whereas slow (`~1 s`) Balloon-Windkessel hemodynamics low-pass-filter every trial's synchronous burst into a rank-1 global mode (`r1_frac ~ 0.90`, `eff_rank ~ 1.6`). Replacing the spatially z-scored `surprise_global` drive with raw `metabolic` drive is necessary to avoid normalization artifacts, yet insufficient on its own without circuit-level constraints (`Arm 3B/3C`) to de-synchronize nodes across the connectome. Moreover, the reversed `Conj < Feat` BOLD contrast demonstrates a critical lesson for task-TVB fMRI modeling: regional BOLD reflects **task difficulty × behavioral engagement**—an agent whose policy fails to foveate targets shows lower overall engagement than an actively searching one, mirroring real-world task-fMRI effort/disengagement non-monotonicities.

### 3.2 Three-Arm Progressive Neurobiological Homotopy

![Track 3 Progressive Homotopy Comparison](./track3_homotopy_comparison.png)

| Homotopy Arm (`256` ep) | `AccT` (`N=1/2/4/8`) | `Hit12` (`N=4`) | `Probe B cos` | `max_new_edge` | `mean\|y\|` | `BOLD r1_frac` | `BOLD eff_rank` | $r(\text{FC}, C_{\text{anat}})$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 3A: Unconstrained 2-Stage** | `0.926 / 0.973 / 0.965 / 0.902` | `0.863` | `+0.844` | `1.28e-3` | `0.0832` | `0.908` | `1.59` | `+0.165` |
| **Arm 3B: Hard Cold-Start** | `0.777 / 0.781 / 0.746 / 0.730` | `0.512` | `+0.743` | **`0.00e+00`** | **`0.0282`** | **`0.391`** | **`7.16`** | **`+0.588`** |
| **Arm 3C: Annealed Homotopy** | `0.887 / 0.891 / 0.867 / 0.801` | `0.711` | **`+0.847`** | **`0.00e+00`** | `0.0412` | `0.593` | `4.82` | `+0.405` |

*TVB Interpretation*: Part 3.2 captures the core **rigidity–competence dilemma** when embedding cognitive tasks into biophysically constrained TVB networks. Applying strict empirical anatomy (`new_edge_scale = 0`), cortical timescale gradients, metabolic sparsity, and FC-diversity penalties from Step 0 (`Arm 3B`) yields realistic high-dimensional structure-function coupling (`eff_rank = 7.16`, `r(FC, C_anat) = +0.588`) at the expense of impoverished sensorimotor policy learning (`N=4 AccT = 0.746, Hit12 = 0.512`). **Two-stage annealed homotopy (`Arm 3C`)** solves this cleanly: soft non-anatomical pathways bootstrap task routing early and are smoothly pruned to exact zero (`max_new_edge = 0.0`) before forward FC/EEG regularization ramps on—yielding a competent whole-brain policy (`N=4 AccT = 0.867, Probe B = +0.847`) running solely on empirical TVB tracts while halving firing (`0.0832 -> 0.0412`) and tripling BOLD dimensionality (`eff_rank = 4.82`, `r(FC, C_anat) = +0.405`).

---

## Track 2: Harder Cognitive Regimes (`Conjunction`, `Target-Absent`, `Pre-Cue WM`)

![Track 2 Conjunction Search Upgrade](./track2_conjunction_upgrade.png)

![Track 2 Target-Absent 3-Class Search](./track2_target_absent_treisman.png)

![Track 2 Transient Pre-Cue Working Memory](./track2_precue_working_memory.png)

| Experiment & Model | `N=1` | `N=2` | `N=4` | `N=8` | Key Mechanism Metric |
| --- | :---: | :---: | :---: | :---: | --- |
| **2A `baseline_meanpool_T6`** (`AccT / Hit12`) | `0.949 / 0.857` | `0.730 / 0.402` | `0.631 / 0.252` | `0.613 / 0.236` | `leak = 0.0` *(prior `vsearch_conjunction_v2`: `Probe B = -0.052`)* |
| **2A `conj_radial_base`** (`AccT / Hit12`) | `0.896 / 0.787` | `0.764 / 0.494` | `0.648 / 0.324` | `0.578 / 0.270` | `Probe B = +0.008`, `leak = 0.0` |
| **2A `conj_radial_topdown`** (`AccT / Hit12`) | `0.869 / 0.709` | **`0.824 / 0.611`** | **`0.752 / 0.482`** | **`0.707 / 0.379`** | **`Probe B = +0.344`**, `Probe A = 0.992`, `leak = 0.0` |
| **2B `feat_3class`** (`Acc / Abs`) | `0.674 / 1.000` | `0.738 / 1.000` | `0.768 / 1.000` | `0.738 / 1.000` | `stop_absent ~ 1.02`, slope `-0.008` |
| **2B `conj_3class_serial`** (`Acc / Abs`) | `0.307 / 0.122` | `0.529 / 0.500` | `0.514 / 0.635` | `0.498 / 0.984` | Blind serial guesses at high `N` |
| **2B `conj_3class_guided`** (`Acc / Abs`) | `0.361 / 0.236` | `0.535 / 0.544` | `0.609 / 0.790` | `0.645 / 0.960` | `stop_absent: 7.92 -> 2.53` steps |
| **2C `precue_uniform_fast`** (`AccT / Hit12`) | `0.859 / 0.730` | `0.641 / 0.352` | `0.602 / 0.258` | `0.516 / 0.160` | `rPFCDL \|\|M\|\|_t6/cue = 0.203` |
| **2C `precue_uniform_std`** (`AccT / Hit12`) | `0.844 / 0.688` | `0.941 / 0.840` | `0.977 / 0.914` | `0.930 / 0.793` | `rPFCDL \|\|M\|\|_t6/cue = 0.294` |
| **2C `precue_hierarchical_wm`** (`AccT / Hit12`) | `0.895 / 0.766` | **`0.977 / 0.938`** | **`0.969 / 0.918`** | **`0.922 / 0.840`** | **`rPFCDL \|\|M\|\|_t6/cue = 0.622`** |

*TVB Interpretation*: Track 2 establishes three cognitive modeling principles for TVB architectures:
- **Sensory Summary × Top-Down Co-dependence (`2A`)**: Prefrontal feature-based attention (`PFCDL -> V1`, `use_topdown_gain`) cannot guide saccades in a perceptual vacuum—adding coarse magnocellular radial dispersion (`use_periph_radial`) alone yields `Probe B = +0.008`, whereas coupling radial periphery *with* top-down executive gating jumps cue-vector alignment to `+0.344` and doubles `N=4` conjunction foveation (`0.252 -> 0.482`) without any bar-orientation leakage.
- **Treisman Pop-Out vs. Serial Termination (`2B`)**: Extending the readout to target-absent decisions reproduces classic psychophysics: feature search rejects absent displays in a single fixation regardless of set size (`~1.02` steps, slope `-0.008`), whereas guided conjunction search exhibits strong set-size-modulated stopping latencies and absent rejection (`96.0%` at `N=8`).
- **Endogenous Working Memory via Intrinsic Timescale Gradients (`2C`)**: Removing continuous task-cue input (`cue_scale = 0.0` during search) forces the model to behave like a true dynamical system rather than a feed-forward classifier. Slowing `rPFCDL` intrinsic decay (`leak ~ 0.012`) while keeping early `V1/V2` fast (`leak ~ 0.22`) retains `62.2%` of prefrontal state `M` across six saccades (`>2×` over uniform cortex) and preserves `>92%` search accuracy at `N=8`.

---

## Track 1: Structural Sensitivity, Virtual Lesions, & 76-Region Bilateral Neglect

![Track 1 Connectome Topology and Conduction Velocity](./track1_topology_and_velocity.png)

*TVB Interpretation (1A & 1B)*:
- **Topology (`1A`)**: On empirical fixed tracts alone (`topo_fixed_tvb`: `N=4 AccT=0.820 / Hit12=0.590, N=8 AccT=0.746`), sparse modular clustering imposes multi-hop bottlenecks compared to Variational TVB (`0.992 / 0.922`, `N=8: 0.938`) or unclustered `Erdos-Renyi` shortcuts (`0.977 / 0.941`, `N=8: 0.887`), which create direct `V1 -> FEF/PFC` bypasses (versus degree-preserving `Maslov-Sneppen`: `0.895 / 0.758`, `N=8: 0.828`, and pathway-severed collapse: `0.496 / 0.098`). This is a cautionary benchmark for cognitive connectome modeling: **pure task-loss optimization rewards non-biological long-range shortcuts unless anchored by empirical dMRI priors** (making KL/homotopy schedules like `Arm 3C` essential).
- **Conduction Delays (`1B`)**: Tract-length × velocity propagation (`L_ij / v_c`) has direct behavioral and electrophysiological consequences: slowing conduction velocity from `v_c = 10 -> 1.5 mm/ms` monotonically degrades `AccT` (`0.875 -> 0.844 -> 0.836 -> 0.797`), lengthens first-hit latency (`Step1: 3.33 -> 4.14`), and jumps frontal `F4` evoked peak latency from `5 ms` to `80 ms` once `v_c <= 5.0 mm/ms`. Notably, `600` plastic RL steps at demyelinated `v_c = 2.5` partially compensate (`AccT: 0.836 -> 0.863`), modeling white-matter delay adaptation.

![Track 1 Double Dissociation Virtual Lesions](./track1_double_dissociation_lesions.png)

### 1.1 Virtual Cortical Lesions (`N = 4`, `512` episodes on Fixed TVB Anatomy)

| Condition | Active `AccT` | Active `Hit12` (Where) | Forced `Probe A` (What) | Clinical Syndrome Analogue |
| --- | :---: | :---: | :---: | --- |
| `Intact` | `0.830` | `0.594` | `1.000` | Healthy baseline |
| `Ventral_rTCI` (`[31]`) | **`0.496`** | **`0.609`** *(spared)* | **`0.492`** | **Visual Agnosia** |
| `Dorsal_rPCIP_rPCS` (`[14,16]`) | `0.725` | **`0.396`** | **`1.000`** *(spared)* | **Optic Ataxia** |
| `Oculomotor_rFEF` (`[7]`) | `0.508` | **`0.000`** | **`1.000`** *(spared)* | **Oculomotor Apraxia** |
| `Executive_rPFCDL` (`[18]`) | `0.604` | `0.326` | `0.578` | Executive context loss |
| `PrimaryVisual_rV1` (`[35]`) | `0.496` | `0.125` | `0.516` | Cortical blindness |

*TVB Interpretation (`1C`)*: Without any lesion-specific training, anchoring sensory/oculomotor/categorical readouts to their anatomical Kötter–Stephan ROIs produces a crisp clinical double dissociation: ablating ventral temporal `rTCI` preserves overt visual search (`Hit12 = 0.609` vs `0.594`) yet reduces object recognition to chance (`Probe A = 0.492`, visual agnosia), whereas ablating dorsal parietal `rPCIP+rPCS` or oculomotor `rFEF` impairs or abolishes saccadic targeting (`0.396` / `0.000`) while leaving forced-foveation perception intact (`Probe A = 1.000`). Following an acute `rV2+rPCIP` cut (`Hit12 = 0.375`), allowing variational connectome plasticity reaches higher motor recovery (`0.574`) than fixed-tract readout retraining (`0.523`).

![Track 1 Bilateral 76-Region Neglect](./track1_bilateral_76_neglect.png)

### 1.2 Bilateral `76`-Region Hemispatial Neglect & Contralateral EEG Lateralization

| Condition (`512` ep `N=4`, `128` ep EEG) | `Left Hit12` | `Right Hit12` | `Mean Gaze X` | `LeftTarg (PO8-PO7)` | `RightTarg (PO7-PO8)` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Intact_Bilateral` | `0.289` | `0.037` | `-0.556` | `+0.0328` | `+0.0368` |
| `Right_Dorsal_Lesion` (`rPCIP/rPCS/rFEF=0`) | **`0.066`** | `0.056` | **`+0.005`** | **`+0.0035`** | **`+0.0605`** |
| `Left_Dorsal_Lesion` (`lPCIP/lPCS/lFEF=0`) | `0.347` | **`0.000`** | `-0.617` | — | — |
| `Callosotomy` | `0.298` | `0.015` | `-0.599` | — | — |

*TVB Interpretation (`1D` — Motor Symmetry Breaking & Contralesional Neglect)*: Although Stage 1 passive scanpaths are sampled symmetrically (`Uniform[-0.68, 0.68]^2`), Stage 1 optimizes only the ventral classification loss (`cls_loss`), leaving the bilateral `rFEF/lFEF -> head_saccade_w` policy head untrained and unconstrained. Because bilateral readouts are concatenated into one unconstrained linear layer without opponent contralateral inductive bias (e.g., `rFEF -> -dx`, `lFEF -> +dx`) or hemisphere-mirrored spatial coordinates (`gx`), whichever hemisphere acquires an initial random advantage under Stage 2 REINFORCE wins the motor exploration loop (here producing right-hemisphere / left-hemifield exploration dominance, `Mean Gaze X = -0.556`), while sensory `PO8/PO7` EEG N2pc remains symmetric (`+0.0328` vs `+0.0368`). Unilateral right dorsal lesioning then reproduces hallmark contralesional left neglect: left-target foveation drops `4.4×` (`0.289 -> 0.066`), gaze shifts ipsilesionally rightward (`-0.556 -> +0.005`), and left-target `PO8-PO7` EEG lateralization collapses (`+0.0328 -> +0.0035`) alongside contralesional disinhibition for right targets (`+0.0605`).
