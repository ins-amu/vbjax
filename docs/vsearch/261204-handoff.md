# CT-MHSA Cognitive Whole-Brain Modeling — PhD Reviewer Handoff (`2026-12-04`)

Welcome! This handoff orients you on the whole-brain Continuous-Time Multi-Head Self-Attention (`CT-MHSA`) visual-search and Open-fMIND / OpenNeuro neuroimaging modeling work on branch `review_mhsa_vsearch` (`git@github.com:ins-amu/vbjax`). Detailed numerical tables, statistical fits, and embedded figures live in the chronological phase reports under `docs/vsearch/`; this note explains **how the repository is organized, what we tried, where everything ran, how to verify/reproduce runs, and what worked versus what failed or remains open**.

---

## 1. Recommended Reading Order

1. **Architecture & Mathematical Spec**:
   - [`../../mhsa_spec_261201.md`](../../mhsa_spec_261201.md) — Complete specification covering Sections 1–13 (TVB cortical microcircuit, variational positive connectome, zero-oracle two-stage training, Tracks 1–3, `ds003500` / `ds000119` Round 1–2, and `ds000116` / `ds000148` foveal streams).
   - [`../visual_search_diagrams.md`](../visual_search_diagrams.md) — Mermaid architecture and RL rollout diagrams for the restarted `38`-region Right-Hemisphere visual-search agent.
2. **Chronological Phase Reports** (all figures staged locally in `./`):
   - **Phase 1 — Pure-RL Restart**: [`./visual_search_restart_results.md`](./visual_search_restart_results.md) (fixes 4 legacy bottlenecks; `N=1` calibration and `N=4` Feature vs. Conjunction search with zero-oracle RL).
   - **Phase 2 — Passive $\to$ Active Causal Ablation**: [`./passive_vs_active_ablation_report.md`](./passive_vs_active_ablation_report.md) (proves the `N=4` multi-object gap is non-stationary `info_gain` bootstrap co-adaptation, solved by zero-oracle passive pre-warming).
   - **Phase 3 — Tracks 3 $\to$ 2 $\to$ 1 (Neurobiological Forward Signals, Cognitive Regimes, & Structure)**: [`./neuro_forward_and_structural_results.md`](./neuro_forward_and_structural_results.md) (EEG/BOLD forward monitors, two-stage annealed homotopy, `3`-class target-absent search, transient pre-cue WM, lesions, delays, and `76`-region bilateral neglect).
   - **Phase 4 — Empirical Task Survey (`Open-fMIND`)**: [`./open_fmind_task_survey.md`](./open_fmind_task_survey.md) (screens `322` OpenNeuro datasets in `cbarbano/open-fmind`, pairs BIDS events from OpenNeuro S3, and benchmarks empirical FC eigenspectra).
   - **Phase 5 — `ds003500` (Visual Search + ADHD) & `ds000119` (Pro/Anti-Saccade + Development)**: [`./empirical_fitting_ds003500_ds000119.md`](./empirical_fitting_ds003500_ds000119.md) (strict `Train/Test` empirical BOLD/FC/RT/eye-tracking fits plus Round-2 Follow-Up `Exps 1–4`: tonic block BOLD, `NonVis-87` split GLM, native `HCP Schaefer-100`, subcortical SC race, and `16x16` active IOR).
   - **Phase 6 — `ds000116` (EEG-fMRI Visual Oddball) & `ds000148` (Figural 2-Back + Lures & `RPM`)**: [`./empirical_fitting_ds000116_ds000148.md`](./empirical_fitting_ds000116_ds000148.md) (`Exps 1–5`: continuous-stream `M` persistence, `34`-ch CAR EEG dipole vs. non-visual BOLD surprise dissociation, `PFCDL` `t%2` slot gating against `1-back` lures, native `Schaefer-100`, and `RPM` neural efficiency).

---

## 2. Codebase Layout

| Layer | Module / File | Responsibility |
| --- | --- | --- |
| **Core Microcircuit** | [`../../vbjax/ct_mhsa.py`](../../vbjax/ct_mhsa.py) | Paper-faithful L2/3 recurrent key–value fast weights `M` (`delta_rule=1`), L5 query retrieval (`W_Q, W_Y`), and delayed ring-buffer connectome coupling. |
| **Agent & Connectomes** | [`../../vbjax/app/visual_search/model.py`](../../vbjax/app/visual_search/model.py) | Two-stream zero-leakage retina (`fovea_forward`, `periph_forward` + optional radial moments & active IOR), variational Log-Normal positive connectome, `38`-RH / `76`-bilateral / `100`-Schaefer ROI bindings, `symmetric_motor`, and cortical noise (`noise_key`). |
| **Connectome Assets** | [`../../vbjax/app/visual_search/schaefer100_connectome.py`](../../vbjax/app/visual_search/schaefer100_connectome.py) | Loads tracked HCP `Schaefer-100` (`17Networks`) DTI connectome ([`schaefer100_hcp.npz`](../../vbjax/app/visual_search/schaefer100_hcp.npz)) and `76`-region Kötter–Stephan connectome ([`connectivity_76.zip`](../../vbjax/app/visual_search/connectivity_76.zip) / [`regions76.json`](../../vbjax/app/visual_search/regions76.json)). |
| **Synthetic Stimuli & Rollouts** | [`../../vbjax/app/visual_search/data.py`](../../vbjax/app/visual_search/data.py), [`../../vbjax/app/visual_search/train.py`](../../vbjax/app/visual_search/train.py) | `128x128` zero-leakage Feature/Conjunction/`3`-class generators; `make_rollout` (saccadic + `16x16` Posner IOR priority mode), `make_stream_rollout` (continuous inter-trial `M` persistence), A2C/GAE, and masked parameter freezing (`make_optimizer`). |
| **Probes & Behavioral Eval** | [`../../vbjax/app/visual_search/assessment_probes.py`](../../vbjax/app/visual_search/assessment_probes.py), [`../../vbjax/app/visual_search/evaluate_agent.py`](../../vbjax/app/visual_search/evaluate_agent.py) | Zero-leakage sanity check (`Probe 0`), forced-scanpath memory (`Probe A`), cue-conditioned `FEF` targeting (`Probe B`), and set-size (`N=1,2,4,8`) evaluation. |
| **Forward Monitors & Empirical Bridge** | [`../../vbjax/app/visual_search/forward_monitors.py`](../../vbjax/app/visual_search/forward_monitors.py), [`../../vbjax/app/visual_search/empirical_bridge.py`](../../vbjax/app/visual_search/empirical_bridge.py) | Laminar current-dipole EEG (`64`-ch biosemi & `34`-ch CAR custom leadfields), `mode="metabolic"` drive (`25%` synaptic + `50%` firing + `25%` `||Delta M||_F`), `P_homol` (`100x76`) mapping, resolvent noise diffusion, scanner-continuous Balloon-Windkessel (`dt=0.05s`), DCT filtering, `NonVis-87` split GLM, and differentiable hazard RT. |
| **Synthetic Experiment Suites** | [`../../vbjax/app/visual_search/experiments.py`](../../vbjax/app/visual_search/experiments.py), [`../../vbjax/app/visual_search/track1_structure.py`](../../vbjax/app/visual_search/track1_structure.py), [`../../vbjax/app/visual_search/track2_tasks.py`](../../vbjax/app/visual_search/track2_tasks.py), [`../../vbjax/app/visual_search/track3_neuro.py`](../../vbjax/app/visual_search/track3_neuro.py) | Phase 2 passive-vs-active ablation suite + Phase 3 Track 1 (topology, `v_c` delays, agnosia/ataxia lesions, `76`-region neglect), Track 2 (conjunction radial/top-down, target-absent, transient pre-cue WM), and Track 3 (FRP/P300, BOLD rank, 3-arm homotopy). |
| **Empirical Saccade & Search Harnesses** | [`../../vbjax/app/visual_search/fit_ds003500.py`](../../vbjax/app/visual_search/fit_ds003500.py), [`../../vbjax/app/visual_search/fit_ds000119.py`](../../vbjax/app/visual_search/fit_ds000119.py), [`../../vbjax/app/visual_search/run_next_experiments.py`](../../vbjax/app/visual_search/run_next_experiments.py) | Subject-stratified training/eval harnesses for `ds003500`, `ds000119`, and Follow-Up `Exps 1–4` (`NonVis-FT` + tonic blocks, `Schaefer-100`, SC race + 2D ADHD grid, `16x16` active IOR). |
| **Empirical Foveal Stream Harnesses** | [`../../vbjax/app/visual_search/fit_ds000116.py`](../../vbjax/app/visual_search/fit_ds000116.py), [`../../vbjax/app/visual_search/fit_ds000148.py`](../../vbjax/app/visual_search/fit_ds000148.py), [`../../vbjax/app/visual_search/run_oddball_nback_experiments.py`](../../vbjax/app/visual_search/run_oddball_nback_experiments.py) | Continuous stream harnesses for `ds000116` (oddball `34`-ch EEG + fMRI + RT) and `ds000148` (luminance-equated figural `2-back` + `PFCDL` `t%2` slot comparator) plus `Exps 1–5`. |
| **Data-Prep Scripts (`Open-fMIND` / S3)** | [`../../vbjax/app/visual_search/data_prep/explore_and_fetch_top5.py`](../../vbjax/app/visual_search/data_prep/explore_and_fetch_top5.py), [`../../vbjax/app/visual_search/data_prep/pull_ds003500_ds000119.py`](../../vbjax/app/visual_search/data_prep/pull_ds003500_ds000119.py), [`../../vbjax/app/visual_search/data_prep/pull_ds000116_ds000148.py`](../../vbjax/app/visual_search/data_prep/pull_ds000116_ds000148.py) | Reproducible downloaders/builders that join `cbarbano/open-fmind` BOLD/FC parquet + NIfTI with OpenNeuro / Legacy OpenfMRI S3 BIDS `*_events.tsv`, stimuli, and EEG; respect `OPEN_FMIND_ROOT`. |
| **Unit & Regression Tests (`8` files)** | [`../../vbjax/tests/test_ct_mhsa.py`](../../vbjax/tests/test_ct_mhsa.py), [`../../vbjax/tests/test_ct_mhsa_delays.py`](../../vbjax/tests/test_ct_mhsa_delays.py), [`../../vbjax/tests/test_ct_mhsa_rollout.py`](../../vbjax/tests/test_ct_mhsa_rollout.py), [`../../vbjax/tests/test_visual_search.py`](../../vbjax/tests/test_visual_search.py), [`../../vbjax/tests/test_neuro_and_structure.py`](../../vbjax/tests/test_neuro_and_structure.py), [`../../vbjax/tests/test_empirical_fitting.py`](../../vbjax/tests/test_empirical_fitting.py), [`../../vbjax/tests/test_next_experiments.py`](../../vbjax/tests/test_next_experiments.py), [`../../vbjax/tests/test_oddball_nback.py`](../../vbjax/tests/test_oddball_nback.py) | Offline regression suite covering core `CT-MHSA`, ring-buffer delays, zero leakage, forward EEG/BOLD autodiff, `Schaefer-100` homology/symmetry, continuous HRF timing (`TR=1.8s/3.0s`), stream `M` persistence, `34`-ch CAR leadfields, and luminance-matched `2-back` streams (`26/26` tests pass with zero external data). |

---

## 3. Where We Ran It & Data Locations

* **Git Branch & Worktree**: Branch `review_mhsa_vsearch` on `git@github.com:ins-amu/vbjax`.
* **Runtime Container**: Apptainer image `~/mhsa_e0/vbjax-jax.sif` (JAX + CUDA + `pytest`). Always bind `/mnt/tngark` (`-B /mnt/tngark`) when running empirical fits (`ds003500`, `ds000119`, `ds000116`, `ds000148`), and add `--nv` inside GPU allocations.
* **Cluster Hardware**: Full empirical trainings were run via Slurm on `g3` (`srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G ...`), with CPU offline tests runnable directly on the login/compute node inside Apptainer. Note: in `Track 1–3`, Slurm `srun` required `--ntasks=1` to avoid duplicate JAX host execution.
* **Empirical Storage & Tracked Summaries**:
  * Large raw downloads and compiled `.npz` empirical target bundles reside on shared storage at `/mnt/tngark/open_fmind/` (overridable at runtime via `OPEN_FMIND_ROOT`):
    * `ds003500_targets.npz`, `ds000119_targets.npz`, `ds000116_targets.npz`, `ds000116_eeg_erps.npz`, `ds000148_targets.npz`
  * Lightweight JSON noise-ceiling summaries and every experiment's quantitative results (`21` files total) are checked into `docs/vsearch/results/` so reports render and inspect standalone on GitHub:
    * Data summaries: [`top5_summary.json`](./results/top5_summary.json), [`ds003500_targets_summary.json`](./results/ds003500_targets_summary.json), [`ds000119_targets_summary.json`](./results/ds000119_targets_summary.json), [`ds000116_targets_summary.json`](./results/ds000116_targets_summary.json), [`ds000148_targets_summary.json`](./results/ds000148_targets_summary.json)
    * Experiment outputs: [`track1_results.json`](./results/track1_results.json), [`track2_results.json`](./results/track2_results.json), [`track3_results.json`](./results/track3_results.json), [`ds003500_results.json`](./results/ds003500_results.json), [`ds000119_results.json`](./results/ds000119_results.json), [`next_experiments_results.json`](./results/next_experiments_results.json) (`next_exp1..4_results.json`), and [`oddball_nback_results.json`](./results/oddball_nback_results.json) (`oddball_nback_exp1..5_results.json`)
  * Model checkpoints (`*.pkl`) and full `runs/` outputs remain local and gitignored (`*.pkl`, `runs/`).

---

## 4. How to Get Started

### A. Run the Full Offline Regression Test Suite (`26` tests, no `/mnt/tngark` needed)
```bash
apptainer exec ~/mhsa_e0/vbjax-jax.sif pytest -v \
  vbjax/tests/test_ct_mhsa.py \
  vbjax/tests/test_ct_mhsa_delays.py \
  vbjax/tests/test_ct_mhsa_rollout.py \
  vbjax/tests/test_visual_search.py \
  vbjax/tests/test_neuro_and_structure.py \
  vbjax/tests/test_empirical_fitting.py \
  vbjax/tests/test_next_experiments.py \
  vbjax/tests/test_oddball_nback.py
```

### B. Fast Smoke Verification on Empirical Suites (`--smoke`, GPU or CPU)
```bash
# ds003500 + ds000119 Round-2 follow-up experiments (single exp or all)
srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G -t 0:10:00 \
  apptainer exec --nv -B /mnt/tngark ~/mhsa_e0/vbjax-jax.sif \
  python3 -m vbjax.app.visual_search.run_next_experiments --exp 1 --smoke --out runs/smoke_next

# ds000116 Oddball + ds000148 2-Back experiments (single exp or all)
srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G -t 0:10:00 \
  apptainer exec --nv -B /mnt/tngark ~/mhsa_e0/vbjax-jax.sif \
  python3 -m vbjax.app.visual_search.run_oddball_nback_experiments --exp 1 --smoke --out-dir runs/smoke_oddball
```

### C. Full GPU Re-Runs (Drop `--smoke`)
```bash
# ds003500 / ds000119 Round-1 & Round-2
srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G -t 0:45:00 \
  apptainer exec --nv -B /mnt/tngark ~/mhsa_e0/vbjax-jax.sif \
  python3 -m vbjax.app.visual_search.fit_ds003500 --out runs/fit_ds003500

srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G -t 0:45:00 \
  apptainer exec --nv -B /mnt/tngark ~/mhsa_e0/vbjax-jax.sif \
  python3 -m vbjax.app.visual_search.fit_ds000119 --out runs/fit_ds000119

srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G -t 1:30:00 \
  apptainer exec --nv -B /mnt/tngark ~/mhsa_e0/vbjax-jax.sif \
  python3 -m vbjax.app.visual_search.run_next_experiments --exp all --out runs/next_experiments

# ds000116 + ds000148 (Exps 1-3, 5 run in ~25m; Exp 4 Schaefer-100 vs CoCoMac-76 takes ~37m on g3)
srun -p run -w g3 --gres=gpu:1 -c 6 --mem=20G -t 1:30:00 \
  apptainer exec --nv -B /mnt/tngark ~/mhsa_e0/vbjax-jax.sif \
  python3 -m vbjax.app.visual_search.run_oddball_nback_experiments --exp all --out-dir runs/oddball_nback
```

### D. Rebuilding Empirical Target Bundles Elsewhere (Without `/mnt/tngark`)
If `/mnt/tngark/open_fmind` is unavailable, set `OPEN_FMIND_ROOT=/path/to/cache` (note: downloads raw BIDS/Open-fMIND data from HuggingFace & S3) and run [`pull_ds003500_ds000119.py`](../../vbjax/app/visual_search/data_prep/pull_ds003500_ds000119.py) and [`pull_ds000116_ds000148.py`](../../vbjax/app/visual_search/data_prep/pull_ds000116_ds000148.py), passing the same `OPEN_FMIND_ROOT` env var to training runs.

---

## 5. What We Tried & Summary of Findings (Positive vs. Negative)

Over six sequential phases, we moved from debugging a stalled pure-RL visual-search agent (`N=4/8`) to testing `CT-MHSA` as a falsifiable whole-brain cognitive-neuroimaging model across four held-out human datasets (`ds003500`, `ds000119`, `ds000116`, `ds000148`). See the phase reports for exact numbers, statistical ceilings, and figures; the main conceptual lessons are:

### Positive Findings
* **Zero-Oracle Active Search & Bootstrap Resolution (`Phases 1–2`)**: Removing Step-0 retinal/peripheral leakage and decoupling `info_gain` co-adaptation via zero-oracle passive pre-warming rescues `N=4` pure-RL search cleanly; frozen random `(W_K, W_V)` with `delta_rule = 1` fast weights suffices across randomized scanpaths.
* **Mechanistic Dissociations & Annealed Homotopy (`Phase 3`)**: Two-stage annealed homotopy resolves the biophysical rigidity-vs-competence tradeoff (`0` non-anatomical edges surviving, higher BOLD effective rank); ventral (`rTCI`) vs. dorsal (`rPCIP/rFEF`) lesions reproduce agnosia vs. optic ataxia; bilateral `76`-node dorsal lesions reproduce contralateral neglect in both gaze and EEG; and cortical timescale gradients enable `50 ms` pre-cue working-memory retention.
* **Non-Visual fMRI & Multimodal EEG-BOLD Dissociation (`Phases 5–6`)**:
  * Separating early visual ROIs from the `87` non-visual and frontoparietal executive ROIs (`NonVis-87`), combined with tonic inter-trial set maintenance and `0.0039 Hz` `quasiraw` filtering (instead of `0.01 Hz` `preproc`, which erases slow `ANTI > VGS` variance in `ds000119`), lifts held-out non-visual GLM alignment substantially across `ds003500` and `ds000119`.
  * Replacing projected `CoCoMac-76 -> 100` with native `HCP Schaefer-100` rescues strict `s_new = 0.0` anatomical routing (`ds003500` `Exp 2`, `ds000119` `SPL->FEF`), quadruples held-out `ds000116` oddball `NonVis-87` BOLD alignment, and pushes `PZ` ERP alignment above the `Train-Test` ceiling (`Exp 4`).
  * On `ds000116` oddball (`Exps 1–2`), anchoring EEG baseline subtraction to the **preceding trial's blank tail `[550..600 ms)`** + unimanual polarity (`symmetric_motor=False`) aligns `34`-ch P300 topography and `PZ` wave morphology across Held-Out Test, generalizes zero-shot to size-equated and rarity-swapped (`20% vs 80%`) controls, and double-dissociates **firing-driven P300** from **surprise-driven (`||Delta M||_F`) non-visual fMRI**.
  * On `ds000148` figural `2-back` (`Exps 3–5`), persistent `M` without ordinal structure (`Arm 3.1`) suffers `1-back` familiarity capture (`d'_lure < 0`), whereas alternating `PFCDL` `t%2` slot gating (`Arm 3.2`) + sparse initial anatomy (`prior_new_mean = -6.5`) resolves lures cleanly, recovers high visual-confound-free `NonVis-87` / `Exec` GLM alignment, and reproduces empirical `Lure FA` and Neubauer–Fink neural efficiency degradation under reduced `PFCDL` slot gain and elevated cortical noise.

### Negative Findings, Caveats & Open Blockers
* **Stimulus-Driven Boxcar Inflation in `All-100` GLM (`Phase 5`)**: On `ds003500`, strong `All-100` GLM correlation was heavily leveraged by the `13` early visual ROIs reacting to `N=9` vs `N=1` stimulus energy (`r ~ +0.88` for pure boxcar-HRF), motivating `NonVis-87` scoring and luminance-equated `ds000148` validation.
* **Missing Target-Found Working-Memory Latch (`Phase 5 Exp 4`)**: Adding active `16x16` Posner IOR unlocks multi-saccade scanning on `ds003500` `3x3` arrays (`4/7` fixations), *but* because decision logits pool linearly across steps without a dedicated high-confidence found-item WM latch, late distractors overwrite an earlier found target and cap `Conj9`/`NoGo9` accuracy.
* **Behavioral Disengagement Masks Effort/Control Contrasts (`Phases 3, 5`)**: When a difficult or lesioned policy disengages (e.g. cold-start Conjunction drifting on empty space, `ds003500` `ADHD` cue-gain drop speeding RTs instead of slowing them in 1D sweeps, or weak `PFCDL` slot gain in `ds000148` `Exp 5` driving negative `dacc_lure_amp_sim`), downstream BOLD/Effort drops unless cortical noise / disengagement is modeled jointly (`2D ADHD Grid`).
* **Synchrony vs. Dimensionality Tradeoff on `2-Back` & `Schaefer-100` (`Phase 6 Exps 3–4`)**: Alternating `PFCDL` `t%2` gating in `ds000148` (`Arm 3.2` and `Schaefer-100`) achieves strong behavioral lure rejection and `NonVis-87` GLM alignment, *but* pushes whole-brain `FC` into low-rank trial-rhythm synchrony (`r1_frac` much higher than empirical `Test`, lowering `Test FC r` below asynchronous `Arm 3.1` and `CoCoMac-76`).
* **`ds000116` Visual/Timecourse Residuals & Fast RTs (`Phase 6 Exps 1, 4`)**: Even when `P300` topography, `PZ` ERP waveforms, and `NonVis-87` GLM align strongly, simulated button RTs stay faster than human RTs (`0.22–0.27 s` vs `0.424 s`), and `ds000116` held-out `quasiraw r_vis_13` and raw BOLD timecourse correlations (`ts_trace`) remain negative (though `Preproc r_vis_13` flips positive under `Schaefer-100`).
* **Oculomotor Cue-Control Limits (`Phase 1 Probe B`, `Phase 5`)**: Multi-object RL `rFEF` still shows biased peripheral capture rather than symmetric dynamic cue routing without supervised/hybrid guidance or bilateral opponent shaping, and raw `Schaefer-100` `Exp 2` in `ds000119` yields lower absolute `ANTI` / `FC` fits than heavily Stage-2-tuned `CoCoMac-76`.

---

## 6. Suggested Entry Points for Critical Review

If you are reviewing this codebase and results critically for correctness, biological plausibility, and next paper steps, three places merit closest scrutiny:
1. [`../../vbjax/app/visual_search/forward_monitors.py`](../../vbjax/app/visual_search/forward_monitors.py) & [`../../vbjax/app/visual_search/empirical_bridge.py`](../../vbjax/app/visual_search/empirical_bridge.py) — check the metabolic BOLD drive weights, `P_homol` (`100x76`) ROI homology table, outward-normal EEG leadfield construction, and DCT `quasiraw` vs `preproc` spectral matching.
2. [`../../vbjax/app/visual_search/fit_ds000116.py`](../../vbjax/app/visual_search/fit_ds000116.py) & [`../../vbjax/app/visual_search/fit_ds000148.py`](../../vbjax/app/visual_search/fit_ds000148.py) — inspect Stage-2 encoder freezing, noise-free GLM vs OU-noise `FC` separation, preceding-trial EEG baseline anchoring, and the `r1_frac` synchrony tradeoff introduced by `t%2` `PFCDL` slot gating.
3. [`./results/oddball_nback_results.json`](./results/oddball_nback_results.json) (and the rest of `docs/vsearch/results/`) alongside [`../../vbjax/tests/test_empirical_fitting.py`](../../vbjax/tests/test_empirical_fitting.py), [`../../vbjax/tests/test_next_experiments.py`](../../vbjax/tests/test_next_experiments.py), and [`../../vbjax/tests/test_oddball_nback.py`](../../vbjax/tests/test_oddball_nback.py) — check exact held-out evaluation numerics against the noise ceilings and `Test` splits.
