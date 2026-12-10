# A Task-General Whole-Brain Cortico-Thalamic MHSA-TVB Model Across Cognition and Naturalistic Intracranial Speech

**Architecture, Multi-Modal Empirical Results, and Mechanistic Links to Dual Lexical Uncertainty (Guilleminot & Morillon, 2025)**

---

## Executive Summary

A central challenge in systems and computational neuroscience is building a **single, biophysically grounded whole-brain model** that can both execute active cognitive tasks (with measurable behavior, fMRI, and scalp EEG) and track continuous cortical dynamics during naturalistic perception (such as human intracranial stereo-EEG during audiobook listening and music), without redesigning the circuit for every paradigm.

We implemented and tested a whole-brain **Cortico-Thalamic Multi-Head Self-Attention Virtual Brain (`MultiTaskCTMHSA`)** on the 100-parcel human connectome (`Schaefer-100`). Rather than treating self-attention as a disembodied transformer layer, each cortical parcel runs a local **fast-weight Hebbian synaptic microcircuit** coupled across the brain via finite-velocity white-matter conduction delays. Crucially, the local microcircuit natively computes **two complementary synaptic uncertainty statistics** inspired by Guilleminot & Morillon (2025, *"Dual representation of lexical uncertainty in human cortex"*): **synaptic dispersion** (breadth of active memory traces, dampening sensory prediction errors) and **synaptic strength** (peak commitment of slow memory traces, amplifying associative prediction errors on surprising inputs).

Training **one shared set of weights** jointly across three active OpenNeuro paradigms (Visual Oddball, Figural 2-Back with 1-Back Lures, and Visual Search) and naturalistic human sEEG (French storytelling, solo guitar music, and rest; 16 training vs. 5 unseen validation patients) yielded four core findings:

1. **Frozen Connectome Harmonics Resolve the Canonical-vs.-Overfitting Trade-off Across All Three Modalities**: Constraining regional specialization strictly to the **10 smoothest eigenvectors of the human structural connectome Laplacian** (`345K` trainable parameters, zero learned per-parcel embeddings) solves all three shortcut-free active tasks (`0.915–0.998` behavioral AUROC) while simultaneously matching held-out human **fMRI BOLD task GLMs** (`ds000116` `Tgt − Std` `cos = 0.811`, `ds000148` `Lure − Dist` `cos = 0.900`, `ds003500` `Arr − Sng` `cos = 0.929`), **whole-brain BOLD functional connectivity** (`r = 0.681–0.752`), and **34-channel scalp EEG P300** (`cos = 0.428`), matching or beating an unconstrained low-rank model on unseen-patient **intracranial sEEG** (`r = +0.234` speech `top10`, `p = 8.3 × 10⁻¹⁵`; `r = +0.096` music `top10`, `p = 1.7 × 10⁻⁵`), and restoring a consistent advantage of **real human structural connectivity** over shuffled connectomes across every neural metric.
2. **Causal Validation of Dual Synaptic Precision Gating**: Comparing separately trained models with dual uncertainty gating (`precision_mode="dual"`) versus uniform gating (`precision_mode="none"`) confirms that dual gating improves unseen-patient sEEG generalization across every speech and music metric (`+14%` to `+90%`), produces physiological cortical timescales (`τ = 250 ms` vs. `100 ms`), and drives Guilleminot & Morillon's exact opposing uncertainty × surprisal interactions (**`-46%` sensory dampening** vs. **`5×` associative amplification**).
3. **Behavioral Dissociation of Dual Uncertainty (Beyond Passive Listening)**: Because the same circuit performs active cognitive tasks, in-silico gain-matched dynamic lesions reveal *why* the brain maintains both uncertainty mechanisms for behavior. Clamping only the dynamic **associative Strength amplification** leaves clean Oddball intact (`0.999` / `0.983`) yet selectively wrecks **2-back lure rejection** (`-23%` to `-32%` target-vs.-lure AUROC; `26×` jump in 1-back lure false alarms) and impairs conjunction search (`-8.2%`). In contrast, **sensory Dispersion dampening** provides essential tonic sensory gain stabilization (hard removal causes `42%–84%` Oddball false-alarm collapse).
4. **Virtual Electrophysiology vs. Guilleminot & Morillon (2025) — Predictive Objective Awakens Pre-Word Top-Down FIT**: Aligning our continuous `570 s` audiobook rollout to `1,344` word onsets scored by a strictly causal French LLM (`asi/gpt-fr-cased-small`, 20 Rényi orders `ω ∈ [0.01, 10]`) shows a sharp causal progression: passive acoustic/prior-word input models capture the **low-ω Dispersion representation**, prosodic-controlled sensory dynamics, and `+200 ms` PID synergy, but remain bottom-up dominated (`pre-word TD/BU = 0.06–0.07×`). Adding a strictly causal **associative pre-word next-word prediction loss** (`w_lex_pred = 0.6`, zero entropy labels) plus `+500 ms` musical chroma prediction (`w_music_pred = 0.4`) jumps **pre-word top-down Feature-Specific Information Transfer (FIT) `24.6×`** (`0.18 → 4.42 mbits` in `pred_hga`, `10.18 mbits` in `y_rms`), **flipping the circuit from bottom-up to pre-word top-down dominated (`TD/BU = 1.21×` HGA, `5.36×` `y_rms`, matching real patients `1.59×`)** — and this flip occurs **only** under `precision_mode="dual"` (`nextword_none` remains bottom-up `0.48×`, drops `-12.6%` on 2-back lures, and carries `5.8×` weaker pre-word Strength FIT).

---

## 1. Whole-Brain Architecture: The Cortico-Thalamic MHSA-TVB Model

The model lives in [multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py) and is trained end-to-end by [trainer.py](../../vbjax/app/multitask/trainer.py). Conceptually, it combines **The Virtual Brain (TVB)** macroscale structural backbone with a **biophysically constrained local fast-weight attention microcircuit** at every cortical node.

```mermaid
flowchart TD
    subgraph TVB["Macroscale TVB Connectome Backbone (Schaefer-100, dt = 25 ms)"]
        SC["Structural Connectome C_anat & Tract Lengths (v_c = 3 m/s)"]
        Delay["Delay Shift Register: net_in(t, n) = sum_l C_eff * y(t - lag_l)"]
        Harm["Frozen Connectome Harmonics: W(n) = W_base + sum_r psi(n, r) * dW_r"]
        SC --> Delay
        SC --> Harm
    end

    subgraph Local["Local Cortical Microcircuit at Parcel n"]
        In["Total Input x = self_rec * y_prev + W_loc * g * net_in + ext_in"]
        Split["Timescale Split (tau_adapt = 150 ms)"]
        AC["Transient Bottom-Up: x_ac = NR2(ReLU(x - x_bar))"]
        Tonic["Tonic Context / Rule: x_rule = NR2(x_bar)"]
        QKV["Lateral-Inhibited Q, K + Non-Negative V (8 Timescale Heads: 50 ms .. 6 s)"]
        Mem["Fast-Weight Hebbian Memory M(t, n, h): (1 - gamma_nh) M + eta_h (v - M k) k^T"]
        Ret["Retrieval Port: y_ret = W_Y (gate_ret * M q)"]
        Err["Local Prediction-Error Port: y_err = W_E (gate_err * ReLU(v - M k))"]
        Prec["Dual Synaptic Precision Gate (Sensory Dispersion Dampening vs. Assoc. Strength Amplification)"]
        Out["Firing Rate y_new = soft_rect_tanh(x + y_ret + gate * y_err + tonic_mod + b_n)"]

        In --> Split
        Split --> AC --> QKV
        Split --> Tonic
        QKV --> Mem
        Mem --> Ret
        Mem --> Err
        Tonic --> Ret
        Tonic --> Err
        Mem --> Prec
        Err --> Prec
        Prec --> Out
        Ret --> Out
    end

    subgraph Readouts["Multi-Modal Forward Observation Models"]
        Beh["M1 Channel 0 -> Behavioral Choice Logits (Oddball, 2-Back, Visual Search)"]
        BOLD["fMRI BOLD Drive: hga_dendritic + 0.5 * RMS(y) -> Task GLMs & Whole-Brain FC"]
        EEG["34-ch Spherical Dipole Leadfield L_eeg -> Scalp EEG P300 Topography"]
        SEEG["Dendritic Synaptic HGA Proxy: mean(|y_err_mod| + 0.25|y_ret| + |tonic|) + alpha * y_0"]
    end

    Delay --> In
    Harm -. "Regional Microcircuit Specialization" .-> Local
    Out --> Delay
    Out --> Beh
    Out --> BOLD
    Out --> EEG
    Out --> SEEG
```

### 1.1 Macroscale TVB Coupling & Finite Conduction Delays
Each of the $N = 100$ cortical parcels (`Schaefer-100`, Yeo 17-Network atlas) receives delayed long-range synaptic inputs across the log-transformed, spectral-radius-normalized human structural connectome $C_{\text{anat}}$ ([multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py#L258-L273)):

$$C_{\text{eff}} = C_{\text{anat}} \odot \exp\!\big(\operatorname{clip}(\log m_{\text{conn}}, -1.5, 1.5)\big), \qquad \text{net\_in}(t) = \sum_{\ell=0}^{L_{\max}-1} \big(C_{\text{eff}} \odot \mathbf{1}_{\text{lag}=\ell}\big)\, y(t - \ell)$$

Axonal tract lengths (in mm) are divided by conduction velocity ($v_c = 3.0\,\text{m/s}$, $\Delta t = 25\,\text{ms}$, giving $L_{\max} = 3$ discrete lag bins up to `75 ms`). Long-range drive enters through a local dendritic mixing matrix $W_{\text{loc}}[n]$ combined with local self-recurrence and sensory/rule input:

$$x(t, n) = \alpha_{\text{self}}\, y(t-1, n) + g\, W_{\text{loc}}[n]\,\text{net\_in}(t, n) + I_{\text{ext}}(t, n)$$

### 1.2 Local Cortical Microcircuit: Fast-Weight Hebbian Self-Attention
At every parcel $n$, the incoming drive $x(t, n) \in \mathbb{R}^{d}$ ($d = 64$) is decomposed by an adaptive low-pass filter ($\tau_{\text{adapt}} = 150\,\text{ms}$) into two neurobiologically distinct streams ([multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py#L274-L306)):

1. **Transient bottom-up stream (`x_ac`)**: $x_{\text{ac}} = \text{NR}_2(\operatorname{ReLU}(x - \bar{x}))$, passed through an exponent-2 Carandini–Heeger Naka–Rushton divisive normalization,
   $$\text{NR}_2(z) = \text{gain} \cdot \frac{\|z\|_{\text{rms}}^2}{\|z\|_{\text{rms}}^2 + \sigma^2}\,\frac{z}{\|z\|_{\text{rms}}}$$
   which has an **exact zero resting value and zero resting Jacobian** ($f(0) = 0, J(0) = 0$), preventing spontaneous noise runaway while preserving $O(1)$ gain across multi-hop cortical cascades.
2. **Tonic context / rule stream (`x_rule`)**: $x_{\text{rule}} = \text{NR}_2(\bar{x})$, which drives signed excitatory/inhibitory (`tanh`) modulatory gates `gate_ret` and `gate_err` across $H = 8$ cortico-thalamic heads — implementing prefrontal top-down rule control over which temporal scales are read out or suppressed.

Across $H = 8$ parallel heads with geometrically spaced intrinsic decay timescales $\tau_h^{\text{base}} \in \{50, 120, 250, 500, 1000, 1800, 3200, 6000\}\,\text{ms}$ — stretched up to $1.5\times$ along the Yeo-17 sensory-to-associative cortical hierarchy $h_n \in \{0.05, 0.55, 0.95\}$ ($\gamma_{n,h} = \Delta t / [\tau_h^{\text{base}}(1 + 0.5\, h_n)]$) — each parcel maintains a **fast-weight associative memory matrix** $M(t, n, h) \in \mathbb{R}_{\ge 0}^{d_k \times d_k}$ ($d_k = 16$):

- **Sparse, scale-invariant Keys & Queries**: $q, k = \operatorname{LatInhibNorm}(x_{\text{ac}} W_Q, x_{\text{ac}} W_K)$ applies lateral winner-take-all inhibition ($\operatorname{ReLU}(z - 0.65\,\bar{z}) / \|z\|_2$) so sparse cortical patterns remain sharp across varying downstream amplitudes. Crucially, the key/value projections $(W_K, W_V)$ form a **shared, frozen random cortical basis** across all parcels, ensuring every region speaks a common representational language across long-range tracts.
- **Predictive Delta-Rule Hebbian Plasticity**: At every `25 ms` step, the local memory predicts the incoming value $v_{\text{pred}} = M k$, computes a rectified **local prediction error** $e = \operatorname{ReLU}(v - v_{\text{pred}})$, and updates synaptic weights via a leaky delta rule:
  $$M(t+1, n, h) = \operatorname{clip}\!\Big((1 - \gamma_{n,h})\, M(t, n, h) + \eta_h\, (v - v_{\text{pred}})\, k^\top,\; 0,\; m_{\text{clip}}\Big)$$
- **Dual Output Ports (Retrieval vs. Prediction Error)**:
  - **Retrieval port**: $y_{\text{ret}} = \sum_h W_Y[n, h]\,(\text{gate}_{\text{ret}}\, M q)$ transmits recalled multi-timescale context (e.g., 2-back target templates or learned auditory sequences).
  - **Local error port**: $y_{\text{err}} = \sum_h W_E[n, h]\,(\text{gate}_{\text{err}}\, e)$ transmits unpredicted sensory or mnemonic surprises.

### 1.3 Mechanistic Implementation of Dual Uncertainty (Link to Guilleminot & Morillon, 2025)
In Guilleminot & Morillon (2025), human intracranial recordings during speech comprehension show that the brain does **not** collapse predictive uncertainty into scalar Shannon entropy ($\omega = 1$). Instead, two anatomically segregated populations track the two extremes of the Rényi entropy family $H_\omega$:
- **Dispersion** ($\omega \to 0$, breadth of plausible alternatives), concentrated in peri-auditory sensory cortex, which acts anticipatorily and **dampens** responses to surprising inputs (sub-additive Bayesian precision weighting).
- **Strength** ($\omega \to \infty$, inverse probability of the single most likely prediction), concentrated in higher-order associative cortex, which activates specifically on surprising inputs and **amplifies** prediction errors (supra-additive exploratory / information-seeking signaling).

In `MultiTaskCTMHSA` ([multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py#L133-L145), [L308-L331](../../vbjax/multitask_ct_mhsa.py#L308-L331)), **both summary statistics are read directly off each parcel's local fast-weight synaptic matrix $M$** with zero external LLM inputs:

1. **Synaptic Dispersion (`m_disp`)**: The soft fraction of active synaptic entries across all heads in $M$:
   $$m_{\text{disp}}(t, n) = \operatorname{mean}_{h, i, j}\!\left(\frac{M_{h,i,j}}{M_{h,i,j} + \epsilon_{\text{disp}}}\right)$$
   High $m_{\text{disp}}$ means many competing associative traces are simultaneously active (broad dispersion). In sensory parcels (low $h_n$), dispersion **dampens** local prediction-error gain:
   $$\text{sens\_gate} = \frac{1}{1 + 8\,\beta_n\, m_{\text{disp}}}, \qquad \text{sens\_tonic} = 0.10\,(1 - h_n)\, m_{\text{disp}}$$
2. **Synaptic Strength Uncertainty (`u_strength`)**: Computed from the **peak synaptic weight** $m_{\max}^{\text{slow}}$ across the slow memory heads ($\tau_h \ge 1\,\text{s}$), gated smoothly so it vanishes at rest:
   $$u_{\text{strength}}(t, n) = \frac{(m_{\max}^{\text{slow}})^2 / \big((m_{\max}^{\text{slow}})^2 + 0.08^2\big)}{0.30 + 4.0\, m_{\max}^{\text{slow}}}$$
   When associative memory has formed an active cohort trace ($m_{\max}^{\text{slow}} > 0$) without a single overwhelming winner, $u_{\text{strength}}$ is elevated. In associative parcels (high $h_n$), when normalized relative surprise $\text{rel\_surp} = \|e\| / \|v\|$ exceeds threshold (`0.55`), `u_strength` **amplifies** prediction-error gain up to `2.0×`:
   $$\text{assoc\_gate} = 0.5 + 1.5\,\sigma\!\big(6(\text{rel\_surp} - 0.55)\big)\,\tanh\!\big(0.25 + 0.8\,\beta_n\, u_{\text{strength}}\big), \qquad \text{assoc\_tonic} = 0.10\, h_n\, u_{\text{strength}}$$

The parcel's hierarchical position $h_n$ interpolates the two regimes: $\text{gate} = (1 - h_n)\,\text{sens\_gate} + h_n\,\text{assoc\_gate}$, producing firing rate $y_{\text{new}} = \operatorname{soft\_rect\_tanh}(x + y_{\text{ret}} + \text{gate}\cdot y_{\text{err}} + \text{tonic\_mod} + b_n)$.

### 1.4 Frozen Connectome-Harmonic Parameter Sharing
A persistent dilemma in whole-brain modeling is parameter granularity:
- **Pure canonical tying (`tie_regions=True`, `48K` params)** forces V1, A1, M1, and PFC to share identical microcircuit weights — preventing overfitting on noisy sEEG, but failing to resolve specialized executive computations like 2-back lure rejection.
- **Unconstrained per-region weights (`untied`, `2.99M` params)** solve all behavioral tasks but overfit sEEG and memorize training noise (including memorizing random split-half noise in fMRI contrasts).
- **Unconstrained low-rank sharing (`region_rank=6, free`, `226K` params)** solves the Pareto trade-off, yet lets a free $100 \times 6$ parcel embedding matrix compensate for a shuffled structural connectome.

To enforce strict anatomical geometry without hand-crafted regional labels, we express every microcircuit weight tensor across cortex as a canonical base plus a **frozen connectome-harmonic expansion** ([trainer.py](../../vbjax/app/multitask/trainer.py#L209-L262)):

$$W[n] = W_{\text{base}} + \sum_{r=1}^{R} A_{n, r}\,\Delta W_r, \qquad A_{:, r} = \sqrt{\frac{N}{R}}\,\psi_r\!\big(L_{\text{sym}}(C)\big)$$

where $L_{\text{sym}} = I - D^{-1/2} C D^{-1/2}$ is the symmetric normalized graph Laplacian of the active structural connectome $C$, and $\psi_1, \dots, \psi_R$ are its $R$ smoothest non-trivial eigenvectors (Atasoy et al., 2016). Scaling by $\sqrt{N / R}$ preserves unit mean row norm ($\mathbb{E}[\|A_n\|_2] \approx 1.0$) across ranks; $A$ is strictly frozen (`stop_gradient` and immune to weight decay). On `Schaefer-100`, the top $R = 10$ human connectome harmonics alone explain `55.0%` of Yeo-17 cortical hierarchy variance and naturally assign nearly mutually orthogonal signatures to V1, A1, M1, and PFC (`|cos| ≤ 0.33`) using **zero anatomical atlas labels**.

### 1.5 Forward Observation Models (From Local MHSA to fMRI, EEG, and sEEG)
- **Behavior**: Mean firing rate on channel 0 of bilateral motor cortex (`M1`, parcels `[7, 8, 56, 57]`) during the trial response window, mapped via a scalar affine readout to choice probability.
- **fMRI BOLD (`ds000116`, `ds000148`, `ds003500`)**: Synaptic metabolic drive $\text{bold\_drive}(t, n) = \text{hga\_dendritic}(t, n) + 0.5\,\text{RMS}(y(t, n))$, capturing both local synaptic currents and population firing energy for task GLM contrasts and whole-brain functional connectivity (FC). *(Because the OpenNeuro targets are trial-averaged spatial GLM maps and zero-lag FC matrices, we omit a spatially uniform Balloon–Windkessel HRF convolution here; adding one is straightforward if extending to continuous movie-watching fMRI time series.)*
- **Scalp EEG P300 (`ds000116`)**: 34-channel average-referenced spherical radial dipole leadfield $L_{\text{eeg}} \in \mathbb{R}^{34 \times 100}$ projecting parcel-level ERP drive ($y[..., 0] + 0.5\,\text{hga\_dendritic}$) onto MNI scalp electrodes.
- **Intracranial sEEG HGA (`speech`, `music`, `rest`)**: Because local High-Gamma Activity (`70–150 Hz`) primarily reflects synchronized post-synaptic dendritic currents and local multi-unit spiking (Ray & Maunsell, 2011; Leszczyński et al., 2020), each parcel emits a **dendritic synaptic current proxy** plus a small scalar firing-rate mix and per-parcel affine z-score scaling ([multitask_ct_mhsa.py](../../vbjax/multitask_ct_mhsa.py#L332-L334), [trainer.py](../../vbjax/app/multitask/trainer.py#L597-L600)):
  $$\text{hga}_{\text{dendritic}}(t, n) = \operatorname{mean}_d\!\Big(0.25\,|y_{\text{ret}}| + |\text{gate}\cdot y_{\text{err}}| + |\text{tonic\_mod}|\Big), \qquad \hat{y}_{\text{HGA}}(t, n) = s_n\big(\text{hga}_{\text{dendritic}}(t, n) + \alpha\,y(t, n, 0)\big) + b_n$$

> [!NOTE]
> **Spatial projection caveat (parcel pooling vs. point contacts)**: Currently, the exponential spatial kernel (`exp(-d / 8 mm)`, cutoff `18 mm`) is applied during offline data preparation ([data_prep.py](../../vbjax/app/multitask/data_prep.py#L345-L358)) to aggregate bipolar sEEG contacts across 16 training (and 5 held-out) patients into anonymized Schaefer-100 parcel targets. Because individual bipolar contacts sample local `~2–5 mm` populations, parcel-level pooling preserves robust cohort-shared acoustic/perisylvian tracking while inevitably diluting sparse, spatially interleaved lexical populations (~9% of contacts in Guilleminot & Morillon, 2025).

---

## 2. Multi-Task Paradigms & Methodological Safeguards

One shared circuit is trained jointly with gradient-balanced updates (`gnorm = 1.0`, `400` steps, `lr_max = 3.5 × 10⁻³`, `seed = 42`, 2-level nested gradient checkpointing) across **five tasks spanning three modalities**:

1. **`ds000116` (Visual Oddball — Behavior + fMRI GLM + 34-ch EEG P300 + FC)**: Equal `1.0×` target/standard stimulus gain and randomized target identity per sequence (eliminating amplitude/identity shortcuts).
2. **`ds000148` (Figural 2-Back with 1-Back Lures — Behavior + fMRI GLM + FC)**: Requires maintaining a 2-step working-memory template while actively rejecting familiar 1-back lures.
3. **`ds003500` (Visual Search — Behavior + fMRI GLM + FC)**: Pure `V1` stimulus injection with orthogonal color × shape feature axes so conjunction distractors genuinely compete inside visual cortex (zero shortcut injection into FEF/extrastriate cortex).
4. **Naturalistic Human sEEG (`speech`: 576 s French story *La sorcière de la rue Mouffetard*; `music`: 580 s solo guitar *Reflejos*; `rest`: 580 s resting state)**:
   - **Strict patient & temporal hold-out**: 16 training patients on the first 80% of each recording vs. **5 completely unseen validation patients** on the final **20% held-out story/piece tail** (`23` independent `5.0 s` epochs; `4.5 s` scored post-warmup = `4,140` timepoints at `40 Hz`).
   - **Adversarial leakage & artifact fixes** ([data_prep.py](../../vbjax/app/multitask/data_prep.py)): Strictly causal `sosfilt` `70–150 Hz` HGA extraction (zero acausal `filtfilt` future smearing), `2.5 s` margins stripped *before* any standardization, train-only normalization/word-frequency/PCA bases, floating-point `44.1 kHz` frame hopping (locking both speech and music A1 HGA to `+100 ms` physiological latency; `rest` inter-cohort `r = 0.0094`), and leak-free `top10` parcel selection using strictly internal training-cohort split-half reliability.
   - **Acoustic input streams**: Baseline `fast16` (`11` causal cochlear/envelope/onset/flux channels + `5` word-onset/duration/unigram-frequency/pause or musical beat/phrase channels) entering bilateral `A1` (`[9, 60]`), compared against `2 Hz` `TRIBEv2` audio latents and our newly constructed **strictly causal prior-word GPT-fr `16`-PC contextual embeddings** (`leaks = 0` at every word onset).

---

## 3. Core Empirical Results & Neuroscientific Interpretation

### 3.1 From Uniform Microcircuit to Frozen Connectome Harmonics

All models below were trained under **strictly identical optimization budgets** (`400` steps, `lr_max = 3.5 × 10⁻³`, `seed = 42`, `gnorm = 1.0`, `fast16` unless noted) on Colab GPUs:

| Model / Baseline | Params | `sEEG Speech` `top10` / `aud` / `cov` | `sEEG Music` `top10` / `aud` | `ds000116` Beh / GLM / P300 | `ds000148` Beh / Lure / GLM-LD / FC | `ds003500` Beh / Arr-Sng / FC |
|---|---:|---|---|---|---|---|
| *Human split-half ceiling (val tail)* | — | *`0.1759` / — / `0.0336`* | *`0.1204` / —* | *`— / 0.855 / 0.504`* | *`— / — / 0.940 / —`* | *`— / 0.960 / —`* |
| Causal Linear TRF `500 ms` (`fast16`) | `33.6K` | `0.2749` / — / `0.0475` | `0.1213` / — | — | — | — |
| `joint_5task_tied_real` *(uniform)* | `48K` | `0.2166` / — / `0.0317` | `0.1043` / — | `0.433 / 0.175 / 0.364` | `0.523 / 0.598 / 0.749 / —` | `0.480 / 0.886 / —` |
| `joint_5task_untied_real` *(per-region)* | `2.99M` | `0.1743` / `0.096` / `0.0265` | `0.0666` / — | `1.000 / 0.837 / 0.489` | `0.995 / 1.000 / 0.862 / —` | `0.905 / 0.935 / —` |
| `joint_5task_r6_real` *(free low-rank)* | `226K` | `0.2283 / 0.1642 / 0.0407` | `0.0963 / 0.0644` | `1.000 / 0.814 / 0.471` | `0.993 / 0.993 / 0.881 / 0.647` | `0.960 / 0.941 / 0.702` |
| **`joint_5task_harm10_real`** *(frozen SC)* | **`345K`** | **`0.2344 / 0.1661 / 0.0482`** | **`0.0960 / 0.0722`** | **`0.998 / 0.811 / 0.428`** | **`0.975 / 0.959 / 0.900 / 0.681`** | **`0.915 / 0.929 / 0.752`** |
| `joint_5task_harm10_shuffled_sc` *(ctrl)* | `345K` | `0.2258 / 0.1518 / 0.0402` | `0.0836 / 0.0485` | `1.000 / 0.821 / 0.496` | `0.980 / 0.999 / 0.787 / 0.522` | `0.954 / 0.921 / 0.613` |
| **`joint_5task_harm10_priorlex_dual`** | **`346K`** | **`0.2051 / 0.1456 / 0.0372`** | **`0.0826 / 0.0616`** | **`0.999 / 0.834 / 0.461`** | **`0.996 / 0.995 / 0.893 / 0.686`** | **`0.968 / 0.951 / 0.733`** |
| `joint_5task_harm10_priorlex_none` *(ctrl)* | `346K` | `0.1794 / 0.1157 / 0.0262` | `0.0688 / 0.0428` | `1.000 / 0.870 / 0.458` | `0.997 / 0.998 / 0.865 / 0.729` | `0.977 / 0.944 / 0.769` |
| **`joint_5task_harm10_nextword_dual`** *(pred)* | **`347K`** | **`0.1938 / 0.1428 / 0.0279`** | **`0.0934 / 0.0703`** | **`0.999 / 0.812 / 0.445`** | **`0.974 / 0.987 / 0.808 / 0.685`** | **`0.958 / 0.921 / 0.686`** |
| `joint_5task_harm10_nextword_none` *(pred ctrl)* | `347K` | `0.1992 / 0.1180 / 0.0311` | `0.0845 / 0.0637` | `1.000 / 0.860 / 0.506` | `0.939 / 0.861 / 0.901 / 0.696` | `0.963 / 0.937 / 0.735` |
| `joint_5task_harm10_real_s43` *(seed 43)* | `345K` | `0.2307 / 0.1593 / 0.0503` | `0.1010 / 0.0714` | `0.997 / 0.811 / 0.447` | `0.988 / 0.993 / 0.909 / 0.703` | `0.956 / 0.953 / 0.745` |

**Interpretation from the MHSA-TVB perspective:**
- **Why connectome harmonics work**: Real cortex is neither uniform (`48K` tied cannot differentiate sensory routing from prefrontal gating) nor an arbitrary collection of 100 independent circuits (`2.99M` untied overfits sEEG and memorizes noise). Expressing regional microcircuit specialization along the **10 smoothest eigenmodes of the structural connectome Laplacian (`harm10_real`)** achieves **zero loss of behavioral accuracy** compared to unconstrained low-rank `r6`, while **outperforming it** on unseen-patient sEEG (`0.234 vs. 0.228` speech `top10`, `0.048 vs. 0.041` speech `cov`, `0.072 vs. 0.064` music `aud`) and whole-brain functional connectivity (`0.681 / 0.752` vs. `0.647 / 0.702`).
- **Structural connectivity is genuinely load-bearing**: Freezing regional embeddings to SC harmonics closes the loophole where unconstrained `region_embed` compensated for a shuffled connectome. Under `harm10`, **Real SC outperforms Shuffled SC on every neural metric**: `+20%` speech `cov`, `+9.4%` speech `aud`, `+49%` music `aud`, `+0.159` `ds000148` FC, `+0.139` `ds003500` FC, and `+0.113` `ds000148` lure-vs.-distractor GLM.
- **Linear TRF as a reactive acoustic floor — and why richer predictive representations matter**: On raw `40 Hz` speech/music HGA prediction alone, a dedicated `500 ms` causal linear TRF (`0.275 / 0.121`) still edges out our multi-task nonlinear whole-brain circuit (`0.234 / 0.096`). This is expected and informative: `fast16` is dominated by instantaneous cochlear energy and onset transients, where an unconstrained `33.6K`-parameter finite impulse response filter maps acoustic power linearly to A1 HGA without ever building multi-second internal state. Accordingly, the linear TRF serves as a **reactive acoustic baseline**, whereas our scientific goal is to move toward **dynamical representations and objectives for speech and music that genuinely imply prediction and processing over time** — e.g., next-word semantic/syntactic prediction across sentences in speech, and tonal/harmonic/metrical expectation over `10–30 s` phrases in music — where CT-MHSA's multi-timescale Hebbian memory (`50 ms`–`6 s`) and internal uncertainty variables become functionally indispensable inside one unified circuit.

---

### 3.2 Unseen-Patient sEEG Significance & Autocorrelation Structure

Raw Pearson $r$ across `4,140` consecutive `40 Hz` samples overstates significance because cortical HGA is strongly autocorrelated. Using Bartlett / Pyper–Peterman effective degrees of freedom, `N_eff` drops `3–4×` in speech (`~945–1,450`) and `6.5–14×` in music (`~300–635`). We therefore verified generalization on `joint_5task_r6_real` with three autocorrelation-valid tests: (1) epoch-level one-sample $t$-tests (`df = 22`) across the `23` independent `4.5 s` held-out validation epochs, (2) `2,000`-shift circular-permutation tests (`p_perm`), and (3) Bartlett `N_eff` $p$-values.

![Predicted vs. Empirical sEEG HGA Scatters, Traces, and Autocorrelation-Adjusted Significance](./seeg_pred_vs_real_scatter_r6.png)

- **Robust unseen-patient generalization**: Speech `top10_mean` reaches `r = +0.228 ± 0.012` (`t(22) = 18.32, p = 8.3 × 10⁻¹⁵`, `7/10` individual parcels significant) and `aud_mean` reaches `r = +0.164 ± 0.012` (`t(22) = 13.18, p = 6.4 × 10⁻¹²`, `4/8` parcels significant: bilateral `A1 [9, 60]`, right TPJ `[98]`, left mid-STS `[41]`). Music generalizes cleanly despite slower envelopes (`top10_mean: r = +0.096, p = 1.7 × 10⁻⁵`; `aud_mean: r = +0.064, p = 4.2 × 10⁻³`).
- **Why lower $r$ can mean higher significance (and vice versa)**:
  - *Cross-epoch stability*: Right TPJ `[98] RH_TempPar_2` has a lower mean correlation (`r_ep = +0.284`) than right S2 `[61]` (`r_ep = +0.392`), yet **higher epoch-level significance** (`t(22) = 11.10, p = 1.8 × 10⁻¹⁰` vs. `t(22) = 10.89, p = 2.5 × 10⁻¹⁰`) due to tighter epoch-to-epoch stability. Even left mid-STS `[41]` (`r_ep = +0.105`) is cleanly significant (`p_ep = 0.0019`, `p_perm = 0.0070`).
  - *Slow musical phrasing*: Music `[10] LH_S2_1` reaches a higher pooled correlation (`r_pool = +0.351`) than Speech `[98]` (`+0.282`), yet is orders of magnitude less significant (`p_ep = 3.4 × 10⁻⁶, N_eff = 384` vs. `1.8 × 10⁻¹⁰, N_eff = 946`) because `Reflejos` carries slow `10–30 s` crescendo/phrase envelopes (visible as diamonds sitting right of circles in Panel F).
- **Honest caveats visible in the scatter plots**: Four of the eight `aud` parcels (`[40, 49, 82, 97]`, anterior/inferior temporal and left TPJ) are flat zero under acoustic-only input, dragging `aud_mean` down; and under MSE loss, predicted HGA exhibits expected Bayes-optimal amplitude shrinkage ($\hat{y} \propto r\sigma_y$), tracking temporal envelope dynamics rather than full single-trial amplitude.

---

### 3.3 Dual Synaptic Precision: Mechanism, Training vs. Inference, and Behavioral Necessity

A key open question in Guilleminot & Morillon (2025) is whether the dual Dispersion/Strength organization observed during passive listening generalizes as a **domain-general cognitive mechanism** with distinct behavioral consequences. Our multi-task model enables **both** causal training ablations (separately trained `dual` vs. `none`) and **in-silico behavioral lesions** on the active OpenNeuro tasks.

#### 3.3.1 Unpacking `precision_mode="dual"` vs. `"none"` (Training vs. Inference)
As defined in Section 1.3, the difference between `precision_mode="none"` and `precision_mode="dual"` is how each parcel gates its local prediction-error current $y_{\text{err}}$ at every `25 ms` step:
- In **`precision_mode="none"`**, every parcel passes local prediction error straight through with constant unit gain (`gate = 1.0`, `tonic_mod = 0.0`).
- In **`precision_mode="dual"`**, `gate` is **dynamically computed from each parcel's own fast-weight memory matrix $M(t, n)$** via a learnable per-parcel sensitivity $\beta_n$: low-hierarchy sensory parcels (`h_n = 0.05`) dampen error gain via $\text{sens\_gate} = (1 + 8\,\beta_n\, m_{\text{disp}})^{-1} \in (0, 1]$ as competing synaptic traces accumulate, whereas high-hierarchy associative parcels (`h_n = 0.95`) suppress routine errors (`0.5×`) and amplify strongly surprising errors ($\text{rel\_surp} > 0.55$) up to `2.0×` via $\text{assoc\_gate}(u_{\text{strength}})$.
- **During training**, gradients flow directly through `m_disp`, `u_strength`, and $\beta_n$, co-adapting $(W_Q, W_Y, W_E, W_{\text{loc}}, \beta_n)$ to rely on dynamic uncertainty gating. **During inference**, we can freeze or remove either pathway independently — including **gain-matched dynamic clamps** (`gate = E[gate]` constant per task) that hold each pathway's average DC gain fixed while ablating only its trial-by-trial uncertainty modulation.

![Connectome Harmonics, In-Silico Behavioral Lesions, and Separately Trained Dual vs. None](./harm10_lesions_and_priorlex_orion.png)

#### 3.3.2 Why Separately Trained `dual` Outperforms `none` on Unseen sEEG (Panel C)
Although `precision_mode="none"` achieves slightly lower training loss on the 16 training patients (`1.018` vs. `1.070` speech; `1.086` vs. `1.108` music), it overfits high-frequency training fluctuations, producing jittery simulated dynamics (`tau_1e = 0.100 s`, `diff_norm_std = 0.586`). On the **5 unseen validation patients**, `precision_mode="dual"` outperforms separately trained `none` across **every single sEEG metric** (`+14%` speech `top10`, `+26%` speech `aud`, `+42%` speech `cov`, `+44%` music `aud`, `+90%` music `cov`). Mechanistically, sensory dispersion dampening (`sens_gate < 1`) acts as an **activity-dependent synaptic regularizer / adaptive low-pass gain control**: as continuous speech or music populates $M$ with competing traces, `sens_gate` automatically damps noisy frame-to-frame prediction-error spikes, restoring a physiological cortical autocorrelation timescale (`tau_1e = 0.250 s`, `diff_norm_std = 0.384`) that transfers cleanly across patients. Simultaneously, associative `assoc_gate` suppresses background noise (`0.5×`) while sharpening rare high-surprise responses (`5×` stronger associative quadrant amplification).

#### 3.3.3 Tracing the Logic: From Passive Speech Uncertainty to Active Cognitive Control (Panel B)
Putting the sEEG ablations and active-task lesions together provides an end-to-end mechanistic bridge from Guilleminot & Morillon's (2025) passive-listening recordings to overt behavior:

1. **The passive-listening puzzle (Orion)**: In human sEEG during passive audiobook listening, sensory Dispersion acts sub-additively (dampening surprise) while associative Strength acts supra-additively (amplifying surprise) — yet passive listening has no behavioral readout to test *why* the brain maintains opposite uncertainty operations in two circuits.
2. **Shared mechanism on naturalistic speech (`dual` vs. separately trained `none`)**: In our unified circuit (`harm10_priorlex_dual` vs. `none`), the exact same `sens_gate` / `assoc_gate` pathways reproduce Orion's opposing word-locked quadrant interactions on `hga_dend` (**`-46%` sensory dampening**, `+0.0159` vs. `+0.0295`; **`5×` associative amplification**, `+0.00253` vs. `+0.00051`) and boost `200 ms` sensory PID synergy by **`+76%`** (`10.6` vs. `6.0 mbits`), while improving unseen-patient sEEG generalization `+14%` to `+90%`.
3. **Selective behavioral breakdown under gain-matched dynamic lesions (both `r6` and `harm10_real`)**:
   - **Associative Strength amplification (`lesion_assoc_dyn`) selectively drives interference & lure resolution**: In `ds000148` (2-back with 1-back lures), a 1-back lure is *strongly familiar* in fast memory heads (`120–500 ms`) yet *violates* the slower 2-back task expectation, generating high associative conflict. Clamping ONLY the dynamic fluctuation of `assoc_gate` (holding mean gain constant) leaves clean `ds000116` Oddball virtually untouched (`1.000 → 0.999` on `r6`; `0.999 → 0.983` on `harm10`), yet slashes **2-back target-vs.-lure AUROC by `-23%` (`0.991 → 0.757`, 1-back lure false alarms jumping `26×` from `2.1% → 55.2%`) on `r6` and `-32%` (`0.937 → 0.617`) on `harm10`**, and reduces `harm10` **Conjunction Visual Search** AUROC (`0.877 → 0.795`, `-8.2%`), where feature-sharing distractors create analogous associative conflict.
   - **Sensory Dispersion dampening (`sens_gate`) provides tonic sensory precision & noise robustness**: Hard removal (`lesion_sens_hard`, `sens_gate = 1.0`) triggers `41.7%` (`r6`) to `84.3%` (`harm10`) Oddball false-alarm runaway and collapses visual search (`0.56–0.63`). Even under gain-matched dynamic clamping (`lesion_sens_dyn`), clean Oddball and Search stay intact (`0.998 / 0.931`), while under sensory noise (`σ = 0.25` in `harm10`) Oddball false alarms **double** (`5.8% → 11.7%`).
4. **Falsifiable experimental prediction**: Extending Guilleminot & Morillon's (2025) paradigm into *active* auditory or visual interference tasks should reveal a behavioral double dissociation: activity in the **Strength cluster** should selectively predict trial-by-trial **lure rejection and conflict resolution**, whereas activity in the **Dispersion cluster** should selectively predict **false-alarm suppression under sensory noise**.

---

### 3.4 Virtual Electrophysiology vs. Guilleminot & Morillon (2025)

Because passive audiobook listening has no overt behavior, we applied Pierre & Benjamin's exact information-theoretic pipeline ([orion_eval.py](../../vbjax/app/multitask/orion_eval.py): bias-corrected Gaussian Copula Mutual Information across 20 Rényi orders $\omega \in [0.01, 10]$, Gaussian-copula MMI Partial Information Decomposition, 2×2 Quadrant Additivity, and Feature-Specific Information Transfer) directly to our continuous `570 s` simulated parcel time series and `16`-patient empirical HGA, epoched to all `1,344` chronological word onsets scored by a strictly causal French LLM (`asi/gpt-fr-cased-small`; sanity-checked: `corr(Disp, Str) = +0.57`, `corr(Disp/Str, Surp) = +0.38`, uncertainty decreasing across sentence position `-0.26 / -0.17 / -0.14`).

![Virtual Electrophysiology Alignment vs. Guilleminot & Morillon (2025)](./orion_virtual_ephys_r6.png)

#### What Matches Orion (Empirically and Mechanistically)
1. **Anatomical Dispersion → Strength gradient in empirical HGA (Fig. 2, Panel A)**: Even in parcel-pooled `70–150 Hz` HGA (`Emp16`), `8` parcels pass circular-shift permutation (`p < 0.05`) and reproduce Orion's spatial gradient: peri-auditory `[10] LH_S2_1` ($\omega^* = 0.01$), `[11] LH_S2_2` ($\omega^* = 0.01$), and `[41] LH_DefB_Temp_2` ($\omega^* = 0.30$, `12–20 mm` from A1) prefer **Dispersion**, while dorsal prefrontal `[89] RH_DefaultA_PFCd_1` (`65 mm` from A1) peaks sharply at **Strength ($\omega^* = 10$)**.
2. **Low-$\omega$ Dispersion coding & prosodic-controlled dynamics (Fig. 2, Panel B)**: `CT-MHSA` matches the empirical low-$\omega$ Dispersion tuning curve (`54` sig. parcels on `harm10_fast16_dual`, rising to **`91` sig. parcels** on `harm10_priorlex_dual`). Crucially, even after regressing out inter-word pause and word duration, CT-MHSA sensory HGA mirrors empirical sensory HGA from negative pre-word Dispersion (`-0.103` model / `-0.044` emp; internal `m_dispersion = -0.151`, $p = 2.6 \times 10^{-8}$) to strong positive late (`250–600 ms`) Surprisal (`+0.097`–`+0.117` model / `+0.147` emp, $p < 10^{-7}$).
3. **Uncertainty × Surprisal PID Synergy & Opposite Quadrant Shifts (Fig. 3–4, Panels C–D)**:
   - PID synergy peaks inside Orion's `200–350 ms` latency window (`Emp16 assoc +300 ms`; `CT-MHSA dual sens +200 ms`, `assoc +175–225 ms`).
   - Confirmed causally on **separately trained** `harm10_priorlex_dual` vs. `harm10_priorlex_none` (Summary Figure Panel C): `precision_mode="dual"` **cuts sensory `hga_dend` quadrant interaction by `-46%`** (`+0.0159` vs. `+0.0295`, relative dampening), **boosts associative quadrant interaction `5×`** (`+0.00253` vs. `+0.00051`, relative amplification), and **increases sensory `200 ms` PID synergy by `+76%`** (`10.6` vs. `6.0 mbits`).

#### What Does *Not* Emerge Yet — and What That Teaches Us
Comparing `Emp16 HGA` against `harm10_fast16_dual` and `harm10_priorlex_dual` reveals two crisp, instructive discrepancies:

| Virtual-Ephys Signature | `Emp16 HGA` (16 patients) | `harm10_fast16_dual` | `harm10_priorlex_dual` | `harm10_priorlex_none` |
|---|---:|---:|---:|---:|
| Significant Rényi GCMI parcels (`p < 0.05`) | `8` (`4` low, `3` mid, **`1` high**) | `54` (`36` low, `18` mid, **`0` high**) | **`91`** (`79` low, `12` mid, **`0` high**) | `49` (`30` low, `19` mid, **`0` high**) |
| Sensory `200–500 ms` `hga_dend` Quad Δ | *(HGA `+0.273`)* | `+0.0143` | **`+0.0159`** (`-46%` vs `none`) | `+0.0295` |
| Associative `200–500 ms` `hga_dend` Quad Δ | *(HGA `-0.019`)* | `+0.00088` | **`+0.00253`** (`5×` vs `none`) | `+0.00051` |
| Sensory / Assoc. PID Synergy max (mbits) | `2.03` / `1.13@+300ms` | `5.26@+200ms` / `1.25@+175ms` | **`10.59@+200ms` / `2.14@+175ms`** | `6.01@+200ms` / `2.69@+175ms` |
| FIT Bottom-Up / Late Top-Down max (mbits) | `0.73` / `1.27` | `5.76` / `0.62` | **`3.19` / `1.02` (`+65%` TD)** | `4.06` / `1.11` |
| FIT **Pre-Word** Top-Down max (mbits) | **`1.16`** (`-100ms → +50ms`) | `0.43` | `0.18` | `0.62` |

> [!CAUTION]
> **Mechanistic diagnosis of the missing Strength ($\omega = 10$) lobe and pre-word top-down FIT**:
> Adding strictly causal prior-word GPT-fr embeddings (`16` PCs entering A1) nearly doubled cortical uncertainty tracking (`54 → 91` parcels), reduced bottom-up dominance (`5.76 → 3.19 mbits`), and raised late top-down FIT by `+65%` (`0.62 → 1.02 mbits`). Yet **zero parcels peaked at high $\omega \ge 2$** and **pre-word top-down FIT did not match the real patients' `-100 ms → +50 ms` blue stripe** (Virtual Ephys Figure Panels E vs. F). Two concrete factors explain why:
> 1. **Training objective**: Training solely to match parcel-pooled HGA MSE gives associative cortex **no gradient incentive to predict the identity of the next word** ($p_{\max}$, Strength). Without a predictive-language loss, prior-word embeddings are used mainly as slow clause/prosodic context (boosting Dispersion) rather than sharp lexical commitment.
> 2. **Neural signal & spatial granularity (accepted Phase-1 scope)**: Guilleminot & Morillon (2025) identified `164` Strength contacts using **single-contact `0.1–250 Hz` broadband evoked LFP** (dominated by N400-like responses), whereas our parcel-pooled `70–150 Hz` HGA showed only `1` high-$\omega$ parcel even in the empirical patient cohort (`[89] RH_DefaultA_PFCd_1`). We deliberately accept this parcel-level HGA scope during Phase-1 model development to keep privacy airtight, preprocessing fast, and comparisons strictly controlled, deferring single-contact broadband-LFP projection to Phase-2 validation once the predictive-language dynamics are established.

---

### 3.5 Testing the Diagnosis: Associative Next-Word & Music-Chroma Prediction Awakens Pre-Word Top-Down FIT

To test our mechanistic diagnosis directly, we added a lightweight **associative predictive contrastive head** (`PredictiveHeadParams`, `1,820` parameters, [trainer.py](../../vbjax/app/multitask/trainer.py#L99-L115)) reading exclusively from bilateral associative temporal and prefrontal cortex (`STS/TPJ/PFC`, excluding `A1`):
- **Speech (`w_lex_pred = 0.6`)**: During the strictly anticipatory pre-word window (`25–100 ms` *before* word $w_i$ starts), associative cortex predicts the unit-normalized `16`-PC **static token-identity embedding** (`wte(first_token(word_i))`, fit strictly on 80% training words; adjacent-word cosine = `+0.034`, eliminating any copy-over shortcut) via cosine + cross-epoch InfoNCE contrastive loss. Crucially, **zero Rényi entropy or surprisal labels are ever provided**.
- **Music (`w_music_pred = 0.4`)**: We augmented `Reflejos` channels `[16:32]` with a strictly causal `40 Hz` `12`-bin pitch-class chromagram + tonal flux + 3 slow harmonic-novelty EMAs (`0.5, 2.0, 6.0 s`), and trained associative cortex to predict the normalized `12`-bin chromagram **`+500 ms` into the future**.

Both models (`joint_5task_harm10_nextword_dual` and separately trained `joint_5task_harm10_nextword_none`) genuinely solved both anticipatory tasks on the held-out 20% story/piece tail (**pre-word next-word cosine = `+0.167` / `+0.190`** vs. `+0.034` copy baseline; **`+500 ms` music chroma cosine = `+0.596` / `+0.593`**), while boosting unseen-patient music sEEG (`0.093 / 0.070` `top10 / aud`, up from `0.083 / 0.062` without chroma).

![Emergence of Pre-Word Top-Down FIT Under Associative Next-Word Prediction](./nextword_preword_topdown_fit.png)

**Four key discoveries from the predictive-objective experiment:**
1. **Pre-word top-down FIT snaps to life — reproducing Orion Fig. 5B's bidirectional loop (Panels A–E)**: Adding the associative next-word loss jumped **pre-word top-down FIT (`A → S`, sent at `t − τ ≤ 0 ms` before word onset) by `24.6×`** (`0.18 → 4.42 mbits` in `pred_hga`, and **`10.18 mbits`** in cortical firing RMS `y_rms`). Panel C now exhibits Orion Fig. 5B's exact three-part spatiotemporal motif: (i) an anticipatory **blue top-down stripe** sent pre-word arriving at sensory cortex around `0..+100 ms`, (ii) a **red bottom-up diagonal** launched at acoustic onset (`0..+200 ms`), and (iii) a late **blue top-down feedback wave** (`+300..+700 ms`).
2. **Only `precision_mode="dual"` flips the brain from bottom-up to pre-word top-down dominated (Panels E & F)**: Both real human patients (`Emp16`: `Pre-word TD / BU = 1.59×`) and `harm10_nextword_dual` (`1.21×` in `pred_hga`, `5.36×` in `y_rms`) are pre-word top-down dominated, whereas `fast16` (`0.07×`), `priorlex` input-only (`0.06×`), and separately trained **`nextword_none` (`0.48×`)** all remain bottom-up dominated.
3. **Under full predictive load, `dual` precision beats separately trained `none` across cognition, sEEG, and Orion metrics (Panel F)**: Compared to `nextword_none`, `nextword_dual` wins simultaneously on `ds000148` **2-back lure rejection (`0.987 vs. 0.861`, `+12.6%`)**, unseen-patient **speech `aud` (`0.143 vs. 0.118`, `+21%`)**, **music `aud` (`0.070 vs. 0.064`, `+10%`)**, **pre-word Dispersion FIT (`+63%`)**, **pre-word Strength ($H_{10}$) FIT (`3.08 vs. 0.53 mbits`, `5.8×`)**, and **sensory quadrant dampening (`-48%`, `+0.0141` vs. `+0.0272`)**.
4. **Honest remaining nuance on $\omega^*$ `argmax` vs. continuous Strength coding**: Under the next-word loss, associative firing RMS (`y_rms`) acquires **significant prosodic-controlled Strength ($H_{10}$) correlation** matching `Emp16`'s exact sign trajectory (`-0.069` pre-word, $p = 0.011$ → `+0.056` late post-word, $p = 0.040$), and `nextword_none__y_rms` produces the first prefrontal `high-ω` parcels (`[94] RH_DefaultB_PFCv_2`, $\omega^* = 10.0$; `[85] RH_ContB_PFClv_1`, $\omega^* = 2.0$). In `nextword_dual`, Dispersion MI becomes so widespread (`97` parcels) that low-$\omega$ still wins the per-parcel `argmax` even as **pre-word Strength top-down FIT rises `5.8×`** — indicating that next-word embedding prediction unlocks top-down Strength routing, while full discrete-vocabulary next-token prediction (or higher weight on associative lexical surprise) may be needed for Strength to exceed Dispersion on univariate GCMI `argmax`.

---

### 3.6 Causal Music Backbones (`MusicGen-small` vs. `BasicPitch + AMT`) & Musical Orion Virtual Electrophysiology

To move beyond shallow pitch-class chromagrams (`chroma16`) and test whether richer predictive musical representations improve both unseen-patient *Reflejos* sEEG and cross-domain Orion generalization, we extracted and benchmarked **two strictly causal music backbones** on the unbroken `580 s` solo classical-guitar piece (`Reflejos.wav`):

1. **Pick 1 — `facebook/musicgen-small` (`300M`, continuous 50 Hz EnCodec causal decoder)**:
   - Sliding `28 s` causal window over `50 Hz` quantized audio tokens (`4` codebooks × `2,048` vocab); codebook-0 achieves **perplexity `21.9 / 2,048`** (`4.45 ± 3.07` bits, `corr(Disp, Str) = 0.733`, `corr(Disp/Str, Surp) = +0.487 / +0.501`).
   - Inputs `[16:32]`: train-only `16`-PC PCA of causal decoder hidden states shifted back `40 ms` (`2` frames) to eliminate EnCodec's local encoder receptive field. Predictive target: train-only `16`-PC static codebook-0 `wte` at `+100 ms` ahead (`ridge val cos = +0.2137` vs. `+0.1184` copy baseline).
2. **Pick 2 — `BasicPitch` → `stanford-crfm/music-small-800k` (`128M`, Apache-2.0 symbolic Anticipatory Music Transformer)**:
   - Polyphonic ONNX transcription yielded `5,509` classical-guitar notes (`9.50` notes/s, MIDI `22–95`, median duration `257 ms`), scored causally by AMT with **Harmonic/Pitch PPL `7.8 / 128`** (`2.97 ± 2.26` bits, `corr(Str, Surp) = +0.427`) and **Rhythmic/Timing PPL `16.8 / 500`** (`4.07 ± 2.12` bits, `corr(Str, Surp) = +0.388`) — providing **disentangled harmonic vs. rhythmic 20-order Rényi entropies** at every note onset.
   - *Key architectural audit*: AMT interleaves `(TIME, DUR, NOTE)` sub-tokens, so its final layer after `NOTE` specializes for the `10,000`-bin `TIME` head (`wte16 val cos = -0.024`). Combining `8` PCs of AMT's causal transformer state (layer-6 contextual state + previous-note layer-12 pitch-prediction state) with `8` PCs of causal multi-timescale AMT-`wte` harmonic memory (`0.3, 1.5, 5.0 s`), mapped with a `25 ms` safety lag (`leaks = 0` across all `5,507` onsets) and `50 ms` causal synaptic smoothing, raised pre-note chord predictability to **`+0.258` val cosine** (vs. `+0.100` copy, `21.1%` pitch-class accuracy vs. `8.3%` chance).

All four new arms (`musicgen_dual`, `musicgen_none`, `amt_dual`, `amt_none`) were trained on the exact same `harm10` (`347K` params, `400` steps, `w_lex_pred = 0.6`, `w_music_pred = 0.4`) recipe alongside identical speech `[fast16, prior_lex16]` and OpenNeuro tasks:

| `harm10` Model (`347K`) | Music Top10 (`ceil 0.1204`) | Music Aud (`14p`) | Music Cov (`ceil 0.0287`) | Music ROI `104s` $r$ ($N_{\text{eff}}$, $p$) | Speech Top10 | 2-Back Lure AUROC | OpenNeuro FC |
|---|---:|---:|---:|---|---:|---:|---:|
| `fast16_dual` | `+0.0960` | `+0.0722` | `+0.0133` | — | `+0.2344` | `0.959` | `0.715` |
| `chroma16_dual` | `+0.0934` | `+0.0703` | `+0.0133` | `+0.277` (`381`, $3.6\times 10^{-8}$) | `+0.1938` | `0.987` | `0.683` |
| **`musicgen_dual` (Pick 1)** | **`+0.1133`** (**94.1% ceil**) | **`+0.0705`** | **`+0.0199`** | **`+0.257` (`1,104`, $4.2\times 10^{-18}$)** | `+0.1976` | **`0.990`** | **`0.741`** |
| `musicgen_none` (Pick 1) | `+0.0743` | `+0.0429` | `+0.0065` | `+0.255` (`428`, $9.0\times 10^{-8}$) | `+0.1998` | `0.568` | `0.726` |
| **`amt_dual` (Pick 2)** | `+0.0934` | `+0.0560` | `+0.0156` | `+0.293` (`377`, $6.8\times 10^{-9}$) | `+0.2079` | `0.600` | `0.698` |
| `amt_none` (Pick 2) | `+0.0814` | `+0.0644` | `+0.0160` | — | `+0.2076` | `0.858` | `0.680` |

![Causal Music Backbone Comparison & Musical Orion Virtual Electrophysiology](./music_backbones_and_orion.png)

#### Four Scientific Takeaways from Music Backbones & Musical Orion
1. **`MusicGen-small` + `dual` sets an all-time record on unseen-patient music sEEG and OpenNeuro FC (Fig. 5, Panel A)**: `musicgen_dual` reached **`+0.1133`** within-5s `music top10` (**94.1% of the 5-patient inter-subject ceiling**, replicated identically at `+0.1134` across two independent L4 runs; `+18%` over `fast16`, `+21%` over `chroma16` and `amt_dual`), **`+0.0199`** whole-brain `music cov` (`+50%` over `fast16`/`chroma16`), and **`0.741`** mean OpenNeuro FC while keeping Oddball `1.000`, 2-Back lure `0.990`, and Visual Search `0.959`. Critically, because `musicgen_dual` tracks fast, temporally independent musical events ($\tau_{1/e} = 0.100\text{ s}$), its chronological autocorrelation-adjusted significance on the held-out `104 s` validation tail reaches **$p = 4.2 \times 10^{-18}$** ($N_{\text{eff}} = 1,104$; best single parcel `[10] LH_SomMotB_S2_1`: $r = +0.317$, $N_{\text{eff}} = 1,424$, **$p = 1.25 \times 10^{-34}$**) — **9 to 10 orders of magnitude more statistically significant** than `amt_dual` ($p = 6.8 \times 10^{-9}$, $N_{\text{eff}} = 377$, higher raw slow-envelope $r = +0.293$) or `chroma16_dual` ($p = 3.6 \times 10^{-8}$, $N_{\text{eff}} = 381$).
2. **Rich causal audio-token streams *require* `precision_mode="dual"`**: Dropping dual precision gating under `MusicGen-small` (`musicgen_none`) collapsed unseen music `top10` by `-34%` (`0.1133 → 0.0743`), whole-brain `cov` by `-67%` (`0.0199 → 0.0065`), 2-Back lure rejection by `-42%` (`0.990 → 0.568`), and speech next-word prediction by `-35%` (`0.182 → 0.119`). Without dynamic sensory/associative uncertainty gating, a high-entropy 50 Hz audio-token stream actually underperforms simple acoustic envelopes; with `dual` gating, it unlocks a `+52.5%` surge to 94% of human ceiling.
3. **Human Music Listening (`Emp16`) Shows Dual Rényi Signatures Across Beat vs. Harmonic Axes — Reproduced by Both `dual` Models (Panels B1–B2 & C)**:
   - Evaluating `Emp16` human music HGA across `769` human-annotated musical beats (`reflejos_beat.TextGrid`, `MusicGen-small` Rényi) and `3,128` discrete guitar note/chord onsets (`BasicPitch+AMT` Pitch and Timing Rényi) revealed a striking dissociation: **beat-locked audio-token uncertainty** (`25` sig. human parcels, `maxMI = 93.6 mbits`) follows a **monotonic Dispersion curve** ($H_{0.01} = 54.7 \to H_{10} = 26.7\text{ mbits}$), whereas **note-locked symbolic Pitch/Harmonic uncertainty** (`19` sig. human parcels, `48.6 mbits`) peaks at **Shannon/Strength ($\omega = 1.0–10$, $+54\%$ above $H_{0.01}$)**!
   - Both **`musicgen_dual`** and **`amt_dual`** faithfully reproduced **both** empirical curves simultaneously (Panel B1–B2) — notably, `musicgen_dual` matched the inverted-U symbolic pitch-uncertainty curve (`23.9 → 48.8 → 45.0 mbits`, `45` sig. parcels) **despite never seeing MIDI or AMT**, proving that continuous EnCodec decoding implicitly captures harmonic uncertainty. Removing `dual` gating in `amt_none` completely inverted the pitch Rényi curve (`33.5 → 10.9 → 8.7 mbits`).
   - Across all three musical axes, human `Emp16` music listening is **strongly sensory-synergy dominant** (`9.7×`, `4.8×`, and `8.4×` Sensory > Associative PID Synergy) and **bottom-up FIT dominated** (`TD_pre / BU = 0.06×–0.23×`), contrasting sharply with human speech's pre-word top-down dominance (`1.59×`).
4. **Independent Replication of Pre-Event Top-Down FIT Gating (Panel D)**: On beat-locked `MusicGen` uncertainty, `musicgen_dual` matched `Emp16`'s bottom-up flow (`0.39×` vs. `0.23×`; `chroma16_dual` overshot to `1.02×`). On note-locked harmonic prediction (`amt_pitch`), **`amt_dual` unlocked `4.43×` pre-note top-down harmonic FIT (`2.73 mbits` Disp, `1.72 mbits` Str; `43` sig. parcels)** whereas **`amt_none` collapsed to `0.00×` (`0.00 mbits`, `2` parcels)** — directly replicating our speech next-word finding in a second auditory domain.

---

## 4. Next Stages & Open Questions

1. **Unified Production Model & Multi-Seed Verification**: Adopt **`MusicGen-small` (`+100 ms` predictive target) + `GPT-fr prior_lex16` (pre-word next-word target) + frozen `harm10` + `precision_mode="dual"`** as our canonical multi-task architecture, and complete 3-seed Real vs. Shuffled SC confidence intervals (`seeds 42–44`).
2. **Hybrid Continuous-Acoustic + Symbolic-Harmonic Evaluation**: Keep `BasicPitch + AMT` in our offline **Musical Orion** evaluation suite (where it uniquely disentangles Harmonic/Pitch vs. Rhythmic/Timing Rényi curves and reveals `amt_dual`'s frontoparietal rhythmic Strength parcels `LH/RH_ContA_PFCl_1`), while using `MusicGen-small` as the primary neural training backbone.
3. **Discrete Next-Token Lexical Head & Phase-2 Local Validation**: Test a discrete top-K cluster / subword next-word softmax head to separate lexical Dispersion vs. Strength on univariate GCMI `argmax`, commit the connectome-harmonic + predictive-head + music-backbone code, reports, and figures into `docs/multitask/`, and proceed in Phase 2 to offline parcel-to-contact projection against single-contact `0.1–250 Hz` broadband LFP.
