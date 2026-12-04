# Whole-Brain Cortico-Thalamic Multi-Head Self-Attention (CT-MHSA): Complete Architecture & TVB Implementation Specification

- **Date**: 2026-12-01
- **Reference implementation (`vbjax`)**: `vbjax/ct_mhsa.py`, `vbjax/app/visual_search/{model.py,data.py,train.py,experiments.py}`, `vbjax/coupling.py`
- **Theoretical reference**: Babu, Granier, Proix, Woodman, Jirsa, Balvočius, Saudargienė, & Senn (2026), *"Cortico-subcortical multi-head self-attention as a substrate for cognitive performance"*, bioRxiv `2026.08.06.743205`.
- **Target audience**: An agent planning and implementing the whole-brain CT-MHSA model, delayed coupling, variational connectome, and closed-loop sensorimotor / BOLD extensions in regular The Virtual Brain (`tvb-library` / `tvb.simulator`).

---

## 1. Executive Scope & Biological Separation of Concerns

This specification integrates three distinct layers:

1. **Cortical Microcircuit (2026 Paper Core — `vbjax/ct_mhsa.py`)**:
   - Each cortical node $n \in \{0, \dots, N-1\}$ hosts $H$ coupled cortical heads (enabling multi-area or multi-population projections per TVB node), maintaining a dynamic active neuronal memory tensor $M_{t,n}^h \in \mathbb{R}^{d_v \times d_k}$ across **$d_v$ macrocolumns $\times$ $d_k$ microcolumns**.
   - Follows the paper's critical parameter asymmetry: **only query ($W_Q$) and output ($W_Y$) projections are plastic**, while **key ($W_K$) and value ($W_V$) projections are random and frozen** (high memory capacity with local L6 error-driven updates; zero collapse when trained).
   - Supports prediction-error-gated writing (`delta_rule = 1`), threshold-linear dendritic activations ($\phi = \text{ReLU}$), optional L2 normalization of $\phi(k), \phi(q)$ for contractive delta-rule stability, Gaussian apical afferent mixing $A^h \in \mathbb{R}^{d_k \times d_k}$, and optional per-node microcircuit parameters (`per_region_weights = True`).

2. **Whole-Brain TVB Connectome & Causal Delays (`model.py` + `coupling.py`)**:
   - **Repository note (`C` convention)**: Whereas the original 2026 paper used $C$ as cross-area L2/3$\to$L5IT cross-attention gating within a block, the TVB/`vbjax` whole-brain architecture uses $C \in \mathbb{R}_{\ge 0}^{N \times N}$ as the **structural long-range cortico-cortical connectome** transmitting regional outputs $y_{t - \ell_{ij}, j} \in \mathbb{R}^{d_{\text{model}}}$ to target input $x_{t, i}$ after tract-length delays $\ell_{ij} = \max(1, \lfloor L_{ij} / (v_c \Delta t) \rfloor)$.
   - Artificial long-range shortcuts (`V1 <-> PFC = 0.5`, `V1 -> FEF = 0.5`) from early exploratory prototypes are **deleted**. Any modification to edge strengths or addition of positive non-anatomical edges is modeled via a **Variational Log-Normal Positive Connectome Posterior** $(q(\mu, \log \sigma^2))$ constrained by an analytic Gaussian KL shrinkage prior.

3. **Closed-Loop Sensorimotor Task Extension (`vbjax/app/visual_search/`)**:
   - Embeds the 38-region Right-Hemisphere TVB connectome inside an active foveated visual search loop (`rV1` retinal entry, `rPCIP` proprioception, `rPFCDL` task context, `rTCI + rPFCDL` perceptual decision, `rFEF` oculomotor actor, `rCCA` state-value critic) trained via pure zero-oracle on-policy GAE RL.

---

## 2. Laminar & Thalamo-Cortical Mapping

| Cortical / Thalamic Compartment | State / Tensor | Biological Interpretation (2026 Paper) | Shape per Node $n$ (or Global) |
| --- | --- | --- | --- |
| **Thalamic Core $\to$ L2/3 Basal** | $v_{t,n}^h = x_{t,n} W_{V,n}^h$ | Focal sensory / relayed drive (frozen random) | $(d_v,)$ |
| **Thalamic Matrix $\to$ L1 / L5a Apical** | $k_{t,n}^h = \phi(x_{t,n} W_{K,n}^h)$, $q_{t,n}^h = \phi(x_{t,n} W_{Q,n}^h)$ | Diffuse modulatory keys ($W_K$ frozen) & plastic queries ($W_Q$ learned via L6 error) | $(d_k,)$ |
| **L2/3 Pyramidal Ensembles** | $M_{t,n}^h \in \mathbb{R}^{d_v \times d_k}$ | Dynamic short-term / working memory stored in **neuronal firing**, not synapses | $(H, d_v, d_k)$ |
| **L5a Apical Afferent Filter** | $A^h \in \mathbb{R}^{d_k \times d_k}$ | Gaussian lateral microcolumn smoothing ($\sigma_a$; identity if $\sigma_a \le 0$) | $(H, d_k, d_k)$ global |
| **L5IT + L5ET Pyramidal Output** | $o_{t,n}^h = M_{t,n}^h (A^h q_{t,n}^h)$, $y_{t,n} = \sum_h o_{t,n}^h W_{Y,n}^h + x_{t,n}$ | Gain-modulated retrieval summed across macrocolumns & projected back to cortex/thalamus | $o:(H,d_v),\; y:(d_{\text{model}},)$ |
| **L2/3 Plasticity Monitor (Surprise)** | $s_{t,n,h} = \|\Delta M_{t,n}^h\|_F$ | Local prediction-error burst magnitude (diagnostic / optional neural-mass drive) | $(H,)$ scalar/head |

---

## 3. Connectome, ROI Mapping, & Complete Hyperparameter / Parameter Reference

### 3.1 Structural Connectome (`connectivity_76` Right Hemisphere, $N = 38$)

Loaded from `vbjax/app/visual_search/{weights.txt, tract_lengths.txt, centres.txt}` sliced to `[:38, :38]` (indices `0..37`, all prefixed `r`):

- **Nonzero directed edges**: `761 / 1444` (`52.7%` density)
- **Spectral radius of raw weights**: $\rho(W_{\text{raw}}) = 44.164418$
- **Normalized anatomical matrix**: $C_{\text{anat}} = W_{\text{raw}} / (\rho(W_{\text{raw}}) + 10^{-8})$ (leading eigenvalue $\approx 1.0$)
- **Tract lengths ($L_{ij}$)**: `min = 0.000 mm`, `max = 150.795 mm`, `mean (nonzero) = 57.688 mm`
- **Conduction delays ($\Delta t = 5.0\text{ ms},\; v_c = 10.0\text{ mm/ms}$)**: integer lags $\ell_{ij} = \max(1, \lfloor L_{ij} / (v_c \Delta t) \rfloor) \in \{1, 2, 3\}$ micro-steps (`max_lag = max(lags) + 1 = 4` ring buffer slots)

| Functional Role | Region Index | Region Name | Anatomical Location (Centres mm) | Connections / Role in Agent |
| :--- | :---: | :--- | :--- | :--- |
| **Visual Entry** | `35` | `rV1` | `(-70.45, -12.87, -11.42)` | Receives foveal + peripheral retinal streams (`vis_fovea + vis_periph`) |
| **Early Visual Router** | `36` | `rV2` | `(-68.48, -22.67, -1.62)` | 1-hop from `rV1` (`0.068`, lag 1); projects to `rTCI`, `rFEF`, `rPFCDL` |
| **Ventral Object ("What")** | `31` | `rTCI` | `(-23.43, -51.03, -39.84)` | Inferior Temporal Cortex; receives `rV2`/`rPCIP`/`rFEF` (zero direct static `task` self-drowning) |
| **Dorsal Priority / Eye Pos** | `14` | `rPCIP` | `(-51.15, -35.90, 25.68)` | Intraparietal Sulcus; receives `pos_feat`, connects directly to `rFEF`, `rTCI`, `rPFCDL` |
| **Executive Context / Cue** | `18` | `rPFCDL` | `(60.00, -14.37, 26.03)` | Dorsolateral PFC; receives `task_feat`; read with `rTCI` for 2-class orientation logits |
| **Oculomotor Output** | `7` | `rFEF` | `(30.40, -33.75, 34.83)` | Frontal Eye Field; reads out saccade action (`delta`, `tanh_abs`, or `grid64` w/ `rPCIP`) |
| **Critic Value** | `3` | `rCCA` | `(48.73, -2.00, 8.02)` | Anterior Cingulate Cortex; receives `rPFCDL`, `rPCIP`, `rFEF`, `rV2`; outputs $V(s)$ |

*(Note: 2-hop anatomical visual$\to$FEF routes in $C_{\text{anat}}$ go via `rV1 -> {rTCC(30), rPCS(16), rV2(36), rPCIP(14)} -> rFEF` with lags $1 + 1 = 2$ micro-steps = $10\text{ ms}$.)*

### 3.2 Default Hyperparameters (`Hyperparameters` + `VisualSearchHyperparameters`)

| Parameter | Default Value | Semantics & Convention |
| --- | :---: | --- |
| `n_regions` ($N$) | `38` | Right-Hemisphere TVB connectome regions (`84` default in standalone `ct_mhsa.py`) |
| `n_heads` ($H$) | `2` | Cortical heads / macrocolumn groups per region (`64` internal `d_model`) |
| `d_k`, `d_v`, `d_model` | `32, 32, 64` | Microcolumn key dim, macrocolumn value dim, inter-regional coupling vector dim |
| `lam` ($u$) | `0.40` | **Memory update rate** $u = \Delta t / \tau$ (when `tau == 0`). **CRITICAL**: `lam` in code is update rate $u$, *not* retention $\lambda$! |
| `leak` ($g_\ell$) | `0.05` | Memory leak factor; effective step retention is $\lambda_{\text{ret}} = 1 - g_\ell u = 0.98$/micro-step (`0.98^{10} = 0.817` per $50\text{ ms}$ fixation) |
| `tau` ($\tau$) | `0.0` | If $> 0$, overrides `lam` with $u = \Delta t / \tau$ |
| `act` ($\phi$) | `"relu"` | Activation on keys & queries: `"relu"` or `"elup1"` (`elu(z) + 1`) |
| `delta_rule` | `1` | `1`: prediction-error gated write $(v - M k)k^T$; `0`: pure outer-product $v k^T$ |
| `use_block_residual` | `True` | In visual search agent: $y = y_{\text{attn}} + x_t$ (`False` in raw 2026 paper core) |
| `use_ln` | `False` | LayerNorm *inside* `mhsa_step` (off by default; normalization is at cortical readout heads instead) |
| `sigma_a` ($\sigma_a$) | `0.0` | Gaussian apical afferent width for $A$; `0.0` sets $A = I_{d_k}$ |
| `per_region_weights` | `True` | Independent $(N, H, \dots)$ weights per node instead of shared $(H, \dots)$ |
| `norm_kq` | `True` | L2-normalize $\phi(k)$ and $\phi(q)$ (`eps = 1e-3`) for contractive `delta_rule` stability |
| `dt`, `v_c` | `5.0 ms`, `10.0 mm/ms` | Micro-step duration ($5\text{ ms}$) and axonal conduction velocity |
| `steps_per_token` ($K$) | `10` | Settling micro-steps per fixation ($50\text{ ms}$ fixation settling window) |
| `coupling_g` ($g$) | `0.7` | Global long-range connectome gain multiplying $C_{\text{batch}}$ |
| `saccade_max_step` | `1.35` | Max displacement scale in `"delta"` mode |
| `prior_anat_std` | `0.25` | Log-Normal std prior $\sigma_{0,\text{anat}}$ on existing $C_{\text{anat}, ij} > 0$ tracts (prior mean $\mu_0 = 0$) |
| `allow_new_pos_edges` | `True` | Allows non-zero positive weights on non-anatomical off-diagonal entries |
| `prior_new_mean`, `prior_new_std` | `-6.5, 0.5` | Log-Normal prior on non-anatomical positive edges ($g e^{-6.5} \approx 0.00105$) |
| `freeze_kv` | `True` | Freezes `core.W_K`, `core.W_V` (`make_optimizer` zeros gradients before clipping) |
| `use_topdown_gain` | `False` | Enables multiplicative `task_feat` gain in `fovea_forward` & `periph_forward` (ablation flag) |
| `action_mode` | `"delta"` | One of `"delta"`, `"tanh_abs"`, `"grid64"` |

### 3.3 Exact Parameter Inventory (`total_params = 660,819`)

Initialization uses Xavier/Glorot uniform bounds $\pm \sqrt{6 / (\text{fan\_in} + \text{fan\_out})} \cdot \text{scale}$ (note `init_ct_mhsa` uses `shape[-2] + shape[-1]` so $W_Q, W_K, W_V, W_Y$ have proper fan scaling):

| Module | Parameter Leaf | Shape | Elements | Trainable By Default |
| --- | --- | --- | :---: | --- |
| **CT-MHSA Core** | `core.W_Q` | `(38, 2, 64, 32)` | `155,648` | Yes (`lr`) |
| | `core.W_K` | `(38, 2, 64, 32)` | `155,648` | **Frozen** (`freeze_kv=True`) |
| | `core.W_V` | `(38, 2, 64, 32)` | `155,648` | **Frozen** (`freeze_kv=True`) |
| | `core.W_Y` | `(38, 2, 32, 64)` | `155,648` | Yes |
| | `core.C`, `core.A`, `core.ln_*` | `(38,38)`, `(2,32,32)`, `(64,)` | `3,620` | **Frozen** (replaced by $C_{\text{batch}}$) |
| **Variational Connectome** | `conn_mu`, `conn_logvar` | `(38, 38)` each | `2,888` | Yes (`kl_beta=1e-4`; $\sigma_0=0.05$ init) |
| **Foveal Encoder** | `fovea_conv1_{w,b}` | `(3, 3, 3, 16)`, `(16,)` | `448` | Yes |
| | `fovea_conv2_{w,b}` | `(3, 3, 16, 32)`, `(32,)` | `4,640` | Yes |
| | `fovea_out_{w,b}`, `fovea_ln_*` | `(128, 64)`, `(64,)`x3 | `8,384` | Yes |
| **Peripheral PointNet** | `periph_conv_{w,b}` | `(1, 1, 15, 32)`, `(32,)` | `512` | Yes |
| | `periph_out_{w,b}`, `periph_ln_*` | `(64, 64)`, `(64,)`x3 | `4,288` | Yes |
| **Embeddings** | `pos_embed_{w,b}` | `(2, 64)`, `(64,)` | `192` | Yes |
| | `task_embed` | `(6, 64)` (`std=0.15`) | `384` | Yes |
| **Cortical Readouts** | `head_answer_{w,b}` | `(128, 2)`, `(2,)` (`scale=0.1`) | `258` | Yes |
| | `head_saccade_{w,b}`, `saccade_log_std` | `(64, 2)`, `(2,)`, `(2,)` | `132` | Yes (if `action_mode != "grid64"`) |
| | `head_value_{w,b}` | `(64, 1)`, `(1,)` (`scale=0.1`) | `65` | Yes |
| **Ablation Extensions** | `cue_fovea_{w,b}`, `cue_periph_{w,b}` | `(64, 32)`, `(32,)` each | `4,160` | If `use_topdown_gain=True` |
| | `head_priority_{w,b}` | `(128, 64)`, `(64,)` | `8,256` | If `action_mode == "grid64"` |

---

## 4. Exact Mathematical Equations

### 4.1 Variational Positive Connectome ($C_{\text{batch}} \ge 0$)

Let $m^{\text{anat}}_{ij} = \mathbb{I}(C_{\text{anat}, ij} > 0)$ and $m^{\text{new}}_{ij} = (1 - \delta_{ij})(1 - m^{\text{anat}}_{ij}) \cdot \mathbb{I}(\text{allow\_new})$. Given variational parameters $\mu_{ij} = \texttt{conn\_mu}_{ij}$ and $\log v_{ij} = \text{clip}(\texttt{conn\_logvar}_{ij}, -12, 2)$ ($\sigma_{ij} = e^{\frac{1}{2}\log v_{ij}}$):

1. **Per-episode reparameterized sampling**:
   $$z_{b, ij} = \begin{cases} \mu_{ij}, & \text{deterministic / eval mean} \\ \mu_{ij} + \sigma_{ij} \epsilon_{b, ij},\;\; \epsilon_{b, ij} \sim \mathcal{N}(0, 1), & \text{stochastic episode sample} \end{cases}$$
   $$C_{\text{batch}, b, i, j} = g \cdot \left[ m^{\text{anat}}_{ij} C_{\text{anat}, ij} e^{\text{clip}(z_{b,ij}, -10, 4)} + m^{\text{new}}_{ij} e^{\text{clip}(z_{b,ij}, -12, 2)} \right] \ge 0$$

2. **Analytic Gaussian KL Shrinkage Prior** ($\mu_{0,ij} = m^{\text{new}}_{ij} \cdot (-6.5)$, $v_{0,ij} = m^{\text{anat}}_{ij} \sigma_{0,\text{anat}}^2 + m^{\text{new}}_{ij} \sigma_{0,\text{new}}^2$):
   $$\text{KL}(q \| p) = \frac{1}{2} \sum_{i,j \in \text{active}} \left( \frac{e^{\log v_{ij}} + (\mu_{ij} - \mu_{0,ij})^2}{v_{0,ij}} - 1 - \log v_{ij} + \log v_{0,ij} \right)$$
   Post-training **posterior certainty SNR** per edge: $\text{SNR}_{ij} = |\mu_{ij} - \mu_{0,ij}| / \sigma_{ij}$.

### 4.2 Whole-Brain Delayed Coupling & Microcircuit Update (Micro-Step $m = 0, \dots, K-1$)

1. **Ring-buffer write & delayed afferent summation**:
   Before step $m$ (global counter `step`), store $y_{\text{prev}} \in \mathbb{R}^{B \times N \times d_{\text{model}}}$ at slot $((\text{step} - 1) \bmod L_{\max})$ of `history` ($L_{\max} = \max(\ell) + 1 = 4$). Then read delayed outputs:
   $$\tilde{x}_{t, b, i} = \sum_{j=0}^{N-1} C_{\text{batch}, b, i, j} \cdot \texttt{history}\big[(\text{step} - \ell_{ij}) \bmod L_{\max},\; b,\; j\big] + I^{\text{ext}}_{t, b, i}$$
   Apply soft dendritic saturation:
   $$x_{t, b, i} = 3.0 \tanh\!\left(\frac{\tilde{x}_{t, b, i}}{3.0}\right)$$

2. **Projections (`compute_projections`)**:
   With $x_{t,b,n} \in \mathbb{R}^{d_{\text{model}}}$ and per-region head matrices $W_{Q/K, n}^h \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_{V, n}^h \in \mathbb{R}^{d_{\text{model}} \times d_v}$:
   $$\tilde{q} = x W_Q,\quad \tilde{k} = x W_K,\quad v = x W_V$$
   $$q^{\text{act}} = \phi(\tilde{q}) = \text{ReLU}(\tilde{q}), \qquad k^{\text{act}} = \phi(\tilde{k}) = \text{ReLU}(\tilde{k})$$
   $$q = \frac{q^{\text{act}}}{\|q^{\text{act}}\|_2 + 10^{-3}}, \qquad k = \frac{k^{\text{act}}}{\|k^{\text{act}}\|_2 + 10^{-3}}$$

3. **L2/3 Associative Memory Update (`update_memory_l23`)**:
   Let $u = \text{lam} = 0.40$ and $g_\ell = \text{leak} = 0.05$. With `delta_rule = 1`:
   $$o^{\text{pred}}_{t,n,h} = M_{t-1, n}^h k_{t,n}^h, \qquad T_{t,n}^h = \big(v_{t,n}^h - o^{\text{pred}}_{t,n,h}\big) (k_{t,n}^h)^T$$
   (or $T_{t,n}^h = v_{t,n}^h (k_{t,n}^h)^T$ when `delta_rule = 0`). Then:
   $$\Delta M_{t,n}^h = u \big( T_{t,n}^h - g_\ell M_{t-1, n}^h \big), \qquad M_{t,n}^h = M_{t-1, n}^h + \Delta M_{t,n}^h, \qquad s_{t,n,h} = \|\Delta M_{t,n}^h\|_F$$

4. **L5IT/L5ET Retrieval & Output (`retrieve_query_l5`, `aggregate_heads`)**:
   $$o_{t,n}^h = M_{t,n}^h (A^h q_{t,n}^h), \qquad y_{t,n} = \sum_{h=0}^{H-1} o_{t,n}^h W_{Y,n}^h + \mathbb{I}_{\text{res}} x_{t,n}$$

### 4.3 Equivalent Continuous-Time ODE Form (for Continuous TVB Integrators)

For regular TVB continuous-time integrators (`EulerDeterministic`, etc.) integrating in milliseconds with time constant $\tau_{\text{mem}} = \Delta t_{\text{ref}} / u = 5.0 / 0.40 = 12.5\text{ ms}$:
$$\tau_{\text{mem}} \frac{d M_n^h}{dt} = \big(v_n^h(x_n) - \mathbb{I}_{\text{delta}} M_n^h k_n^h(x_n)\big) (k_n^h(x_n))^T - g_\ell M_n^h$$
and either algebraic/fast L5 relaxation with $\tau_y \ll \Delta t$ ($\tau_y \approx \Delta t$):
$$\tau_y \frac{d y_n}{dt} = -y_n + \left(\sum_{h=0}^{H-1} \big[M_n^h (A^h q_n^h(x_n))\big] W_{Y,n}^h + \mathbb{I}_{\text{res}} x_n\right)$$
so a single forward Euler step of size $\Delta t_{\text{ref}} = 5.0\text{ ms}$ reproduces the exact `vbjax/ct_mhsa.py` discrete recurrence $M \leftarrow (1 - g_\ell u) M + u T$ and instant $y_{t,n}$ evaluation.

---

## 5. Closed-Loop Visual Search Sensorimotor Interfaces & Zero-Oracle RL

### 5.1 Zero-Leakage Environment (`data.py`)
- Image grid $128 \times 128 \times 3$ partitioned into $8 \times 8$ cells of size $16 \times 16$. Objects ($N_{\text{obj}} \in \{1, \dots, 16\}$) occupy only the **32 outer cells** $\{1..6\}^2 \setminus \{3..4\}^2$, leaving the central $24 \times 24$ crop at $g_0 = (0, 0)$ guaranteed all-zero (`0.0`).
- Objects combine 1 of 3 RGB colors $\times$ 2 hollow frames (Ring $r^2 \in [16, 39]$ vs. Square $\max(|dx|,|dy|) \in [5,6]$) $\times$ 2 central 5-pixel orientation bars (Horizontal $5\times 1$ vs. Vertical $1\times 5$, both disjoint from frame). Because $16 \times 16$ average pooling sums identically over all 5 bar pixels regardless of orientation, peripheral mutual information about label $y \in \{0, 1\}$ is **bit-identical `0.000000`**.

### 5.2 Gated Two-Stream Retinal Encoders (`model.py`)
- **High-Acuity Fovea (`fovea_forward`, $24 \times 24 \times 3 \to d_{\text{model}}$)**:
  1. `Conv3x3(3->16, SAME) + ReLU` $\to$ `2x2 MaxPool` $\to$ `12x12x16` $\to$ `Conv3x3(16->32, SAME) + ReLU`
  2. Optional top-down modulation (`use_topdown_gain`): multiply channels by $1 + \tanh(\text{task\_feat} \cdot W_{cf} + b_{cf})$
  3. Extract `[spatial_softmax(2*32=64), chan_max(32), chan_mean(32)]` $\in \mathbb{R}^{128}$ $\to$ `Linear(128 -> 64) + LayerNorm -> tanh`
  4. **Empty-patch noise gate**: multiply by $\text{clip}(20 \cdot \overline{\text{patch}}, 0, 1)$ so empty crops inject **exact `0.0`** into `rV1` (preventing LayerNorm bias amplification from drowning `vis_periph`).
- **Coarse Retinotopic PointNet Periphery (`periph_forward`, $8 \times 8 \times 15 \to d_{\text{model}}$)**:
  1. Average-pool $128 \times 128 \times 3 \to 8 \times 8 \times 3$ (`periph_rgb`); compute cell energy $E = \sum_c \text{rgb}_c$, occupancy mask $m = \text{clip}(4E, 0, 1)$, unit chroma $\hat{c} = \text{rgb}/(E + 10^{-5})$, cell centers $(g_x, g_y)$, retinotopic offsets $(\Delta x, \Delta y) = (g_x - p_x, g_y - p_y)$, and **Posner IOR map** $\text{ior} = \max(e^{-12(\Delta x^2 + \Delta y^2)},\; \text{visited\_mask})$.
  2. Concatenate 15 channels per cell: $[\hat{c}\,(3),\; E\,(1),\; \Delta x\,(1),\; \Delta y\,(1),\; \text{ior}\,(1),\; \hat{c}\Delta x\,(3),\; \hat{c}\Delta y\,(3),\; g_x\,(1),\; g_y\,(1)]$.
  3. Apply shared `Conv1x1(15->32) + ReLU`, optional top-down task gain, and **mask by $m$** (`x *= mask`) so empty cells contribute zero.
  4. Pool set-size-invariantly across $(8, 8)$ via occupied mean + global max (`64` dims) $\to$ `Linear(64 -> 64) + LayerNorm -> tanh`.

### 5.3 Regional External Injection & Readouts (`agent_step`)
- $I^{\text{ext}}_{t, \text{rV1}[35]} = \text{vis\_fovea}_t + \text{vis\_periph}_t$
- $I^{\text{ext}}_{t, \text{rPCIP}[14]} = 0.35 \tanh(p_t W_{\text{pos}} + b_{\text{pos}})$
- $I^{\text{ext}}_{t, \text{rPFCDL}[18]} = E_{\text{task}}[\text{task\_id}]$
- After `K=10` micro-steps, normalize node activity via $\hat{y}_n = (y_n - \bar{y}_n)/\sqrt{\text{Var}(y_n) + 10^{-5}}$:
  - **Decision logits**: $[\hat{y}_{\text{rTCI}[31]}, \hat{y}_{\text{rPFCDL}[18]}] W_a + b_a \in \mathbb{R}^2$
  - **Critic value**: $\hat{y}_{\text{rCCA}[3]} W_v + b_v \in \mathbb{R}$
  - **Oculomotor actor**:
    - `"delta"`: $\mu_t = 1.35\tanh(\hat{y}_{\text{rFEF}[7]} W_s + b_s)$, $p_{t+1} = \text{clip}(p_t + \mu_t + \sigma \epsilon, -0.75, 0.75)$
    - `"tanh_abs"`: $\mu_t = \text{clip}(\hat{y}_{\text{rFEF}[7]} W_s + b_s, -3, 3)$, $p_{t+1} = 0.70 \tanh(\mu_t + \sigma \epsilon)$ with Jacobian log-prob
    - `"grid64"`: $z_t = [\hat{y}_{\text{rFEF}[7]}, \hat{y}_{\text{rPCIP}[14]}] W_{\text{pri}} + b_{\text{pri}} - 5.0 \cdot \text{visited\_mask}_t$, $i_t \sim \text{Categorical}(\text{softmax}(z_t))$ mapping to $8 \times 8$ cell center $p_{t+1}$

### 5.4 Zero-Oracle Training Objective (`train.py`)
Target coordinates and distractor masks **never** appear in `loss_fn`, scanpath generators, or rewards.

- **Two-Stage Zero-Oracle Curriculum (Resolves Bootstrap Co-Adaptation Deadlock)**:
  1. **Stage 1 — Uniform Random Passive Babbling (`--passive-warmup-steps`, default `1200`)**: Before optimizing motor policies, the agent executes `T=8` uniform random saccades in `[-0.68, 0.68]^2` starting from blank `(0, 0)` using `make_passive_rollout(hp)` and optimizes photoreceptor-gated `cls_loss + kl_loss`. This trains foveal/ventral (`rV1 -> rTCI`) orientation classification and CT-MHSA working-memory distractor immunity without any co-adaptation noise or target oracle.
  2. **Stage 2 — Pure On-Policy GAE RL (`action_mode`, `train_steps`)**: Unlocks full end-to-end joint RL over `rFEF` saccade actor, `rCCA` critic, `rV1` sensory streams, `W_Q / W_Y`, and the variational connectome using stationary `info_gain` belief rewards from Stage 1.
- **Retinal photoreceptor gating (`photoreceptor_cls_loss`)**: `ever_seen` $= \text{cummax}_{t}(\mathbb{I}[\overline{\text{patch}}_t > 0.01])$ downweights blind fixations in cross-entropy (`w_mid = 0.05 + 0.45 * ever_seen`, `w_end = 0.15 + 1.85 * ever_seen[:, -1]`) and lightly regularizes blind logits toward `0`.
- **Non-oracle reward** at step $t \in \{0, \dots, T-1\}$ ($\gamma=0.99, \lambda_{\text{GAE}}=0.95$; ablation Exp 5 verified `foveate_reward = 0.0` pure epistemic shaping matches `0.25`):
  $$r_t = 2.0 (p_{\text{true}, t+1} - p_{\text{true}, t}) + w_{\text{fov}} \cdot \text{center\_fov}_{t+1} \cdot \mathbb{I}[\text{novel\_visit}_{t+1}] - 0.02 \|\Delta p_t\|_2^2 + \delta_{t, T-1} \cdot 1.5 \big[(2 p_{\text{true}, T} - 1) + 0.35 (2 \cdot \mathbb{I}_{\text{corr}} - 1) \cdot \text{ever\_seen}_{T-1}\big]$$

---

## 6. Implementation Blueprint for Regular TVB (`tvb.simulator`)

When implementing this architecture in standard `tvb-library` (`NumPy` / `Numba` / `tvb.datatypes` / `tvb.simulator`):

### 6.1 `Model` Subclass: `CorticoThalamicMHSA` (`tvb.simulator.models.base.Model`)

1. **State Variables & CRITICAL Coupling Variable Selection (`cvar`)**:
   - Flatten per-node state as `state_variables` shape `(nvar, n_regions, 1)` (no internal TVB modes, `number_of_modes = 1`):
     - `y`: indices `0 .. d_model - 1` (`64` vars) — regional cortical outputs $y_n(t)$.
     - `M_flat`: indices `d_model .. d_model + H * d_v * d_k - 1` (`2048` vars) — flattened $M_n \in \mathbb{R}^{H \times d_v \times d_k}$.
     - Total `nvar = 64 + 2 * 32 * 32 = 2112`.
   - **MANDATORY RULE**: Set `cvar = numpy.arange(d_model)` (indices `0..63`, i.e., **ONLY `y`** enters TVB's delayed ring buffer!). **Do NOT include `M_flat` in `cvar`**: coupling only `y` reduces TVB history-buffer RAM/bandwidth by **`33x`** ($2112 / 64 = 33.0$) and matches `network_coupling`.
   - Set `variables_of_interest` as a configurable dict/Traited `choices` supporting `y` (`0..d_model-1`), head-level readouts, and optionally computed `surprise` ($s_{n,h}$) on derived monitors.

2. **Weight Parameter Handling in Traited TVB**:
   - Standard TVB `NArray` traits allow per-node heterogeneity `(n_regions, ...)` when indexed inside `dfun`. Store `W_Q`, `W_K`, `W_V`, `W_Y` with shape `(n_regions, H, d_model, d_k)` / `(n_regions, H, d_v, d_model)` (or shared `(1, H, ...)` broadcast across nodes) and `A` with shape `(H, d_k, d_k)`.
   - Initialize random frozen `(W_K, W_V)` with Xavier uniform bounds $\pm \sqrt{6 / (d_{\text{model}} + d_{k/v})}$ using a deterministic NumPy PCG64 seed persisted with the simulation config.

3. **`dfun(self, state_variables, coupling, local_coupling=0.0)` and Integrator Caveat**:
   - **CRITICAL INTEGRATOR WARNING**: Do **NOT** pass the discrete difference $(1 - g_\ell u) M + u T$ directly into TVB's 2-stage `HeunDeterministic`! Calling discrete delta twice inside Heun predictor-corrector corrupts the effective step rate. Instead, choose one of two exact implementations:
     - **Option A (Recommended for exact `vbjax` parity)**: Implement `dfun` using continuous-time rates from Section 4.3 ($\tau_{\text{mem}} = 12.5\text{ ms}$, $\tau_y = \Delta t = 5.0\text{ ms}$, `coupling_input = 3.0 * np.tanh((coupling + external_stimulus) / 3.0)`) paired with **`EulerDeterministic(dt=5.0)`** (or implement a tiny `CTMHSADiscreteStep(Integrator)` subclass executing $M \leftarrow M + \Delta M$ and setting $y \leftarrow y_{\text{new}}$ algebraically in one step).
     - **Option B (Continuous adaptive/Heun with smaller `dt`, e.g., `dt=0.5 ms`)**: Keep exact $\tau_{\text{mem}} = 12.5\text{ ms}$ and $\tau_y \approx 2.0\text{ ms}$ inside continuous ODE `dfun`; then `HeunDeterministic` integrates the smooth ODE consistently (adjust `W_Q/W_K/W_V/W_Y` or readout timing appropriately if comparing step-for-step against discrete $K=10$).

### 6.2 `Connectivity` & `Coupling` (`tvb.datatypes.connectivity` & `tvb.simulator.coupling`)

1. **Connectivity construction**:
   - Slice the 76-region dataset to `weights[:38, :38]`, `tract_lengths[:38, :38]`, `centres[:38]`.
   - Normalize structural matrix externally before assigning: `conn.weights = c_eff.T`!
     **CRITICAL TRANSPOSE CHECK**: Check row/col convention in your TVB version! In `vbjax/ct_mhsa.py`, $x_i = \sum_j C_{ij} y_j$ (`C[post, pre]`, rows = post-synaptic destination $i$, cols = pre-synaptic source $j$). Standard TVB `Linear` coupling often sums over pre-synaptic index `j` as `weights[post, pre]` *when configured as `weights.T` or `weights` depending on TVB `Coupling.__call__`* — verify on a 2-node directed impulse test $0 \to 1$ (`C[1, 0] = 1, C[0, 1] = 0`) that region `1` responds at step $\ell_{10} = \max(1, \lfloor L_{10}/(v_c \Delta t)\rfloor)$ and region `0` stays `0`!
   - Set `conn.speed = numpy.array([10.0])` (`mm/ms`). Ensure `minimum` delay $\ge 1$ step (`max(1, floor(...))`) matches TVB `horizon` allocation.
2. **`VectorIdentityCoupling` subclass (`tvb.simulator.coupling.Coupling`)**:
   - Subclass `Coupling` to sum vector-valued `cvar` (`shape (n_cvar, n_regions, n_regions, 1)` delayed matrix) linearly as `gx_{i, d} = \sum_j C_{\text{eff}, i, j} \cdot y_{\text{delayed}, j, i, d}` (scaled by `global_g = 0.7`, already folded into `c_eff` if using posterior samples) without collapsing vector dimension `d_model`.

### 6.3 `Monitors` & Closed-Loop Simulation Loop (Resting-State BOLD Caveat)

1. **Task / Micro-Step Readout (`Raw` or `TemporalAverage(period=50.0)`)**:
   - For active visual search, run `tvb.simulator.Simulator(..., integrator=EulerDeterministic(dt=5.0), monitors=(Raw(variables_of_interest=np.arange(d_model)),)).configure()`.
   - Run closed-loop fixations by stepping `sim(simulation_length=50.0)` ($10$ micro-steps of $5.0\text{ ms}$) in a generator / manual step loop while mutating `sim.stimulus` (`rV1`, `rPCIP`, `rPFCDL` channels `0..63`) between fixations and reading final $y_T[:, [\text{rTCI}, \text{rPFCDL}, \text{rFEF}, \text{rCCA}]]$.
2. **BOLD / Resting-State Monitor Warning (Learned `2026-09-18`)**:
   - If wiring `CT-MHSA` into TVB's Balloon-Windkessel `Bold` monitor for resting-state FC, **do NOT feed scalar head-averaged Frobenius surprise $\bar{s}_n = \frac{1}{H}\sum_h \|\Delta M_n^h\|_F$ directly after region-wise temporal z-scoring as neural drive**, as that collapses whole-brain dynamics into an artificial ~98% variance rank-1 global mode! Instead, project directional $y_n(t)$ via an orthogonal/heterogeneous cortical readout or EMA-normalized vector magnitude without flattening inter-regional variance.

### 6.4 Verification Checklist for the TVB Implementation
1. **Delayed impulse test**: 2-node directed graph $C_{10} = 1, L_{10} = 25\text{ mm}, v_c = 10\text{ mm/ms}, \Delta t = 5\text{ ms} \implies \ell_{10} = \lfloor 2.5 \rfloor = 2$: verify node `1` output is exact `0.0` at micro-steps `0, 1` and non-zero at micro-step `2`.
2. **State persistence / ring buffer wrap test**: Run two consecutive 10-step (`50 ms`) chunks vs. one 20-step (`100 ms`) chunk with `max_lag = 4`; outputs must match to `< 1e-6`.
3. **Zero-input stability test**: Impulse at $t=0$ with `C = I`, `lam = 0.40`, `leak = 0.05` decays smoothly without NaNs or runaway norm.
4. **`cvar` memory check**: Confirm `sim.history.buffer` allocates `d_model = 64` coupling vars rather than `nvar = 2112`.

---

## 7. Validated Empirical Benchmarks (`vbjax` / `g3` GPU Ablations)

All metrics below were measured on `g3` (`NVIDIA RTX A4000`, `512` evaluation episodes per condition) across `runs/ablation_suite/{phase1_results.json, phase2_results.json}`:

### 7.1 Controlled Mechanism Ablations (`N = 4`)

| Experiment & Arm | Key Configuration | `Acc0` | `AccT` / Order Acc | `Hit12` | `AccHit` | `Probe B cos` | Takeaway |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Exp 1A** Passive Conj | Frozen `(W_K, W_V)` | `0.518` | `t*=0..3: 1.000` | *(forced)* | `1.000` | — | Zero retroactive distractor overwrite |
| **Exp 1B** Passive Conj | Learned `(W_K, W_V)` | `0.494` | `t*=0..3: 1.000` | *(forced)* | `0.992` | — | Frozen KV matches learned KV (`1.000`) |
| **Exp 1E** Zero-Oracle Babbling | Uniform `[-0.68,0.68]^2`, Conj | `0.508` | `0.973 / 0.941 / 0.938 / 0.941` | *(forced)* | `1.000` | — | Pure uniform random eye movements solve Conj WM |
| **Exp 1F** Zero-Oracle Babbling | Uniform `[-0.68,0.68]^2`, Feat | `0.523` | `1.000 / 0.996 / 0.996 / 0.996` | *(forced)* | `1.000` | — | Near-perfect Feature WM from blind babbling |
| **Exp 3A** Supervised 1-Step | Base `H=2`, Frozen `(W_K, W_V)` | — | — | `1.000` *(1-step)* | — | `+0.996` | Full cue$\times$loc routing already exists |
| **Exp 3D** Supervised 1-Step | Top-down gain `H=2` | — | — | `1.000` *(1-step)* | — | `+0.998` | Extra top-down gates unnecessary |
| **Exp 2A** Cold-Start RL (Feat) | Random init, `delta` | `0.486` | `0.523` | `0.168` | `0.500` | `-0.495` | Non-stationary `info_gain` bootstrap trap |
| **Exp 2B** Passive$\to$Active | Frozen `fovea_*` + `head_answer_*` | `0.484` | **`0.982`** | **`0.965`** | `1.000` | **`+0.963`** | Stationary What reward unlocks motor RL |
| **Exp 2C** Passive$\to$Active | Joint fine-tune, `delta` | `0.508` | **`0.996`** | **`0.971`** | `1.000` | **`+0.972`** | Best Feature RL convergence (`Bnd=0.180`) |
| **Exp 4A/B/C** Action (Conj) | `delta` / `tanh_abs` / `grid64` | `0.479–0.492` | `0.639 / 0.633 / 0.588` | `0.279 / 0.230 / 0.180` | `0.944–1.000` | `+0.030..-0.335` | `tanh_abs` eliminates boundary dwell (`0.000`) |
| **Exp 5A vs 5B** Reward (Conj) | `fov_rew=0.25` vs `0.0` | `0.525 / 0.484` | `0.613 / 0.621` | `0.242 / 0.221` | `0.984 / 0.965` | `+0.057 / -0.127` | Pure epistemic RL works without presence bonus |

### 7.2 End-to-End Two-Stage Zero-Oracle Synthesis (`1500` Uniform Babbling $\to$ `3000` Pure RL, `action_mode="delta"`, `foveate_reward=0.0`, Frozen `W_K, W_V`)

| Mode | `N` | `Acc0` | `AccT` | `Hit12` | `Step1` | `DistVisits` | `AccHit` | `EnsAcc` (`std`) | `Probe A` (`D -> T -> E(mem)`) | `Probe B cos` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Feature** | **1** | `0.510` | **0.924** | `0.830` | `2.23` | `0.000` | `1.000` | `0.923 +- 0.004` | `0.484 -> 1.000 -> 1.000` | **+0.966** |
| | **2** | `0.498` | **0.990** | `0.926` | `1.83` | `0.135` | `1.000` | `0.981 +- 0.004` | | |
| | **4** | `0.494` | **0.998** | `0.975` | `1.43` | `0.418` | `0.998` | `0.994 +- 0.003` | | |
| | **8** *(0-shot)* | `0.475` | **0.961** | `0.914` | `1.38` | `1.018` | `0.991` | `0.955 +- 0.006` | | |
| **Conjunction** | **1** | `0.514` | **0.955** | `0.883` | `2.08` | `0.000` | `1.000` | `0.961 +- 0.005` | `0.484 -> 1.000 -> 1.000` | `-0.052` |
| | **2** | `0.475` | **0.732** | `0.404` | `2.12` | `0.357` | `0.990` | `0.749 +- 0.013` | | |
| | **4** | `0.496` | **0.625** | `0.256` | `2.45` | `0.826` | `0.962` | `0.624 +- 0.011` | | |
| | **8** *(0-shot)* | `0.461` | **0.580** | `0.227` | `2.84` | `1.729` | `0.922` | `0.601 +- 0.015` | | |

- **Scientific summary for TVB modeling**: With strictly frozen random `(W_K, W_V)` and zero artificial connectome shortcuts, Feature Search learns parallel pop-out (`Probe B = +0.966`, flat latency `Step1 = 1.38` on `N=8`, `99.8%` on `N=4`, `96.1%` zero-shot on `N=8`). In Conjunction Search—where `16x16` peripheral averaging preserves object color/presence while blurring fine Ring vs. Square contour differences—the agent displays classic serial search scaling (`Step1: 2.08 -> 2.84`, `AccHit: 92.2%–100.0%`). Variational connectome KL regularization consistently identifies `rV1 -> rPCS` (`SNR 1.98–2.25`), `rPFCDL -> rCCA` (`SNR 2.02–2.70`), and small (`w ~ 0.00125`, `SNR 1.79–1.87`) non-anatomical `rV1 -> rFEF` facilitation.

---

## 8. Differentiable Neurological Forward Monitors (`forward_monitors.py`)

Implemented cleanly on `vbjax.monitor.{make_gain, make_bold, make_cov, make_offline}` and `vbjax.neural_mass.bold_default_theta` (`centres.txt`, `average_orientations.txt`, `areas.txt`, `cortical.txt`):

### 8.1 Smooth Autodiff Norms (`ct_mhsa.py` & `forward_monitors.py`)
To guarantee finite gradients even at initial micro-steps when unstimulated cortical nodes have $x_{t,n} = 0$ or $\Delta M_{t,n}^h = 0$ (where unregularized `linalg.norm` differentiates to `0/0 = NaN` and triggers `0 * NaN` in `conn_mu`), differentiable vector/Frobenius norms use epsilon-smoothed squares:
$$\|\tilde{z}\|_{2,\epsilon} = \sqrt{\sum z_i^2 + \epsilon}, \qquad \epsilon = 10^{-8}\; (\text{vectors}) \;\text{or}\; 10^{-12}\; (\Delta M,\; k/q).$$

### 8.2 EEG Current-Dipole Forward Monitor (`dt = 5.0 ms` / `200 Hz`)
1. **Cortical Surface Geometry & ALS 10-20 Lead-Field $G \in \mathbb{R}^{12 \times N}$**:
   - Uses `connectivity_76` ALS axes (`X`: Posterior$\to$Anterior, `Y`: Right$\to$Left, `Z`: Inferior$\to$Superior) with 12 standard electrodes (`Oz, O2, O1, PO8, PO7, P4, Pz, CPz, Cz, FCz, F4, Fz`) around head radius $R \approx 95\text{ mm}$, softening $d_0 = 20\text{ mm}$, cortical indicator $\text{cortical}_n \in \{0, 1\}$, normalized positive surface areas $\text{area}_n / \overline{\text{area}}$ (`rCC[37]`, `lCC[75]` have zero area $\implies$ zero column in $G$), and un-normalized averaged dipole orientation vectors $\vec{o}_n$:
     $$G_{c, n} \propto \text{cortical}_n \cdot \frac{\text{area}_n}{\overline{\text{area}}} \cdot \frac{(\vec{r}_c - \vec{r}_n) \cdot \vec{o}_n}{\|\vec{r}_c - \vec{r}_n\|_2^3 + d_0^3}.$$
2. **Signed Two-Compartment Laminar Dipole (`compute_laminar_dipole`)**:
   $$J_{\tau, n} = \frac{1}{\sqrt{d_{\text{model}}}} \left[ 0.35 \|\tilde{x}_{\tau, n}\|_{2} + \sum_{d=1}^{d_{\text{model}}} (y_{\tau, n, d} - x_{\tau, n, d}) - 0.45 \sum_{h=0}^{H-1} s_{\tau, n, h} \right], \qquad V_{\tau} = G J_{\tau}.$$

### 8.3 Balloon-Windkessel BOLD & Welford FC Monitor (`integrate_bold_and_fc`)
- **Critical Time-Unit Rule**: `bold_dfun` time constants (`tau_s=0.65, tau_f=0.41, tau_o=0.98`) are in **seconds**, so `make_bold((N,), dt_sec, bold_default_theta)` MUST receive `dt_sec = dt_ms * 1e-3 = 0.005`!
- **Strictly Bounded Non-Negative Metabolic Drive**:
  $$u^{\text{BOLD}}_{\tau, n} = 1.2 \tanh\!\left(\frac{0.25 \|\tilde{x}_{\tau, n}\|_2 + 0.50 \|\widetilde{y_{\tau, n} - 0.5 \bar{y}_n}\|_2 + 0.25 \sum_h s_{\tau, n, h}}{\sqrt{d_{\text{model}}}}\right) \in [0, 1.2).$$
  Keeping $u^{\text{BOLD}}_{\tau,n} \in [0, 1.2)$ ensures hemodynamic inflow $f > 0$ at all integration steps (preventing `NaN` in fractional powers $v^{1/\alpha}$ and $(1 - e_0)^{1/f}$).
- **Welford FC (`make_cov`) Zero-Variance Guard**: Guard the Pearson denominator with `sqrt(maximum(outer(cii, cii), 1e-12))` and exclude zero-area subcortical/callosal nodes (`active_mask = cortical & (area > 0)`) when computing eigenmode spectra ($r_1 = \lambda_1 / \sum_k \lambda_k$, effective rank $\exp(-\sum_k p_k \ln p_k)$) and structure-function correlation $r(\text{FC}, C_{\text{sym}})$.

---

## 9. Neurobiological Homotopy & Cortical Timescale Hierarchy

1. **Hierarchical Cortical Timescales (`timescale_mode="hierarchical"`)**:
   `make_cortical_timescale_vectors(hp)` maps each cortical region $n$ to an anatomical hierarchy index $h_n \in [0, 1]$ (`rV1/rV2/A1/S1` $\le 0.10$, `rTCI/rPCIP/rPCS` $\ge 0.70$, `rPFCDL/rCCA/rFEF` $\ge 0.92$), yielding 1-D vector overrides `u_override = 0.50 - 0.18 h_n` and `leak_override = exp((1 - h_n) ln 0.22 + h_n ln 0.012)` passed to `update_memory_l23`. Early sensory cortices clear rapidly (`leak ~ 0.18–0.22`), while prefrontal cortex retains active memory across fixations (`leak ~ 0.012`).
2. **Smooth Annealed Homotopy (`new_edge_scale_override`, `compute_neuro_homotopy_losses`)**:
   - Shifting `prior_new_mean` to `-12.5` while holding `kl_beta=5e-3` inflates KL to ~`3.5e4` and throttles Adam gradients under `clip_by_global_norm(1.0)`.
   - Instead, `sample_connectome` exposes `new_edge_scale_override` ($s_{\text{new}} \in [0, 1]$) scaling non-anatomical edge weights and KL masks smoothly to `0.0`:
     - **Stage 1**: Zero-oracle passive babbling (`1500` steps at `batch=64`, `N=4`).
     - **Stage 2A**: Active RL on distractor-present curricula (`[2, 4, 4]`), ramping `s_new: 1.0 -> 0.0`, `kl_w: 1e-4 -> 8e-4`, metabolic sparsity $\lambda_{\text{met}} = 0 \to 0.025$ ($\mathbb{E}[|y|] + 0.35\,\mathbb{E}[s]$).
     - **Stage 2B**: Hold pure anatomical routing ($s_{\text{new}} = 0.0$) and ramp differentiable forward regularization $\eta_{\text{neuro}} = 0 \to 0.20$:
       $$\mathcal{L}_{\text{neuro}} = \text{mean}_{\text{off}}(R_{\text{syn}}^2) - 0.25\, r(R_{\text{syn}}, C_{\text{sym}}) + 0.05\,\mathbb{E}[(\Delta_k V)^2] + 0.02\,\mathbb{E}[\text{ReLU}(\text{RMS}(V) - 0.5)^2].$$

---

## 10. Cognitive Task Extensions & `76`-Region Bilateral Architecture

1. **Bit-Exact Zero-Leakage Magnocellular Radial Periphery (`use_periph_radial=True`)**:
   Augments the `8x8` peripheral PointNet from `15` to `17` channels with integer-exact normalized radial 2nd and 4th moments $(\mu_{r^2}/40,\; \mu_{r^4}/2000)$ computed around each occupied cell's pixel centroid $(\bar{x}_c, \bar{y}_c)$. Because `5x1` Horizontal and `1x5` Vertical bars have identical integer squared-distance multisets `{0, 1, 1, 4, 4}`, `periph_forward` output remains **bit-identical** (`max|periph(H) - periph(V)| == 0.0`, verified by `np.array_equal`) while cleanly separating Ring vs. Square geometry.
2. **3-Class Target-Absent Trials (`target_present_prob < 1.0`)**: Adds label `2 = Absent` and replaces index `0` with a distractor when absent (`target_coords = [-2, -2]`); `photoreceptor_cls_loss` uses reduced intermediate weights `mid_boost = 0.15` (`end_boost = 2.35`) when `n_classes > 2` to prevent premature Step-1 `Absent` guessing bias.
3. **Transient Pre-Cue Working Memory (`cue_mode="transient_precue"`)**: Runs 1 blank-screen pre-cue fixation (`cue_scale = 1.0`) to load `task_embed` into persistent `CT-MHSA` state `M` and sets `cue_scale = 0.0` across all active search fixations `t = 0..T`.
4. **Full `76`-Region Bilateral Hemifield Architecture (`bilateral_mode=True`)**: Loads all `76` regions (`weights[:76, :76]`), projects contralateral periphery (`hemifield_filter="left"` $\to$ `rV1[35]`, `"right"` $\to$ `lV1[73]`) and smooth midline-weighted fovea, projects `pos_feat` into bilateral `PCIP`, `task_feat` into bilateral `PFCDL`, and concatenates bilateral `FEF`/`TCI+PFCDL`/`CCA` readouts. Supports runtime cortical lesion masking (`lesion_mask` multiplying `core_input`, `x_t`, and `y`).

---

## 11. Validated Empirical Benchmarks: Tracks 3, 2, & 1 (`g3` GPU, 2026-12-01/02)

### 11.1 Track 3 — EEG FRP, Continuous BOLD/FC, & Progressive Homotopy (`runs/track3_neuro/`)
- **EEG FRP (`K=20, 100ms`, `N=4`, `vsearch_feature_v2`)**: Occipito-parietal `PO8` Target-Hit waveform diverges positively (`N2pc` diff peak `90.0 ms`); centro-parietal `CPz` shows late `Hit - Dist = +0.0011` and correlates positively with single-fixation belief gain (`r(CPP, dp_true) = +0.124`).
- **Continuous BOLD (`87.5 s`, `dt_sec=0.005`)**: On unconstrained `vsearch_feature_v2`, synchronous trial-locked firing keeps BOLD largely global even under `metabolic` drive (`r1_frac = 0.904`, `eff_rank = 1.64`, `r(FC, C_anat) = +0.116`, vs. `surprise_global` `0.926 / 1.44`). Differentiable biophysical regularization in Part 3.2 cures this rank-1 collapse directly inside the microcircuit:

| Homotopy Arm (Feature, `256` ep) | `AccT` (`N=4`) | `Hit12` (`N=4`) | `AccT` (`N=8`) | `Probe B cos` | `max_new_edge` | `mean|y|` | `BOLD r1_frac` | `BOLD eff_rank` | `r(FC, C_anat)` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 3A: Unconstrained 2-Stage** | **0.965** | **0.863** | **0.902** | `+0.844` | `1.28e-3` | `0.0832` | `0.908` | `1.59` | `+0.165` |
| **Arm 3B: Hard Cold-Start (No Homotopy)** | `0.746` | `0.512` | `0.730` | `+0.743` | **`0.00e+00`** | **`0.0282`** | **`0.391`** | **`7.16`** | **`+0.588`** |
| **Arm 3C: Annealed Neuro Homotopy** | **0.867** | **0.711** | **0.801** | **`+0.847`** | **`0.00e+00`** | `0.0412` | `0.593` | `4.82` | `+0.405` |

### 11.2 Track 2 — Harder Cognitive Regimes (`runs/track2_tasks/`, `512` / `256` ep)
- **Exp 2A (Conjunction Search Upgrade, `T=8`, zero orientation leak `0.000000`)**: Adding Magnocellular Radial Periphery + Top-Down Gain (`conj_radial_topdown`) boosts `Conjunction N=4` from baseline `AccT = 0.631 / Hit12 = 0.252` (`Probe B = -0.052`) to **`AccT = 0.752 / Hit12 = 0.482`** (`Probe B = +0.344`), and `N=8` from `0.613 / 0.236` to **`0.707 / 0.379`**.
- **Exp 2B (3-Class Target-Absent, `50%` prevalence, `T=8`)**: Parallel peripheral exclusion enables instant `Absent` detection in `feat_3class` (`N=4 Acc=0.768`, `Abs=1.000`, `stop_absent=1.02`, slope `-0.008`), whereas radial-guided `conj_3class_guided` (`N=8 Acc=0.645, Abs=0.960`) shows steeper `N`-dependent evidence modulation than blind serial (`0.498`).
- **Exp 2C (Transient Pre-Cue WM, `cue_scale=0` during search, `N=4 / N=8`)**:
  - `precue_uniform_fast` (`leak=0.22`): **`N=4 AccT=0.602, Hit12=0.258` | `N=8 AccT=0.516, Hit12=0.160`** | `rPFCDL ||M||_t6/||M||_cue = 0.203`
  - `precue_uniform_std` (`leak=0.05`): **`N=4 AccT=0.977, Hit12=0.914` | `N=8 AccT=0.930, Hit12=0.793`** | `||M||_t6/||M||_cue = 0.294`
  - `precue_hierarchical_wm`: **`N=4 AccT=0.969, Hit12=0.918` | `N=8 AccT=0.922, Hit12=0.840`** | **`||M||_t6/||M||_cue = 0.622`** (`2.1x` persistence).

### 11.3 Track 1 — Structural Sensitivity, Virtual Lesions, & 76-Region Bilateral Neglect (`runs/track1_structure/`)
- **Exp 1A (Topology at `N=4 / N=8`, `256` ep)**: `topo_var_tvb` (`0.992 / 0.938`), `topo_erdos_renyi` (`0.977 / 0.887`), `topo_maslov_sneppen` (`0.895 / 0.828`), `topo_fixed_tvb` (`0.820 / 0.746`), and `topo_pathway_severed` (`0.496 / 0.516`, `Hit12=0.098 / 0.074`). Random ER shortcuts ease direct `V1 -> FEF/PFC` communication compared to clustered empirical TVB tracts, while cutting V1/V2 efferents destroys search.
- **Exp 1B (Conduction Velocity on Pure Fixed TVB, `N=4`, `K=16`)**: Slowing $v_c$ from `20 / 10 -> 5 -> 2.5 -> 1.5 mm/ms` monotonically lowers `AccT` (`0.875 -> 0.844 -> 0.836 -> 0.797`), lowers `Hit12` (`0.672 / 0.664 -> 0.625 -> 0.602 -> 0.594`), increases `Step1` (`3.29 / 3.33 -> 3.58 -> 4.05 -> 4.14`), and jumps frontal `F4` EEG peak latency from **`5 ms` (`v_c >= 10`) to `80 ms` (`v_c <= 5.0`)**; `600`-step adaptation at `v_c=2.5` recovers `AccT` (`0.836 -> 0.863`).
- **Exp 1C (Virtual Cortical Lesions — `512` ep, Double Dissociation)**:
  - `Intact`: Active `AccT=0.830, Hit12=0.594` | Forced `Probe A = 1.000`
  - `Ventral rTCI [31]` (**Visual Agnosia**): **Spares `Hit12=0.609`**, collapses `AccT=0.496` & `Probe A=0.492`
  - `Dorsal rPCIP+rPCS [14,16]` (**Optic Ataxia**): Drops `Hit12=0.396`, **spares `Probe A=1.000`**
  - `Oculomotor rFEF [7]` (**Oculomotor Apraxia**): Drops `Hit12=0.000`, **spares `Probe A=1.000`**
  - `Executive rPFCDL [18]`: `AccT=0.604, Hit12=0.326, Probe A=0.578`
  - `Primary Visual rV1 [35]`: `AccT=0.496, Hit12=0.125, Probe A=0.516`
  - Silencing `rV2+rPCIP` (`Hit12=0.375`): `500`-step `plastic_var_conn_recovery` reaches `Hit12=0.574` vs `0.523` for fixed-connectome recovery.
- **Exp 1D (`76`-Region Bilateral Contralateral Neglect, `512` ep)**: `Intact` exhibits left-hemifield exploration bias (`Left Hit12=0.289, Right Hit12=0.037, Mean Gaze X=-0.556`) with symmetric bilateral `PO8/PO7` contralateral N2pc (`+0.0328` left targets, `+0.0368` right targets). `Right_Dorsal_Lesion` produces contralesional left neglect (`Left Hit12: 0.289 -> 0.066`), shifts mean gaze rightward (`-0.556 -> +0.005`), and collapses left-target `PO8-PO7` lateralization (`+0.0328 -> +0.0035`) while amplifying right-target lateralization (`+0.0605`). `Left_Dorsal_Lesion` zeroes right-hemifield foveation (`0.000`) and shifts gaze further leftward (`-0.617`).

---

## 12. Empirical Human Task-fMRI Forward Modeling & Round-2 Extensions (`ds003500` & `ds000119`)

To evaluate `CT-MHSA` directly against human OpenNeuro fMRI, RT, clinical ADHD, eye-tracking, and developmental cohorts, the empirical bridge spans [model.py](vbjax/app/visual_search/model.py), [train.py](vbjax/app/visual_search/train.py), [empirical_bridge.py](vbjax/app/visual_search/empirical_bridge.py), [schaefer100_connectome.py](vbjax/app/visual_search/schaefer100_connectome.py), [fit_ds003500.py](vbjax/app/visual_search/fit_ds003500.py), [fit_ds000119.py](vbjax/app/visual_search/fit_ds000119.py), and [run_next_experiments.py](vbjax/app/visual_search/run_next_experiments.py).

### 12.1 Synaptic/Firing/Plasticity BOLD Drive (`compute_bold_drive(..., mode="metabolic")`)
In [forward_monitors.py](vbjax/app/visual_search/forward_monitors.py), continuous Balloon-Windkessel hemodynamics are **not** driven by scalar memory surprise alone; `mode="metabolic"` combines smoothed-norm synaptic drive (`25%`), baseline-referenced recurrent firing (`50%`), and Hebbian fast-weight update norm $\Delta M$ (`25%`):
$$d_{\text{BOLD}}(t, n) = \frac{0.25\,\|\tilde{x}_{t,n}\|_2 + 0.50\,\|\widetilde{y_{t,n} - 0.5\,\bar{y}_n}\|_2 + 0.25 \sum_{h=0}^{H-1} \|\Delta M_{t,n}^h\|_F}{\sqrt{d_{\text{model}}}}, \qquad u^{\text{BOLD}}_{t,n} = 1.2 \tanh(d_{\text{BOLD}}(t,n)) \in [0, 1.2).$$

### 12.2 Scanner-Continuous BOLD, Resolvent Diffusion, & Tonic Set Maintenance ([empirical_bridge.py](vbjax/app/visual_search/empirical_bridge.py))
- **Connectome SAR Resolvent & Tonic Blocks (`simulate_continuous_run_bold`)**: Symmetric degree-normalized effective connectivity $\tilde{C} = D_{\text{floor}}^{-1/2} C_{\text{sym}} D_{\text{floor}}^{-1/2}$ (`deg_floor=1.0` default for CoCoMac-76; `1e-3` for Schaefer-100) diffuses intrinsic Ornstein-Uhlenbeck noise via truncated Neumann series $R_{\text{net}} = \sum_{k=0}^{r} g_{\text{sar}}^k \tilde{C}^k$ (`resolvent_order` `2` or `3`) and mixes task drives ($0.85\,u + 0.15\,u\,\tilde{C}^\top$). Intra-block ITIs hold sustained prefrontal/attentional set drives (`block_schedule_idx`, `tonic_drives_76`) smoothed over `drive_tau_s` (`1.2–1.8 s`), eliminating artificial inter-trial drop-to-rest oscillation.
- **Matched Spectral Filtering & Differentiable GLM (`apply_matched_bold_filter`, `glm_betas_jax`)**: Simulated BOLD is downsampled at scanner TR (`3.0 s` for `ds003500`, `1.5 s` for `ds000119`), filtered via $F = I - Q Q^\top$ (`0.0039 Hz` matching `quasiraw` rather than `0.01 Hz` `preproc`, which wipes out slow `ANTI > VGS` block variance), z-scored per ROI, and regressed against exact SPM-HRF BIDS design matrices (`glm_betas_jax`). `compute_split_glm_metrics` and `masked_vec_cosine` separate the `13` early visual ROIs from the `87` non-visual (`nonvis`) and frontoparietal executive (`exec_all`) ROIs to prevent `9`-vs-`1` visual-load leverage (`r = +0.880` for pure HRF boxcar on `vis`) from masking non-visual deficits.
- **Differentiable Hazard RT (`predict_differentiable_rt`)**: Expected reaction time weights step survival by sigmoid stopping hazard $h_t = \sigma((\max_c p_{t,c} - \text{thresh}) / \text{temp})$ across fixations.

### 12.3 Native Human HCP `Schaefer-100`, Dorsal Salience-IOR, & Subcortical Race Extensions
- **Native `Schaefer-100` (`atlas_mode="schaefer100"`, [schaefer100_connectome.py](vbjax/app/visual_search/schaefer100_connectome.py))**: Maps ENIGMA HCP (`n=207`) structural connectivity from `7Networks` to `17Networks` order with verified `0.0 mm` centroid correspondence (`P_100 = I_100`, `2,214` structural edges including `542` inter-hemispheric callosal edges vs. CoCoMac-76's `38`). Using `symmetric_motor=True` gives opponent saccade parity (`ds000119`); on balanced `3x3` arrays (`ds003500` Exp 4), `symmetric_motor=False` prevents L/R `FEF` antisymmetry cancellation.
- **Active IOR & Dorsal Salience-IOR Priority Routing ([model.py](vbjax/app/visual_search/model.py), [train.py](vbjax/app/visual_search/train.py))**: `periph_forward` attenuates visited locations by $\max(1 - \text{ior}\cdot \text{visited}, 0)$ prior to pooling; when `ior_suppression > 0` in `make_rollout`, a zero-oracle `16x16` retinotopic contrast map attenuated by cumulative Posner IOR (`exp(-10 d^2)`) and modulated by `FEF` bias routes multi-saccade trajectories cleanly across distinct array items without chaining open-loop `delta` drift.
- **Cortical Drift Noise & Subcortical SC Race**: Step-level Gaussian noise (`cortical_noise_std` via `noise_key`) slows perceptual deliberation cleanly, while Exp 3A couples a fast `V1 -> Superior Colliculus` onset capture against proactive `PFCDL` suppression and reactive `dACC` (`CCA`) midline-crossing correction.

### 12.4 Summary of Empirical Fit Benchmarks (`ds003500` & `ds000119`, Round 1 & Round 2)
Unit tests (`pytest -v vbjax/tests/test_empirical_fitting.py vbjax/tests/test_next_experiments.py`) pass `6/6`. Key held-out `Test` metrics vs. empirical noise ceilings:

| Dataset & Configuration | Behavioral Highlight | `Test FC r` | `All-100 GLM r` | `NonVis-87 GLM r` (`Exec`) | Key Mechanistic Result |
|---|---|---:|---:|---:|---|
| **`ds003500` Round-1 `arm3` (`CoCoMac-76`)** | `Feat9=1.000`, `Conj9=0.621` (`+214ms`) | `+0.345` (`P_adapt +0.371`) | `A>S +0.735`, `NG>G +0.553` | `A>S +0.198`, `NG>G +0.401` | Strict `s_new=0` collapses `Feat1=0.469` |
| **`ds003500` Exp 1 (`NonVis-FT` + Tonic)** | Preserved (`Feat9=0.984, Conj9=0.660`) | **`+0.357`** | `A>S +0.741`, `NG>G +0.622` | `A>S +0.349`, `NG>G +0.542` (`+0.500`) | Cuts visual reliance; lifts `nonvis_87` |
| **`ds003500` Exp 2 (`HCP Schaefer-100`)** | `s_new=0`: `Feat1=1.00, Feat9NoGo=0.99` | `+0.226` (`s_new=0.2: +0.219`) | `A>S +0.507`, `NG>G +0.365` | `A>S +0.234`, `NG>G +0.193` | **Rescues strict anatomy `s_new=0.0`** |
| **`ds003500` Exp 3B (`2D ADHD Grid`)** | `Conj9 RT: 0.789s -> 0.976s`, `fp: 0 -> 0.23` | — | — | — | Fixes 1D gain RT speedup inversion |
| **`ds003500` Exp 4 (`16x16` IOR `4/7-Sac`)** | `Slots: 2.00 -> 4.80 -> 7.54/9`; `NoGo9=0.660` | `+0.333 / +0.326` | `NG>G +0.563 / +0.553` | `NG>G +0.438 / +0.420` | Unlocks scan; needs target-found WM latch |
| **`ds000119` Round-1 `arm3` (`CoCoMac-76`)** | `VGS=0.746`, `ANTI=0.727` (`EC=0.020`) | `+0.382` (`P_adapt +0.433`) | `T>F +0.602`, `A>V +0.431` | `T>F +0.525`, `A>V +0.470` (`+0.522`) | `0.01 Hz` `preproc` wipes out `A>V` (`-0.016`) |
| **`ds000119` Exp 1 (`Tonic + 8-Sched + FT`)** | Preserved (`VGS=0.730`, `ANTI=0.656`) | **`+0.397`** | `T>F +0.668`, `A>V +0.537` | **`T>F +0.626`, `A>V +0.614` (`+0.641`)** | Trace `diff_std 0.726->0.412, r=+0.351` |
| **`ds000119` Exp 2 (`HCP Schaefer-100`)** | `s_new=0`: `ANTI=0.65`; `s_new=0.2`: `0.73` | `+0.197 / +0.185` | `T>F +0.304`, `A>V +0.212` | `A>V +0.276` | `SPL->FEF` learned zero-shot (`SNR 1.71`) |
| **`ds000119` Exp 3A (`SC Race + dACC Age`)** | `ANTI: 0.268->0.660`, **`EC: 0.377->0.031`** | — | — | — | Captures child-to-adult self-corrections |

---

## 13. Non-Verbal Foveal Stream Fitting (`ds000116` Oddball EEG-fMRI & `ds000148` Figural 2-Back)

To evaluate persistent fast-weight context updating (`M`), EEG dipole generation, and prefrontal working-memory slot gating without language modules or overt eye movements, we implemented continuous-stream training and held-out evaluation harnesses (`fit_ds000116.py`, `fit_ds000148.py`, `run_oddball_nback_experiments.py`, plus `_readout_step_logits` / `make_stream_rollout` in `train.py` and `build_custom_eeg_leadfield` / `build_schaefer100_eeg_leadfield` / `compute_erp_dipole` in `forward_monitors.py`) paired with subject-stratified empirical bundles in `/mnt/tngark/open_fmind/`.

### 13.1 Core Algorithmic Additions (`train.py`, `forward_monitors.py`, `fit_ds000116.py`, `fit_ds000148.py`)

* **Continuous Stream Rollout (`make_stream_rollout`)**: Persists fast associative weights `M` across sequential foveal trials and resting ITIs with exact `0.05 s` zero-drift HRF subsampling (`TR = 2.0 s` in `ds000116`, `TR = 1.8 s` in `ds000148`).
* **`ds000116` Multimodal EEG+fMRI Calibrations**:
  1. Anchoring epoch EEG subtraction on the **preceding trial's blank tail `[550..600 ms)`** prevents `V1` sensory cancellation caused by `[0..20 ms)` baseline subtraction.
  2. Outward cortical normal alignment (`0.5*orient_out + 0.5*radial`) paired with unilateral response asymmetry (`symmetric_motor=False`) captures empirical `Test` Left-Parietal+ / Right-Frontal- P300 dipole topography.
  3. Separating Stage-2 OU-noise `FC` (`sigma=0.075`) from noise-free expected BOLD GLM traces while freezing behavioral decision heads prevents noise-seed overfitting.
* **`ds000148` Figural 2-Back Slot Gating & Sparse Prior**:
  1. Strictly luminance-equated `8`-figure streams (`FIGURES_8_EQUATED`) paired with alternating `PFCDL` `t%2` parity slots (`slot="pfc_2slot", timescale="hierarchical", topdown=True`) and an RMS-normalized 2-layer cortical comparator (`init_nback_comparator` / `apply_nback_comparator`).
  2. Retaining a sparse anatomical prior (`prior_new_mean = -6.5`, `exp(-6.5) = 0.0015`) is mandatory in Stage 1 to prevent inter-regional crosstalk from smearing `t-2` vs `t-1` traces (denser `-3.8` collapsed to `Hit = 0.000`).

### 13.2 Held-Out Experimental Summary (`Exps 1–5`, GPU `g3` + `9/9` Unit Tests Passing)

| Experiment / Model Arm | Behavior (`Hit`, `FA`, `d'`, `RT`) | EEG (`34`-ch CAR) | `Test FC` (`r`, `r1`, `effR`) | Held-Out Non-Visual BOLD `r` | Key Insight / Tradeoff |
| --- | --- | --- | :---: | --- | --- |
| **`ds000116` Exp 1 (`Arm 1.0` `Reset M=0`)** | `1.000 / 0.000 / 4.653 / 0.221s` | `Topo +0.124, PZ -0.649` | `+0.230 (0.316, 20.6)` | `NV-87 +0.056 (Exec +0.089)` | Flat `||Delta M||_F = 0.03339` across standard train lengths |
| **`ds000116` Exp 1 (`Arm 1.2` `Joint EEG+BOLD`)** | `1.000 / 0.000 / 4.653 / 0.251s` | **`Topo +0.629, PZ +0.753`** | `+0.239 (0.299, 21.6)` | **`NV-87 +0.178 (Preproc +0.163)`** | Double dissociation (`Exp 2`): P300 is firing-driven (`+0.599`), NonVis BOLD requires surprise (`-0.007` firing-only) |
| **`ds000116` Exp 2 (`Size-Equated Zero-Shot`)** | `1.000 / 0.000 / 4.653 / 0.270s` | **`Topo +0.696, PZ +0.744`** | `+0.242` | **`NV-87 +0.243 (vis +0.169)`** | Rarity (`20% vs 80%`) on pixel-identical stimuli boosts `||Delta M||_F` (`+0.00441..+0.00500`) |
| **`ds000116` Exp 4 (`Schaefer-100, s_new=0.20`)** | `1.000 / 0.000 / 4.653 / 0.223s` | `Topo +0.536,` **`PZ +0.834`** | `+0.238 (0.122, 56.2)` | **`NV-87 +0.644 (Exec +0.527)`** | Native human atlas `4x` boosts oddball NonVis GLM (`r_vis_13` quasiraw stays `-0.233`, preproc `+0.180`) |
| **`ds000148` Exp 3 (`Arm 3.1` `Flat Stream`)** | `Hit 0.081, LureFA 0.508, d'_lure -1.420` | — | **`+0.263 (0.266, 24.2)`** | `TD NV-87 +0.520, LD +0.199` | Unstructured `M` suffers 1-back familiarity capture |
| **`ds000148` Exp 3 (`Arm 3.2` `PFCDL 2-Slot`)** | **`Hit 1.000, LureFA 0.000, d'_lure +4.653`** | — | `+0.169 (0.575, 8.79)` | **`TD NV-87 +0.634, LD +0.724 (Exec +0.764)`** | Slot gating resolves lures cleanly; raises `r1_frac` synchrony |
| **`ds000148` Exp 4 (`Schaefer-100, s_new=0.20`)** | `Hit 0.960, LureFA 0.000, DistFA 0.102` | — | `+0.116 (0.823, 3.40)` | **`TD NV-87 +0.690 (Exec +0.752), LD +0.668 (+0.706)`** | Top non-visual & executive GLM; `CoCoMac-76` retains higher `FC` (`+0.230`) |
| **`ds000148` Exp 5 (`sg=0.65, noise=0.12`)** | **`LureFA 0.103`** (`d'_lure 3.479, Eff 2.270`) | — | — | Empirical `n=49`: `High RPM -31.3% LureFA` | Reproduces human `LureFA = 0.1012` & Neubauer-Fink efficiency trade-off |





