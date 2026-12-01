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

