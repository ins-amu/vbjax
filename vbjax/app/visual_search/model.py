"""Whole-brain CT-MHSA visual search agent with variational positive connectome.

Architecture notes:
- Core microcircuit uses vbjax.ct_mhsa with 2026-paper conventions:
  per-region learned (W_Q, W_Y) + frozen random (W_K, W_V), error-gated
  delta_rule=1, normalized phi(k)/phi(q), and physiological conduction delays.
- Artificial V1<->PFC and V1->FEF shortcuts are deleted; connectivity is a
  per-episode reparameterized Log-Normal positive matrix C_batch >= 0 over the
  38-region Right Hemisphere TVB connectome with an analytic KL shrinkage prior.
- Two-stream retina (high-acuity 24x24 fovea + 8x8 coordinate-augmented coarse
  periphery) injects into rV1 (idx=35), eye position into rPCIP (idx=14), and
  task cue into rPFCDL (idx=18). Readouts map rFEF (idx=7) -> saccade mean,
  concat(rTCI (idx=31), rPFCDL (idx=18)) -> 2-class orientation logits, and
  rCCA (idx=3) -> critic value.
"""

import os
import pickle
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
import jax
import jax.numpy as np
import numpy as onp
import optax

from vbjax.ct_mhsa import (
    CTMHSAParams,
    Hyperparameters,
    NetworkState,
    init_ct_mhsa,
    layer_norm,
    mhsa_step,
    network_coupling,
)
from vbjax.coupling import make_delay_helper


# Right Hemisphere Region Indices (0..37) from centres.txt
IDX_R_CCA = 3     # rCCA (Anterior Cingulate Cortex -> Critic Value)
IDX_R_FEF = 7     # rFEF (Frontal Eye Field -> Saccade Actor)
IDX_R_PCIP = 14   # rPCIP (Intraparietal Sulcus -> Position / Priority)
IDX_R_PFC = 18    # rPFCDL (Dorsolateral PFC -> Task Context & Decision)
IDX_R_TCI = 31    # rTCI (Inferior Temporal Cortex -> Ventral Object/Orientation Stream)
IDX_R_V1 = 35     # rV1 (Primary Visual Cortex -> Two-Stream Visual Input)


class VisualSearchHyperparameters(NamedTuple):
    mhsa: Hyperparameters
    patch_size: int = 24
    periph_grid: int = 8
    n_tasks: int = 6
    n_classes: int = 2
    fovea_channels: Tuple[int, int] = (16, 32)
    periph_channels: int = 32
    coupling_g: float = 0.7
    saccade_max_step: float = 1.35
    prior_anat_std: float = 0.25
    allow_new_pos_edges: bool = True
    prior_new_mean: float = -6.5
    prior_new_std: float = 0.5
    freeze_kv: bool = True
    use_topdown_gain: bool = False
    action_mode: str = "delta"


def default_visual_search_hp(**overrides) -> VisualSearchHyperparameters:
    """Create default VisualSearchHyperparameters with paper-core microcircuit."""
    mhsa_overrides = {}
    vs_overrides = {}
    mhsa_fields = set(Hyperparameters._fields)
    for k, v in overrides.items():
        if k in mhsa_fields:
            mhsa_overrides[k] = v
        else:
            vs_overrides[k] = v

    mhsa_defaults = dict(
        n_regions=38,
        n_heads=2,
        d_k=32,
        d_v=32,
        d_model=64,
        lam=0.40,
        leak=0.05,
        act="relu",
        use_block_residual=True,
        use_ln=False,
        sigma_a=0.0,
        delta_rule=1,
        dt=5.0,
        v_c=10.0,
        steps_per_token=10,
        per_region_weights=True,
        norm_kq=True,
    )
    mhsa_defaults.update(mhsa_overrides)
    mhsa_hp = Hyperparameters(**mhsa_defaults)
    return VisualSearchHyperparameters(mhsa=mhsa_hp, **vs_overrides)


class VisualSearchParams(NamedTuple):
    core: CTMHSAParams
    # Variational positive connectome parameters (log-normal reparameterization)
    conn_mu: jax.Array
    conn_logvar: jax.Array
    # Foveal CNN (24x24x3 -> d_model)
    fovea_conv1_w: jax.Array
    fovea_conv1_b: jax.Array
    fovea_conv2_w: jax.Array
    fovea_conv2_b: jax.Array
    fovea_out_w: jax.Array
    fovea_out_b: jax.Array
    fovea_ln_gamma: jax.Array
    fovea_ln_beta: jax.Array
    # Coarse peripheral encoder (8x8x15 PointNet -> d_model)
    periph_conv_w: jax.Array
    periph_conv_b: jax.Array
    periph_out_w: jax.Array
    periph_out_b: jax.Array
    periph_ln_gamma: jax.Array
    periph_ln_beta: jax.Array
    # Embeddings & cortical readout heads
    pos_embed_w: jax.Array
    pos_embed_b: jax.Array
    task_embed: jax.Array
    head_answer_w: jax.Array
    head_answer_b: jax.Array
    head_saccade_w: jax.Array
    head_saccade_b: jax.Array
    saccade_log_std: jax.Array
    head_value_w: jax.Array
    head_value_b: jax.Array
    # Top-down task->sensory gain modulation & discrete 8x8 priority head
    cue_fovea_w: jax.Array
    cue_fovea_b: jax.Array
    cue_periph_w: jax.Array
    cue_periph_b: jax.Array
    head_priority_w: jax.Array
    head_priority_b: jax.Array


def load_right_connectome(
    n_regions: int = 38,
) -> Tuple[jax.Array, jax.Array, List[str]]:
    """Load the Right-Hemisphere connectome weights (spectral-radius normalized),
    tract lengths (mm), and region names without artificial shortcuts."""
    base_dir = os.path.dirname(__file__)
    weights_raw = onp.loadtxt(os.path.join(base_dir, "weights.txt"))[:n_regions, :n_regions]
    lengths_raw = onp.loadtxt(os.path.join(base_dir, "tract_lengths.txt"))[:n_regions, :n_regions]
    with open(os.path.join(base_dir, "centres.txt"), "r") as f:
        names = [line.strip().split()[0] for line in f.readlines()[:n_regions]]

    rho = float(onp.max(onp.abs(onp.linalg.eigvals(weights_raw))))
    c_anat = (weights_raw / (rho + 1e-8)).astype(onp.float32)
    lengths = lengths_raw.astype(onp.float32)
    return jax.device_put(c_anat), jax.device_put(lengths), names


def make_causal_lags(
    lengths: jax.Array, hp: Hyperparameters
) -> Tuple[jax.Array, int]:
    """Compute causal integer tract lags (>= 1 micro-step) and ring buffer size."""
    dummy_w = np.zeros_like(lengths)
    dh = make_delay_helper(dummy_w, lengths, dt=hp.dt, v_c=hp.v_c)
    lags = np.maximum(dh.lags, 1)
    max_lag = int(onp.max(onp.asarray(lags))) + 1
    return lags, max_lag


def make_fresh_state(
    state_proto: NetworkState, batch_size: int
) -> NetworkState:
    """Create a zeroed NetworkState for a given batch size."""
    _, N, H, Dv, Dk = state_proto.M.shape
    D = state_proto.y_prev.shape[-1] if state_proto.y_prev is not None else Dk
    M = np.zeros((batch_size, N, H, Dv, Dk), dtype=np.float32)
    y_prev = np.zeros((batch_size, N, D), dtype=np.float32)
    history = None
    if state_proto.history is not None:
        L_max = state_proto.history.shape[0]
        history = np.zeros((L_max, batch_size, N, D), dtype=np.float32)
    return NetworkState(M=M, history=history, step=0, y_prev=y_prev)


def init_visual_search(
    hp: VisualSearchHyperparameters,
    key: jax.Array,
    connectome_weights: Optional[jax.Array] = None,
    connectome_lengths: Optional[jax.Array] = None,
) -> Tuple[VisualSearchParams, NetworkState, Optional[jax.Array]]:
    """Initialize parameters, state prototype, and causal tract lags."""
    if connectome_weights is None or connectome_lengths is None:
        c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
    else:
        c_anat = connectome_weights
        lengths = connectome_lengths

    keys = jax.random.split(key, 18)
    k_core = keys[0]

    core_params, core_state, _ = init_ct_mhsa(
        hp.mhsa,
        key=k_core,
        batch_size=1,
        initial_c=c_anat,
        lengths=None,
    )

    lags, max_lag = make_causal_lags(lengths, hp.mhsa)
    history = np.zeros((max_lag, 1, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=np.float32)
    core_state = core_state._replace(history=history)

    # Variational connectome parameters initialized at prior mean & small std
    N = hp.mhsa.n_regions
    m_anat = (c_anat > 0).astype(np.float32)
    m_new = (1.0 - np.eye(N, dtype=np.float32)) * (1.0 - m_anat)
    conn_mu = m_new * hp.prior_new_mean
    conn_logvar = np.full((N, N), np.log(0.05 ** 2), dtype=np.float32)

    def init_dense(k, n_in, n_out, scale=1.0):
        lim = np.sqrt(6.0 / (n_in + n_out)) * scale
        return jax.random.uniform(k, (n_in, n_out), minval=-lim, maxval=lim), np.zeros((n_out,), dtype=np.float32)

    def init_conv(k, k_h, k_w, c_in, c_out):
        lim = np.sqrt(6.0 / (c_in * k_h * k_w + c_out))
        return jax.random.uniform(k, (k_h, k_w, c_in, c_out), minval=-lim, maxval=lim), np.zeros((c_out,), dtype=np.float32)

    c1, c2 = hp.fovea_channels
    fc1_w, fc1_b = init_conv(keys[1], 3, 3, 3, c1)
    fc2_w, fc2_b = init_conv(keys[2], 3, 3, c1, c2)
    fo_w, fo_b = init_dense(keys[3], c2 * 4, hp.mhsa.d_model)
    f_ln_g = np.ones((hp.mhsa.d_model,), dtype=np.float32)
    f_ln_b = np.zeros((hp.mhsa.d_model,), dtype=np.float32)

    pc_w, pc_b = init_conv(keys[4], 1, 1, 15, hp.periph_channels)
    po_w, po_b = init_dense(keys[5], 2 * hp.periph_channels, hp.mhsa.d_model)
    p_ln_g = np.ones((hp.mhsa.d_model,), dtype=np.float32)
    p_ln_b = np.zeros((hp.mhsa.d_model,), dtype=np.float32)

    pe_w, pe_b = init_dense(keys[6], 2, hp.mhsa.d_model)
    task_embed = jax.random.normal(keys[7], (hp.n_tasks, hp.mhsa.d_model), dtype=np.float32) * 0.15

    ha_w, ha_b = init_dense(keys[8], 2 * hp.mhsa.d_model, hp.n_classes, scale=0.1)
    hs_w, hs_b = init_dense(keys[9], hp.mhsa.d_model, 2, scale=0.05)
    saccade_log_std = np.full((2,), np.log(0.40), dtype=np.float32)
    hv_w, hv_b = init_dense(keys[10], hp.mhsa.d_model, 1, scale=0.1)
    cf_w, cf_b = init_dense(keys[11], hp.mhsa.d_model, c2, scale=0.2)
    cp_w, cp_b = init_dense(keys[12], hp.mhsa.d_model, hp.periph_channels, scale=0.2)
    hpri_w, hpri_b = init_dense(
        keys[13], 2 * hp.mhsa.d_model, hp.periph_grid * hp.periph_grid, scale=0.1
    )

    params = VisualSearchParams(
        core=core_params,
        conn_mu=conn_mu,
        conn_logvar=conn_logvar,
        fovea_conv1_w=fc1_w,
        fovea_conv1_b=fc1_b,
        fovea_conv2_w=fc2_w,
        fovea_conv2_b=fc2_b,
        fovea_out_w=fo_w,
        fovea_out_b=fo_b,
        fovea_ln_gamma=f_ln_g,
        fovea_ln_beta=f_ln_b,
        periph_conv_w=pc_w,
        periph_conv_b=pc_b,
        periph_out_w=po_w,
        periph_out_b=po_b,
        periph_ln_gamma=p_ln_g,
        periph_ln_beta=p_ln_b,
        pos_embed_w=pe_w,
        pos_embed_b=pe_b,
        task_embed=task_embed,
        head_answer_w=ha_w,
        head_answer_b=ha_b,
        head_saccade_w=hs_w,
        head_saccade_b=hs_b,
        saccade_log_std=saccade_log_std,
        head_value_w=hv_w,
        head_value_b=hv_b,
        cue_fovea_w=cf_w,
        cue_fovea_b=cf_b,
        cue_periph_w=cp_w,
        cue_periph_b=cp_b,
        head_priority_w=hpri_w,
        head_priority_b=hpri_b,
    )
    return params, core_state, lags


def make_trainable_mask(
    params: VisualSearchParams, hp: Optional[VisualSearchHyperparameters] = None
) -> VisualSearchParams:
    """Boolean PyTree mask respecting freeze_kv, use_topdown_gain, and action_mode."""
    true_tree = jax.tree_util.tree_map(lambda _: True, params)
    learn_kv = False if (hp is None or hp.freeze_kv) else True
    use_td = bool(hp is not None and hp.use_topdown_gain)
    use_grid = bool(hp is not None and hp.action_mode == "grid64")
    core_mask = params.core._replace(
        W_Q=True,
        W_K=learn_kv,
        W_V=learn_kv,
        W_Y=True,
        C=False,
        A=False,
        ln_gamma=False,
        ln_beta=False,
    )
    return true_tree._replace(
        core=core_mask,
        cue_fovea_w=use_td,
        cue_fovea_b=use_td,
        cue_periph_w=use_td,
        cue_periph_b=use_td,
        head_priority_w=use_grid,
        head_priority_b=use_grid,
        head_saccade_w=not use_grid,
        head_saccade_b=not use_grid,
        saccade_log_std=not use_grid,
    )


def make_optimizer(
    params: VisualSearchParams,
    learning_rate: Any,
    grad_clip: float = 1.0,
    hp: Optional[VisualSearchHyperparameters] = None,
) -> optax.GradientTransformation:
    """Create optimizer that strictly zeroes frozen core/unused leaves before clipping."""
    train_mask = make_trainable_mask(params, hp=hp)
    freeze_mask = jax.tree_util.tree_map(lambda m: not m, train_mask)
    return optax.chain(
        optax.masked(optax.set_to_zero(), freeze_mask),
        optax.clip_by_global_norm(grad_clip),
        optax.masked(optax.adam(learning_rate=learning_rate), train_mask),
    )


def sample_connectome(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    key: Optional[jax.Array],
    batch_size: int,
    deterministic: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Sample positive per-episode connectomes C_batch >= 0 and compute KL(q || p)."""
    N = params.core.C.shape[0]
    m_anat = (params.core.C > 0).astype(np.float32)
    m_new = (
        (1.0 - np.eye(N, dtype=np.float32)) * (1.0 - m_anat)
        if hp.allow_new_pos_edges
        else np.zeros((N, N), dtype=np.float32)
    )
    active_mask = m_anat + m_new

    logvar = np.clip(params.conn_logvar, -12.0, 2.0)
    var = np.exp(logvar)
    std = np.sqrt(var)

    mu_0 = m_new * hp.prior_new_mean
    var_0 = (
        m_anat * (hp.prior_anat_std ** 2)
        + m_new * (hp.prior_new_std ** 2)
        + (1.0 - active_mask) * 1.0
    )

    kl_per_edge = 0.5 * (
        (var + (params.conn_mu - mu_0) ** 2) / var_0
        - 1.0
        - logvar
        + np.log(var_0)
    )
    kl_total = np.sum(kl_per_edge * active_mask)

    if deterministic or key is None:
        z = np.broadcast_to(params.conn_mu[None, :, :], (batch_size, N, N))
    else:
        eps = jax.random.normal(key, (batch_size, N, N))
        z = params.conn_mu[None, :, :] + std[None, :, :] * eps

    # Strictly positive multiplicative/additive reparameterization
    c_batch = hp.coupling_g * (
        params.core.C[None, :, :] * np.exp(np.clip(z, -10.0, 4.0)) * m_anat[None, :, :]
        + np.exp(np.clip(z, -12.0, 2.0)) * m_new[None, :, :]
    )
    return c_batch, kl_total


def summarize_connectome_posterior(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    region_names: List[str],
    top_k: int = 10,
) -> Dict[str, Any]:
    """Summarize variational connectome modifications & posterior certainty SNR."""
    c_anat = onp.asarray(params.core.C)
    mu = onp.asarray(params.conn_mu)
    logvar = onp.clip(onp.asarray(params.conn_logvar), -12.0, 2.0)
    std = onp.exp(0.5 * logvar)
    N = c_anat.shape[0]

    m_anat = c_anat > 0
    m_new = (~onp.eye(N, dtype=bool)) & (~m_anat)

    anat_rows = []
    for i in range(N):
        for j in range(N):
            if m_anat[i, j]:
                snr = abs(mu[i, j] - 0.0) / (std[i, j] + 1e-8)
                med_mult = float(onp.exp(mu[i, j]))
                lo_mult = float(onp.exp(mu[i, j] - 1.96 * std[i, j]))
                hi_mult = float(onp.exp(mu[i, j] + 1.96 * std[i, j]))
                anat_rows.append(
                    {
                        "src": region_names[j],
                        "dst": region_names[i],
                        "c_anat": float(c_anat[i, j]),
                        "mu": float(mu[i, j]),
                        "std": float(std[i, j]),
                        "snr": float(snr),
                        "med_mult": med_mult,
                        "ci95_mult": (lo_mult, hi_mult),
                        "med_eff": float(hp.coupling_g * c_anat[i, j] * med_mult),
                    }
                )
    anat_rows.sort(key=lambda r: r["snr"], reverse=True)

    new_rows = []
    if hp.allow_new_pos_edges:
        for i in range(N):
            for j in range(N):
                if m_new[i, j]:
                    snr = abs(mu[i, j] - hp.prior_new_mean) / (std[i, j] + 1e-8)
                    med_w = float(hp.coupling_g * onp.exp(mu[i, j]))
                    lo_w = float(hp.coupling_g * onp.exp(mu[i, j] - 1.96 * std[i, j]))
                    hi_w = float(hp.coupling_g * onp.exp(mu[i, j] + 1.96 * std[i, j]))
                    new_rows.append(
                        {
                            "src": region_names[j],
                            "dst": region_names[i],
                            "mu": float(mu[i, j]),
                            "std": float(std[i, j]),
                            "snr": float(snr),
                            "med_weight": med_w,
                            "ci95_weight": (lo_w, hi_w),
                        }
                    )
        new_rows.sort(key=lambda r: r["snr"], reverse=True)

    return {
        "top_modified_anatomical": anat_rows[:top_k],
        "top_new_positive_edges": new_rows[:top_k],
        "mean_anat_snr": float(onp.mean([r["snr"] for r in anat_rows])) if anat_rows else 0.0,
        "max_anat_snr": float(anat_rows[0]["snr"]) if anat_rows else 0.0,
        "mean_new_snr": float(onp.mean([r["snr"] for r in new_rows])) if new_rows else 0.0,
        "max_new_snr": float(new_rows[0]["snr"]) if new_rows else 0.0,
    }


def extract_patches(
    images: jax.Array, positions: jax.Array, patch_size: int = 24
) -> jax.Array:
    """Extract (B, patch_size, patch_size, C) foveal patches at pos in [-1, 1]."""
    B, H, W, C = images.shape
    coords = (positions + 1.0) / 2.0 * np.array([W, H], dtype=np.float32)
    start_x = np.clip(np.floor(coords[:, 0] - patch_size // 2).astype(np.int32), 0, W - patch_size)
    start_y = np.clip(np.floor(coords[:, 1] - patch_size // 2).astype(np.int32), 0, H - patch_size)

    def get_slice(img, sx, sy):
        return jax.lax.dynamic_slice(img, (sy, sx, 0), (patch_size, patch_size, C))

    return jax.vmap(get_slice)(images, start_x, start_y)


def spatial_softmax(features: jax.Array) -> jax.Array:
    """Compute per-channel expected (x, y) coordinates in [-1, 1]."""
    B, H, W, C = features.shape
    y_grid, x_grid = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    y_grid = (y_grid / (H - 1 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    x_grid = (x_grid / (W - 1 + 1e-6) * 2.0 - 1.0).astype(np.float32)

    probs = jax.nn.softmax(features.reshape(B, H * W, C), axis=1)
    expected_x = np.sum(probs * x_grid.reshape(1, -1, 1), axis=1)
    expected_y = np.sum(probs * y_grid.reshape(1, -1, 1), axis=1)
    return np.concatenate([expected_x, expected_y], axis=-1)


def fovea_forward(
    params: VisualSearchParams,
    patches: jax.Array,
    task_feat: Optional[jax.Array] = None,
    use_topdown_gain: bool = False,
) -> jax.Array:
    """High-acuity foveal encoder preserving spatial coords + channel presence.

    Empty black patches produce exact zero output so LayerNorm bias cannot
    inject spurious noise into rV1 during empty fixations.
    """
    patch_presence = np.clip(np.mean(patches, axis=(1, 2, 3)) * 20.0, 0.0, 1.0)[:, None]
    x = jax.lax.conv_general_dilated(
        patches,
        params.fovea_conv1_w,
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    x = jax.nn.relu(x + params.fovea_conv1_b)

    # 2x2 max-pool to preserve thin 1-px bar features while halving spatial dims
    B, H, W, C1 = x.shape
    x = x.reshape(B, H // 2, 2, W // 2, 2, C1).max(axis=(2, 4))

    x = jax.lax.conv_general_dilated(
        x,
        params.fovea_conv2_w,
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    x = jax.nn.relu(x + params.fovea_conv2_b)
    if use_topdown_gain and task_feat is not None:
        gain = 1.0 + np.tanh(task_feat @ params.cue_fovea_w + params.cue_fovea_b)
        x = x * gain[:, None, None, :]

    coords = spatial_softmax(x)  # (B, 2*C2)
    chan_max = np.max(x, axis=(1, 2))  # (B, C2)
    chan_mean = np.mean(x, axis=(1, 2))  # (B, C2)
    feat = np.concatenate([coords, chan_max, chan_mean], axis=-1)

    out = feat @ params.fovea_out_w + params.fovea_out_b
    out = layer_norm(out, params.fovea_ln_gamma, params.fovea_ln_beta)
    return patch_presence * np.tanh(out)


def periph_forward(
    params: VisualSearchParams,
    images: jax.Array,
    pos: jax.Array,
    periph_grid: int = 8,
    visited_mask: Optional[jax.Array] = None,
    task_feat: Optional[jax.Array] = None,
    use_topdown_gain: bool = False,
) -> jax.Array:
    """Translation-shared retinotopic PointNet over occupied 8x8 peripheral cells."""
    B, H, W, C = images.shape
    cell_h = H // periph_grid
    cell_w = W // periph_grid
    periph_rgb = images.reshape(B, periph_grid, cell_h, periph_grid, cell_w, C).mean(axis=(2, 4))
    energy = np.sum(periph_rgb, axis=-1, keepdims=True)
    mask = np.clip(energy * 4.0, 0.0, 1.0)
    rgb_unit = periph_rgb / (energy + 1e-5)

    coords_1d = (
        (np.arange(periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5) / float(W)
    ) * 2.0 - 1.0
    gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")  # (8, 8)
    gx_b = np.broadcast_to(gx[None, :, :, None], (B, periph_grid, periph_grid, 1))
    gy_b = np.broadcast_to(gy[None, :, :, None], (B, periph_grid, periph_grid, 1))
    rel_x = (gx[None, :, :] - pos[:, 0, None, None])[..., None]
    rel_y = (gy[None, :, :] - pos[:, 1, None, None])[..., None]
    near_fovea = np.exp(-12.0 * (rel_x ** 2 + rel_y ** 2))
    ior_map = near_fovea if visited_mask is None else np.maximum(near_fovea, visited_mask)

    periph_in = np.concatenate(
        [
            rgb_unit,
            energy,
            rel_x,
            rel_y,
            ior_map,
            rgb_unit * rel_x,
            rgb_unit * rel_y,
            gx_b,
            gy_b,
        ],
        axis=-1,
    )  # (B, 8, 8, 15)
    x = jax.lax.conv_general_dilated(
        periph_in,
        params.periph_conv_w,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    x = jax.nn.relu(x + params.periph_conv_b)
    if use_topdown_gain and task_feat is not None:
        gain = 1.0 + np.tanh(task_feat @ params.cue_periph_w + params.cue_periph_b)
        x = x * gain[:, None, None, :]
    x = x * mask

    mean_occ = np.sum(x, axis=(1, 2)) / (np.sum(mask, axis=(1, 2)) + 1e-5)
    max_occ = np.max(x, axis=(1, 2))
    pooled = np.concatenate([mean_occ, max_occ], axis=-1)

    out = pooled @ params.periph_out_w + params.periph_out_b
    out = layer_norm(out, params.periph_ln_gamma, params.periph_ln_beta)
    return np.tanh(out)


def retina_forward(
    params: VisualSearchParams,
    images: jax.Array,
    patches: jax.Array,
    pos: jax.Array,
    periph_grid: int = 8,
    visited_mask: Optional[jax.Array] = None,
    task_feat: Optional[jax.Array] = None,
    use_topdown_gain: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Two-stream retina returning (vis_fovea, vis_periph), each (B, d_model)."""
    return (
        fovea_forward(
            params, patches, task_feat=task_feat, use_topdown_gain=use_topdown_gain
        ),
        periph_forward(
            params,
            images,
            pos,
            periph_grid=periph_grid,
            visited_mask=visited_mask,
            task_feat=task_feat,
            use_topdown_gain=use_topdown_gain,
        ),
    )


def agent_step(
    params: VisualSearchParams,
    state: NetworkState,
    images: jax.Array,
    patches: jax.Array,
    pos: jax.Array,
    task_idx: jax.Array,
    c_batch: jax.Array,
    lags: Optional[jax.Array],
    hp: VisualSearchHyperparameters,
    visited_mask: Optional[jax.Array] = None,
) -> Tuple[NetworkState, Tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Run one fixation (steps_per_token CT-MHSA settling steps) and return readouts."""
    task_feat = params.task_embed[task_idx]
    vis_fovea, vis_periph = retina_forward(
        params,
        images,
        patches,
        pos,
        periph_grid=hp.periph_grid,
        visited_mask=visited_mask,
        task_feat=task_feat,
        use_topdown_gain=hp.use_topdown_gain,
    )
    pos_feat = 0.35 * np.tanh(pos @ params.pos_embed_w + params.pos_embed_b)

    B = images.shape[0]
    N = params.core.C.shape[0]
    core_input = np.zeros((B, N, hp.mhsa.d_model), dtype=np.float32)
    core_input = core_input.at[:, IDX_R_V1, :].set(vis_fovea + vis_periph)
    core_input = core_input.at[:, IDX_R_PCIP, :].set(pos_feat)
    core_input = core_input.at[:, IDX_R_PFC, :].set(task_feat)

    @jax.checkpoint
    def loop_body(carry, _):
        curr_state, y_prev = carry
        history = curr_state.history
        step = curr_state.step

        if history is not None:
            L_max = history.shape[0]
            idx = (step - 1) % L_max
            history = history.at[idx].set(y_prev)

        raw_x_t = network_coupling(
            y_prev,
            params.core,
            core_input,
            history=history,
            step=step,
            lags=lags,
            c_override=c_batch,
        )
        x_t = 3.0 * np.tanh(raw_x_t / 3.0)
        new_state_m, y, surprise = mhsa_step(params.core, curr_state, x_t, hp.mhsa)
        final_state = new_state_m._replace(history=history, step=step + 1, y_prev=y)
        return (final_state, y), surprise

    y_init = (
        state.y_prev
        if state.y_prev is not None
        else np.zeros((B, N, hp.mhsa.d_model), dtype=np.float32)
    )
    (final_state, final_y), surprise_trace = jax.lax.scan(
        loop_body, (state, y_init), None, length=hp.mhsa.steps_per_token
    )
    # surprise_trace: (K, B, N, H) -> (B, K, N, H)
    surprise_trace = np.transpose(surprise_trace, (1, 0, 2, 3))

    def _norm_vec(v: jax.Array) -> jax.Array:
        m = np.mean(v, axis=-1, keepdims=True)
        s = np.sqrt(np.var(v, axis=-1, keepdims=True) + 1e-5)
        return (v - m) / s

    fef_activity = _norm_vec(final_y[:, IDX_R_FEF, :])
    if hp.action_mode == "delta":
        saccade_out = hp.saccade_max_step * np.tanh(
            fef_activity @ params.head_saccade_w + params.head_saccade_b
        )
    elif hp.action_mode == "tanh_abs":
        saccade_out = np.clip(fef_activity @ params.head_saccade_w + params.head_saccade_b, -3.0, 3.0)
    elif hp.action_mode == "grid64":
        pcip_activity = _norm_vec(final_y[:, IDX_R_PCIP, :])
        pri_in = np.concatenate([fef_activity, pcip_activity], axis=-1)
        saccade_out = pri_in @ params.head_priority_w + params.head_priority_b
    else:
        raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

    tci_activity = _norm_vec(final_y[:, IDX_R_TCI, :])
    pfc_activity = _norm_vec(final_y[:, IDX_R_PFC, :])
    ans_activity = np.concatenate([tci_activity, pfc_activity], axis=-1)
    logits = ans_activity @ params.head_answer_w + params.head_answer_b

    cca_activity = _norm_vec(final_y[:, IDX_R_CCA, :])
    value = (cca_activity @ params.head_value_w + params.head_value_b).squeeze(-1)

    return final_state, (logits, saccade_out, value, surprise_trace)


def save_checkpoint(
    path: str,
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[jax.Array],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist parameters alongside full hyperparameters, lags, and metadata."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "params": jax.device_get(params),
        "hp": hp,
        "lags": onp.asarray(lags) if lags is not None else None,
        "extra": extra or {},
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(
    path: str,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Optional[jax.Array], Dict[str, Any]]:
    """Load parameters, hyperparameters, causal lags, and metadata from checkpoint."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    params = jax.device_put(payload["params"])
    hp = payload["hp"]
    lags = jax.device_put(payload["lags"]) if payload.get("lags") is not None else None
    extra = payload.get("extra", {})
    return params, hp, lags, extra
