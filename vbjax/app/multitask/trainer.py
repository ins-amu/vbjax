"""Unified multi-task GPU trainer for vbjax.multitask_ct_mhsa on Schaefer-100.

Trains ONE shared-weight `MultiTaskCTMHSA` whole-brain circuit jointly across:
  1. OpenNeuro ds000116 (Visual Oddball: Behavior + fMRI GLM + 34-ch EEG P300 + FC)
     - Shortcut-free: equal 1.0x target/standard gain and randomized identity per sequence.
  2. OpenNeuro ds000148 (Figural 2-Back w/ 1-Back Lures: Behavior + fMRI GLM + FC)
  3. OpenNeuro ds003500 (Visual Search: Behavior + fMRI GLM + FC)
     - Shortcut-free: all array/conjunction distractor competition enters V1 only.
  4. Anonymized 3-condition sEEG HGA (`speech`, `music`, `rest`) at 40 Hz (`dt = 25 ms`)
     with 32-dim multi-timescale audio features (16 fast cochlear/onset/timing + 16 TRIBE v2).

Supports:
- Shared-microcircuit parameter tying (`tie_regions=True` -> ~46K core params incl. untied `conn_log_mult`/`b_node`, vs ~2.99M untied)
- Supervised vs. behavior-only (`supervise_openneuro_brain=False`) emergent neural alignment
- Connectome controls (`connectome_mode="real" | "zero" | "shuffled"`)
- Self-contained checkpoint serialization (including frozen `static.W_K` and `static.W_V`)
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as onp

from vbjax.app.multitask.bold_operator import simulate_trial_sequence_bold
from vbjax.app.multitask.scoring import (
    AUDITORY_TEMPORAL_NODES,
    compute_within_run_fc,
    score_seeg,
)
from vbjax.app.multitask.tasks_ext import (
    DTS_M1_LEFT_CH,
    M1_LH_NODES,
    M1_RH_NODES,
    N_EP_212,
    N_TRIALS_DTS,
    N_TRIALS_SW,
    T_CUE_DTS,
    T_CUE_SW,
    T_EP_212,
    T_ON_DTS,
    T_TRIAL_DTS,
    T_TRIAL_STOP,
    T_TRIAL_SW,
    make_ds004302_speech_hierarchy_batch,
    sample_ds000030_bart_batch,
    sample_ds000030_stopsignal_batch,
    sample_ds000030_taskswitch_batch,
    sample_ds000212_tom_batch,
    sample_ds001715_dts_batch,
)
from vbjax.multitask_ct_mhsa import (
    MultiTaskCTMHSAHyperparameters,
    MultiTaskParams,
    MultiTaskStatic,
    init_multitask_ct_mhsa,
    make_zero_state,
    normalize_connectome,
    rollout_multitask,
)


class MultiTaskTrainerConfig(NamedTuple):
    # Core architecture
    d_model: int = 64
    n_heads: int = 8
    d_k: int = 16
    dt_ms: float = 25.0
    v_c: float = 3.0
    coupling_g: float = 0.85
    tau_adapt_ms: float = 150.0
    use_error_port: bool = True
    precision_mode: str = "dual"
    shared_kv_basis: bool = True
    tie_regions: bool = True
    region_rank: int = 0           # 0 -> pure tied/untied; >0 -> W_base + A(N,R) @ dW(R,...)
    region_basis_mode: str = "free"  # "free" | "harmonic" (frozen SC Laplacian) | "harmonic_learn"
    basis_l2: float = 1e-3         # gentle L2 regularization on regional specialization basis
    connectome_mode: str = "real"  # "real" | "zero" | "shuffled"
    # Supervision & task switches
    supervise_openneuro_brain: bool = True
    # Dataset IDs (ds000030 subtask IDs include _stopsignal/_taskswitch/_bart).
    # Only neural training is disabled: behavior and held-out evaluation remain on.
    holdout_neural_tasks: tuple[str, ...] = ()
    use_tribe_features: bool = True
    include_seeg_music: bool = True
    # Optimization
    n_steps: int = 500
    lr_max: float = 3.5e-3
    lr_min: float = 3.5e-4
    warmup_steps: int = 25
    weight_decay: float = 1e-4
    clip_norm: float = 1.5
    matmul_precision: str = "tensorfloat32"
    seed: int = 42
    # Multi-task balancing & batching
    balanced_grad: bool = True
    w_116: float = 1.0
    w_148: float = 1.0
    w_3500: float = 1.0
    w_stopsignal: float = 0.0      # P1: Open-fMIND ds000030 Stop-Signal (UCLA LA5c)
    w_4302: float = 0.0            # P2: Open-fMIND ds004302 fMRI speech hierarchy (HC train)
    w_taskswitch: float = 0.0      # P3: Open-fMIND ds000030 Task-Switch (UCLA LA5c)
    w_dts: float = 0.0             # P4: Open-fMIND ds001715 Bimodal Perceptual DDM
    w_bart: float = 0.0            # P5: Open-fMIND ds000030 BART Risk (UCLA LA5c)
    w_212: float = 0.0             # P6: Open-fMIND ds000212 ASD ToM & Moral Intention (NT train)
    w_seeg_speech: float = 1.0
    w_seeg_music: float = 1.0
    w_lex_pred: float = 0.0        # auxiliary causal pre-word next-word prediction from associative cortex
    w_music_pred: float = 0.0      # auxiliary causal music prediction from associative cortex
    dts_noise_std: float = 0.85
    batch_openneuro: int = 12
    batch_seeg: int = 8
    batch_4302: int = 4
    avh_epoch_steps: int = 100
    seeg_checkpoint_block: int = 20
    seeg_warmup_steps: int = 20
    eval_every: int = 100
    # Stage 1A hemodynamic, anti-memorization, readout, and timing controls
    bold_mode: str = "instant"              # "instant" | "hrf" | "bw"
    freeze_conn_mult: bool = False          # freeze conn_log_mult (zero grads & exclude from active_total)
    tie_node_bias: bool = False             # share single (1, d_model) b_node across all regions
    tie_prec_beta: bool = False             # share single (1,) prec_log_beta across all regions
    supervise_d3500_conj_feat: bool = False # default False (Step 2 proved sh50_r = -0.1933)
    seeg_readout_mode: str = "scalar"       # "scalar" | "linear_y"
    p300_window_mode: str = "legacy_early"  # "legacy_early" | "late_300_500ms"
    seeg_a1_lags: int = 0                   # causal FIR lag taps on A1 audio input (0 -> instant only)
    # Stage 4 credit-assignment & representation upgrades (all default-off for 100% backwards compat)
    nr_eps_lin: float = 0.0                 # subthreshold linear floor in Naka-Rushton x_ac
    b_node_init: float = -0.35              # resting bias initialization
    thal_rank: int = 0                      # >0 enables higher-order Thalamic/Pulvinar hub
    thal_scale: float = 0.35                # pulvinar broadcast scale
    use_conj_coincidence: bool = False      # local within-slot quadratic coincidence sharpening (fix_a)
    trainable_kv: bool = False              # train W_K and W_V (optionally + lowrank deltas)
    temporal_basis_k: int = 0               # >0 enables K causal exponential STRF traces on (Q,K,V)
    use_subspace_routing: bool = False      # rule-conditioned sender/receiver/input channel gating
    sustained_kv_mix: float = 0.0           # sustained x_rule mix into slow heads' (Q,K,V)
    intrinsic_noise_std: float = 0.0        # endogenous per-parcel noise std for OpenNeuro rollouts


OPENNEURO_TASK_IDS = (
    "ds000116", "ds000148", "ds003500", "ds000030_stopsignal", "ds004302",
    "ds000030_taskswitch", "ds001715", "ds000030_bart", "ds000212",
)


def _validate_trainer_config(cfg: MultiTaskTrainerConfig) -> None:
    unknown_holdouts = set(cfg.holdout_neural_tasks) - set(OPENNEURO_TASK_IDS)
    if unknown_holdouts:
        raise ValueError(f"Unknown holdout_neural_tasks: {sorted(unknown_holdouts)}")
    if cfg.bold_mode not in ("instant", "hrf", "bw"):
        raise ValueError(f"Unknown bold_mode={cfg.bold_mode!r}; expected 'instant', 'hrf', or 'bw'")
    if cfg.seeg_readout_mode not in ("scalar", "linear_y"):
        raise ValueError(
            f"Unknown seeg_readout_mode={cfg.seeg_readout_mode!r}; expected 'scalar' or 'linear_y'"
        )
    if cfg.p300_window_mode not in ("legacy_early", "late_300_500ms"):
        raise ValueError(
            f"Unknown p300_window_mode={cfg.p300_window_mode!r}; expected 'legacy_early' or 'late_300_500ms'"
        )
    if cfg.precision_mode not in ("dual", "none", "static_gain"):
        raise ValueError(
            f"Unknown precision_mode={cfg.precision_mode!r}; expected 'dual', 'none', or 'static_gain'"
        )
    if int(cfg.seeg_a1_lags) < 0:
        raise ValueError(f"seeg_a1_lags must be >= 0, got {cfg.seeg_a1_lags}")
    if float(cfg.nr_eps_lin) < 0.0:
        raise ValueError(f"nr_eps_lin must be >= 0, got {cfg.nr_eps_lin}")
    if int(cfg.thal_rank) < 0:
        raise ValueError(f"thal_rank must be >= 0, got {cfg.thal_rank}")
    if int(cfg.temporal_basis_k) < 0:
        raise ValueError(f"temporal_basis_k must be >= 0, got {cfg.temporal_basis_k}")
    if float(cfg.sustained_kv_mix) < 0.0:
        raise ValueError(f"sustained_kv_mix must be >= 0, got {cfg.sustained_kv_mix}")
    if float(cfg.intrinsic_noise_std) < 0.0:
        raise ValueError(f"intrinsic_noise_std must be >= 0, got {cfg.intrinsic_noise_std}")


def _train_neural(cfg: MultiTaskTrainerConfig, task: str) -> bool:
    return cfg.supervise_openneuro_brain and task not in cfg.holdout_neural_tasks


class SeegMonitorParams(NamedTuple):
    W_audio_in: jax.Array                  # (F_audio, d_model) shared across speech & music into A1
    seeg_scale: jax.Array                  # (N,) per-parcel HGA gain
    seeg_bias: jax.Array                   # (N,) per-parcel HGA offset
    seeg_y_mix: jax.Array                  # () scalar mixing weight on y[..., 0] (scalar mode)
    W_seeg_y: jax.Array | None = None   # (N, d_model) signed linear readout over y (linear_y mode)


def _predict_seeg_hga(
    seeg_p: SeegMonitorParams,
    hga_dend_tbn: jax.Array,
    y_tbnd: jax.Array,
    readout_mode: str,
) -> jax.Array:
    """Map circuit activity `(hga_dendritic, y)` to per-parcel sEEG HGA predictions."""
    if readout_mode == "linear_y" and seeg_p.W_seeg_y is not None:
        y_lin = jnp.einsum("tbnd,nd->tbn", y_tbnd, seeg_p.W_seeg_y)
        return (
            seeg_p.seeg_scale[None, None, :] * hga_dend_tbn
            + y_lin
            + seeg_p.seeg_bias[None, None, :]
        )
    raw = hga_dend_tbn + seeg_p.seeg_y_mix * y_tbnd[..., 0]
    return seeg_p.seeg_scale[None, None, :] * raw + seeg_p.seeg_bias[None, None, :]


class LowRankRegionParams(NamedTuple):
    region_embed: jax.Array   # (N, R) shared regional loading matrix
    dW_Q: jax.Array           # (R, H, d_model, d_k)
    dW_Y: jax.Array           # (R, H, d_k, d_model)
    dW_E: jax.Array           # (R, H, d_k, d_model)
    dW_gate_ret: jax.Array    # (R, H, d_model)
    db_gate_ret: jax.Array    # (R, H)
    dW_gate_err: jax.Array    # (R, H, d_model)
    db_gate_err: jax.Array    # (R, H)
    dW_loc: jax.Array         # (R, d_model, d_model)
    dW_K: Optional[jax.Array] = None
    dW_V: Optional[jax.Array] = None
    dW_strf: Optional[jax.Array] = None
    dW_sub_send_b: Optional[jax.Array] = None
    dW_sub_recv_b: Optional[jax.Array] = None
    dW_sub_in_b: Optional[jax.Array] = None


class PredictiveHeadParams(NamedTuple):
    W_lex_pred: jax.Array     # (d_model, 16) associative cortex -> upcoming word static wte PCs
    b_lex_pred: jax.Array     # (16,)
    W_music_pred: jax.Array   # (d_model, music_pred_dim) associative cortex -> upcoming music feature target
    b_music_pred: jax.Array   # (music_pred_dim,)


class UnifiedParams(NamedTuple):
    core: MultiTaskParams
    seeg: SeegMonitorParams
    lowrank: Optional[LowRankRegionParams] = None
    pred_head: Optional[PredictiveHeadParams] = None


# Anatomically pinned bilateral Schaefer-100 (17-Network) ROI groups
V1_NODES = (2, 53, 0, 50)
A1_NODES = (9, 60)
ASSOC_PRED_NODES = (40, 41, 49, 82, 97, 98, 31, 32, 80, 81)
PFC_NODES = (31, 32, 80, 81)
M1_NODES = (7, 8, 56, 57)

T_CUE, T_TRIAL, T_ON, N_TRIALS = 12, 8, 3, 9
T_SEQ_OPEN = T_CUE + N_TRIALS * T_TRIAL  # 84 steps
T_TRIAL_116_LATE = 24                    # 600 ms SOA at 25 ms/step (P300 300-500 ms = +12..+20)
T_SEQ_116_LATE = T_CUE + N_TRIALS * T_TRIAL_116_LATE  # 228 steps
P300_WIN_LATE_START, P300_WIN_LATE_END = 12, 20


def _ds000116_trial_windows(p300_window_mode: str) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(win_resp, win_bold, win_erp)` step index grids for ds000116 oddball trials."""
    if p300_window_mode == "legacy_early":
        win = jnp.asarray(
            [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
        )
        return win, win, win
    if p300_window_mode == "late_300_500ms":
        win_erp = jnp.asarray(
            [
                onp.arange(
                    T_CUE + j * T_TRIAL_116_LATE + P300_WIN_LATE_START,
                    T_CUE + j * T_TRIAL_116_LATE + P300_WIN_LATE_END,
                )
                for j in range(N_TRIALS)
            ]
        )
        win_bold = jnp.asarray(
            [
                onp.arange(
                    T_CUE + j * T_TRIAL_116_LATE + 2,
                    T_CUE + j * T_TRIAL_116_LATE + P300_WIN_LATE_END,
                )
                for j in range(N_TRIALS)
            ]
        )
        return win_erp, win_bold, win_erp
    raise ValueError(f"Unknown p300_window_mode={p300_window_mode!r}")


def _bold_from_trials(
    trial_bjn: jax.Array,
    design_bjk: jax.Array,
    rest_n: jax.Array | None,
    mode: str,
    seed: int,
) -> dict[str, jax.Array]:
    """Run Stage 1A scanner-schedule hemodynamic forward model (HRF or BW) on simulated trials."""
    return simulate_trial_sequence_bold(
        trial_neural_bjn=trial_bjn,
        trial_design_bjk=design_bjk,
        rest_drive_n=rest_n,
        dt_s=0.125,
        tr_s=2.0,
        mode=mode,
        dct_hp_hz=0.0039,
        n_runs=4,
        run_duration_s=140.0,
        event_dur_s=0.5,
        iti_range_s=(1.5, 4.0),
        bw_warmup_s=10.0,
        bw_drive_scale=0.1,
        seed=seed,
    )


def load_schaefer100_anatomy(schaefer_npz: str) -> Dict[str, Any]:
    """Load Schaefer-100 HCP connectome, Yeo-17 hierarchy levels, and parcel centroids."""
    d = onp.load(schaefer_npz, allow_pickle=False)
    sc_raw = d["sc_raw"].astype(onp.float32)
    lengths = d["lengths"].astype(onp.float32)
    ras_17 = d["ras_17"].astype(onp.float32)
    labels = [str(x) for x in d["labels_17"]]
    c_anat = normalize_connectome(sc_raw, log_transform=True)

    h_lvl = onp.full((100,), 0.55, dtype=onp.float32)
    for i, lab in enumerate(labels):
        if any(k in lab for k in ("VisCent", "VisPeri", "SomMotA", "SomMotB")):
            h_lvl[i] = 0.05
        elif any(k in lab for k in ("ContA", "ContB", "ContC", "Default", "Limbic", "TempPar")):
            h_lvl[i] = 0.95
    return {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": ras_17,
        "labels": labels,
        "h_lvl": jnp.asarray(h_lvl, dtype=jnp.float32),
    }


def apply_connectome_mode(
    c_anat: jax.Array, lengths: jax.Array, mode: str, seed: int = 0
) -> Tuple[jax.Array, jax.Array]:
    """Return real, zeroed, or symmetric-shuffled connectome for structural control experiments."""
    if mode == "real":
        return c_anat, lengths
    if mode == "zero":
        return jnp.zeros_like(c_anat), jnp.zeros_like(lengths)
    if mode == "shuffled":
        rng = onp.random.default_rng(seed + 999)
        n = c_anat.shape[0]
        iu, ju = onp.triu_indices(n, k=1)
        c_np = onp.asarray(c_anat, dtype=onp.float32)
        l_np = onp.asarray(lengths, dtype=onp.float32)
        perm = rng.permutation(len(iu))
        c_sh = onp.zeros_like(c_np)
        l_sh = onp.zeros_like(l_np)
        c_sh[iu, ju] = c_sh[ju, iu] = c_np[iu, ju][perm]
        l_sh[iu, ju] = l_sh[ju, iu] = l_np[iu, ju][perm]
        rho = float(onp.max(onp.abs(onp.linalg.eigvals(c_sh))))
        c_sh = c_sh / (rho + 1e-8)
        return jnp.asarray(c_sh, dtype=jnp.float32), jnp.asarray(l_sh, dtype=jnp.float32)
    raise ValueError(f"Unknown connectome_mode={mode!r}")


def build_dipole_eeg_leadfield(ras_17: onp.ndarray, eeg_xyz: onp.ndarray) -> jax.Array:
    """Build average-referenced spherical radial dipole leadfield `(n_ch, N)` in MNI mm."""
    head_center = onp.array([0.0, -18.0, 12.0], dtype=onp.float32)
    ori = ras_17 - head_center[None, :]
    ori = ori / (onp.linalg.norm(ori, axis=-1, keepdims=True) + 1e-6)
    diff = eeg_xyz[:, None, :] - ras_17[None, :, :]
    r2 = onp.sum(diff ** 2, axis=-1) + 15.0 ** 2
    L = onp.sum(diff * ori[None, :, :], axis=-1) / (r2 ** 1.5)
    L = L - L.mean(axis=0, keepdims=True)
    L = L / (onp.std(L) + 1e-8)
    return jnp.asarray(L, dtype=jnp.float32)


def make_core_hp(cfg: MultiTaskTrainerConfig, n_regions: int = 100) -> MultiTaskCTMHSAHyperparameters:
    if cfg.n_heads == 4:
        taus = (50.0, 200.0, 800.0, 3200.0)
        etas = (0.30, 0.28, 0.24, 0.14)
    elif cfg.n_heads == 8:
        taus = (50.0, 120.0, 250.0, 500.0, 1000.0, 1800.0, 3200.0, 6000.0)
        etas = (0.32, 0.30, 0.28, 0.25, 0.22, 0.18, 0.14, 0.10)
    else:
        taus = tuple(float(x) for x in onp.geomspace(50.0, 6000.0, cfg.n_heads))
        etas = tuple(float(x) for x in onp.linspace(0.32, 0.10, cfg.n_heads))
    return MultiTaskCTMHSAHyperparameters(
        n_regions=n_regions,
        n_heads=cfg.n_heads,
        d_k=cfg.d_k,
        d_model=cfg.d_model,
        dt_ms=cfg.dt_ms,
        v_c=cfg.v_c,
        coupling_g=cfg.coupling_g,
        tau_adapt_ms=cfg.tau_adapt_ms,
        base_taus_ms=taus,
        write_etas=etas,
        use_error_port=cfg.use_error_port,
        precision_mode=cfg.precision_mode,
        shared_kv_basis=cfg.shared_kv_basis,
        nr_eps_lin=cfg.nr_eps_lin,
        b_node_init=cfg.b_node_init,
        thal_rank=cfg.thal_rank,
        thal_scale=cfg.thal_scale,
        use_conj_coincidence=cfg.use_conj_coincidence,
        trainable_kv=cfg.trainable_kv,
        temporal_basis_k=cfg.temporal_basis_k,
        use_subspace_routing=cfg.use_subspace_routing,
        sustained_kv_mix=cfg.sustained_kv_mix,
    )


def compute_connectome_harmonics(c_mat: jax.Array, rank: int) -> jax.Array:
    """Compute the `rank` smoothest non-trivial eigenvectors of the normalized SC Laplacian.

    Uses `L_sym = I - D^{-1/2} C D^{-1/2}` on the active connectome `c_mat` (so real SC yields
    anatomical connectome harmonics while shuffled SC yields random graph modes). Returns
    `(N, rank)` float32 scaled by `sqrt(N / rank)` so mean per-region row norm is 1.0
    (matching unconstrained `free` initialization across all ranks).
    """
    c_np = onp.asarray(c_mat, dtype=onp.float64)
    n = c_np.shape[0]
    r = int(rank)
    if r <= 0:
        return jnp.zeros((n, 0), dtype=jnp.float32)
    c_sym = 0.5 * (c_np + c_np.T) * (1.0 - onp.eye(n, dtype=onp.float64))
    if float(onp.max(onp.abs(c_sym))) < 1e-8:
        return jnp.zeros((n, r), dtype=jnp.float32)
    deg = onp.sum(onp.maximum(c_sym, 0.0), axis=1)
    inv_sqrt_d = onp.where(deg > 1e-8, 1.0 / onp.sqrt(onp.maximum(deg, 1e-8)), 0.0)
    lap = onp.eye(n, dtype=onp.float64) - (inv_sqrt_d[:, None] * c_sym * inv_sqrt_d[None, :])
    lap = 0.5 * (lap + lap.T)
    _, evecs = onp.linalg.eigh(lap)
    # Skip mode 0 (trivial constant/degree eigenmode captured by W_base)
    max_avail = min(r, max(n - 1, 0))
    basis = onp.zeros((n, r), dtype=onp.float64)
    if max_avail > 0:
        modes = evecs[:, 1 : 1 + max_avail].copy()
        # Deterministic sign convention per eigenvector
        for j in range(max_avail):
            idx_max = int(onp.argmax(onp.abs(modes[:, j])))
            if modes[idx_max, j] < 0.0:
                modes[:, j] = -modes[:, j]
        basis[:, :max_avail] = modes * onp.sqrt(float(n) / float(r))
    return jnp.asarray(basis, dtype=jnp.float32)


def _materialize_core_params(
    up: UnifiedParams,
    n_regions: int,
    freeze_region_embed: bool = False,
    freeze_conn_mult: bool = False,
    tie_node_bias: bool = False,
    tie_prec_beta: bool = False,
) -> MultiTaskParams:
    """Materialize `(N, ...)` microcircuit weights from tied, low-rank, or untied params."""
    core = up.core
    lr = up.lowrank
    embed = None if lr is None else (jax.lax.stop_gradient(lr.region_embed) if freeze_region_embed else lr.region_embed)

    def _expand(base: Optional[jax.Array], delta: Optional[jax.Array] = None) -> Optional[jax.Array]:
        if base is None:
            return None
        out = jnp.broadcast_to(base, (n_regions,) + base.shape[1:]) if (base.ndim >= 2 and base.shape[0] == 1) else base
        if embed is not None and delta is not None:
            # embed: (N, R), delta: (R, ...) -> (N, ...)
            out = out + jnp.tensordot(embed, delta, axes=([1], [0]))
        return out

    b_node = (
        jnp.broadcast_to(core.b_node[:1], (n_regions, core.b_node.shape[1]))
        if (tie_node_bias or core.b_node.shape[0] == 1)
        else core.b_node
    )
    prec_log_beta = (
        jnp.broadcast_to(core.prec_log_beta[:1], (n_regions,))
        if (tie_prec_beta or core.prec_log_beta.shape[0] == 1)
        else core.prec_log_beta
    )
    conn_log_mult = (
        jax.lax.stop_gradient(core.conn_log_mult) if freeze_conn_mult else core.conn_log_mult
    )

    return core._replace(
        W_Q=_expand(core.W_Q, None if lr is None else lr.dW_Q),
        W_Y=_expand(core.W_Y, None if lr is None else lr.dW_Y),
        W_E=_expand(core.W_E, None if lr is None else lr.dW_E),
        W_gate_ret=_expand(core.W_gate_ret, None if lr is None else lr.dW_gate_ret),
        b_gate_ret=_expand(core.b_gate_ret, None if lr is None else lr.db_gate_ret),
        W_gate_err=_expand(core.W_gate_err, None if lr is None else lr.dW_gate_err),
        b_gate_err=_expand(core.b_gate_err, None if lr is None else lr.db_gate_err),
        W_loc=_expand(core.W_loc, None if lr is None else lr.dW_loc),
        b_node=b_node,
        conn_log_mult=conn_log_mult,
        prec_log_beta=prec_log_beta,
        W_K=_expand(core.W_K, None if lr is None else lr.dW_K),
        W_V=_expand(core.W_V, None if lr is None else lr.dW_V),
        W_strf=_expand(core.W_strf, None if lr is None else lr.dW_strf),
        W_sub_send_a=_expand(core.W_sub_send_a, None),
        W_sub_send_b=_expand(core.W_sub_send_b, None if lr is None else lr.dW_sub_send_b),
        W_sub_recv_a=_expand(core.W_sub_recv_a, None),
        W_sub_recv_b=_expand(core.W_sub_recv_b, None if lr is None else lr.dW_sub_recv_b),
        W_sub_in_a=_expand(core.W_sub_in_a, None),
        W_sub_in_b=_expand(core.W_sub_in_b, None if lr is None else lr.dW_sub_in_b),
    )


def init_unified_params(
    cfg: MultiTaskTrainerConfig,
    key: jax.Array,
    c_anat: jax.Array,
    lengths: jax.Array,
    h_lvl: jax.Array,
    n_audio_feats: int = 32,
    music_pred_dim: int = 12,
) -> Tuple[UnifiedParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters, int]:
    _validate_trainer_config(cfg)
    n_regions = int(c_anat.shape[0])
    c_use, l_use = apply_connectome_mode(c_anat, lengths, cfg.connectome_mode, seed=cfg.seed)
    hp = make_core_hp(cfg, n_regions=n_regions)
    k_core, k_aud, k_lr, k_pr = jax.random.split(key, 4)

    thal_basis: Optional[jax.Array] = None
    if cfg.thal_rank > 0:
        if cfg.region_basis_mode in ("harmonic", "harmonic_learn") or cfg.freeze_conn_mult:
            k_harm = max(int(cfg.region_rank), 10)
            harm = onp.asarray(compute_connectome_harmonics(c_use, k_harm), dtype=onp.float64)
            col_norms = onp.linalg.norm(harm, axis=0, keepdims=True)
            harm_unit = onp.where(col_norms > 1e-8, harm / onp.maximum(col_norms, 1e-8), 0.0)
            const_col = onp.full((n_regions, 1), 1.0 / onp.sqrt(max(n_regions, 1)), dtype=onp.float64)
            thal_basis = jnp.asarray(onp.concatenate([const_col, harm_unit], axis=1), dtype=jnp.float32)
        else:
            thal_basis = jnp.eye(n_regions, dtype=jnp.float32)

    core_p, static, max_lag = init_multitask_ct_mhsa(
        hp, k_core, c_use, l_use, hierarchy_levels=h_lvl, thal_basis=thal_basis
    )
    use_base = cfg.tie_regions or (cfg.region_rank > 0)
    if use_base:
        core_p = core_p._replace(
            W_Q=core_p.W_Q[:1],
            W_Y=core_p.W_Y[:1],
            W_E=core_p.W_E[:1],
            W_gate_ret=core_p.W_gate_ret[:1],
            b_gate_ret=core_p.b_gate_ret[:1],
            W_gate_err=core_p.W_gate_err[:1],
            b_gate_err=core_p.b_gate_err[:1],
            W_loc=core_p.W_loc[:1],
            W_K=core_p.W_K[:1] if core_p.W_K is not None else None,
            W_V=core_p.W_V[:1] if core_p.W_V is not None else None,
            W_strf=core_p.W_strf[:1] if core_p.W_strf is not None else None,
            W_sub_send_a=core_p.W_sub_send_a[:1] if core_p.W_sub_send_a is not None else None,
            W_sub_send_b=core_p.W_sub_send_b[:1] if core_p.W_sub_send_b is not None else None,
            W_sub_recv_a=core_p.W_sub_recv_a[:1] if core_p.W_sub_recv_a is not None else None,
            W_sub_recv_b=core_p.W_sub_recv_b[:1] if core_p.W_sub_recv_b is not None else None,
            W_sub_in_a=core_p.W_sub_in_a[:1] if core_p.W_sub_in_a is not None else None,
            W_sub_in_b=core_p.W_sub_in_b[:1] if core_p.W_sub_in_b is not None else None,
        )
    if cfg.tie_node_bias:
        core_p = core_p._replace(b_node=core_p.b_node[:1])
    if cfg.tie_prec_beta:
        core_p = core_p._replace(prec_log_beta=core_p.prec_log_beta[:1])

    lowrank_p: Optional[LowRankRegionParams] = None
    if cfg.region_rank > 0:
        R = int(cfg.region_rank)
        h, dk, dm = hp.n_heads, hp.d_k, hp.d_model
        ks = jax.random.split(k_lr, 9)
        # Regional loading matrix A (N, R): free (hierarchy-seeded) or SC Laplacian harmonics
        if cfg.region_basis_mode in ("harmonic", "harmonic_learn"):
            embed = compute_connectome_harmonics(c_use, R)
        elif cfg.region_basis_mode == "free":
            embed = jax.random.normal(ks[0], (n_regions, R)) * float(1.0 / onp.sqrt(R))
            embed = embed.at[:, 0].set(2.0 * (jnp.asarray(h_lvl, dtype=jnp.float32) - 0.5))
        else:
            raise ValueError(f"Unknown region_basis_mode={cfg.region_basis_mode!r}")
        s_qk = 0.08 * float(onp.sqrt(2.0 / (dm + dk)))
        s_out = 0.08 * float(onp.sqrt(2.0 / (h * dk + dm)))
        s_gate = 0.08 * float(1.0 / onp.sqrt(dm))
        s_loc = 0.08 * float(1.0 / onp.sqrt(dm))
        lowrank_p = LowRankRegionParams(
            region_embed=embed,
            dW_Q=jax.random.normal(ks[1], (R, h, dm, dk)) * s_qk,
            dW_Y=jax.random.normal(ks[2], (R, h, dk, dm)) * s_out,
            dW_E=jax.random.normal(ks[3], (R, h, dk, dm)) * (0.5 * s_out),
            dW_gate_ret=jax.random.normal(ks[4], (R, h, dm)) * s_gate,
            db_gate_ret=jnp.zeros((R, h), dtype=jnp.float32),
            dW_gate_err=jax.random.normal(ks[5], (R, h, dm)) * s_gate,
            db_gate_err=jnp.zeros((R, h), dtype=jnp.float32),
            dW_loc=jax.random.normal(ks[6], (R, dm, dm)) * s_loc,
            dW_K=jnp.zeros((R, h, dm, dk), dtype=jnp.float32) if cfg.trainable_kv else None,
            dW_V=jnp.zeros((R, h, dm, dk), dtype=jnp.float32) if cfg.trainable_kv else None,
            dW_strf=(
                jnp.zeros((R, h, int(cfg.temporal_basis_k) + 1, dm), dtype=jnp.float32)
                if cfg.temporal_basis_k > 0
                else None
            ),
            dW_sub_send_b=jnp.zeros((R, dk, dm), dtype=jnp.float32) if cfg.use_subspace_routing else None,
            dW_sub_recv_b=jnp.zeros((R, dk, dm), dtype=jnp.float32) if cfg.use_subspace_routing else None,
            dW_sub_in_b=jnp.zeros((R, dk, dm), dtype=jnp.float32) if cfg.use_subspace_routing else None,
        )

    if cfg.seeg_readout_mode == "linear_y":
        k_aud_in, k_seeg_y = jax.random.split(k_aud, 2)
        w_seeg_y: jax.Array | None = (
            jax.random.normal(k_seeg_y, (n_regions, cfg.d_model))
            * float(0.05 / onp.sqrt(cfg.d_model))
        )
    else:
        k_aud_in = k_aud
        w_seeg_y = None

    n_in_aud = int(n_audio_feats) * (int(cfg.seeg_a1_lags) + 1)
    seeg_p = SeegMonitorParams(
        W_audio_in=jax.random.normal(k_aud_in, (n_in_aud, cfg.d_model))
        * float(0.6 / onp.sqrt(n_in_aud)),
        seeg_scale=jnp.ones((n_regions,), dtype=jnp.float32) * 3.0,
        seeg_bias=jnp.zeros((n_regions,), dtype=jnp.float32),
        seeg_y_mix=jnp.array(0.25, dtype=jnp.float32),
        W_seeg_y=w_seeg_y,
    )
    pred_head_p: Optional[PredictiveHeadParams] = None
    if cfg.w_lex_pred > 0.0 or cfg.w_music_pred > 0.0:
        kp1, kp2 = jax.random.split(k_pr, 2)
        pred_head_p = PredictiveHeadParams(
            W_lex_pred=jax.random.normal(kp1, (cfg.d_model, 16)) * float(1.0 / onp.sqrt(cfg.d_model)),
            b_lex_pred=jnp.zeros((16,), dtype=jnp.float32),
            W_music_pred=jax.random.normal(kp2, (cfg.d_model, music_pred_dim)) * float(1.0 / onp.sqrt(cfg.d_model)),
            b_music_pred=jnp.zeros((music_pred_dim,), dtype=jnp.float32),
        )
    return UnifiedParams(core=core_p, seeg=seeg_p, lowrank=lowrank_p, pred_head=pred_head_p), static, hp, max_lag


def count_trainable_params(
    params: UnifiedParams,
    freeze_region_embed: bool = False,
    c_anat: Optional[jax.Array] = None,
    precision_mode: str = "dual",
    freeze_conn_mult: bool = False,
    tie_node_bias: bool = False,
    tie_prec_beta: bool = False,
    seeg_readout_mode: str = "scalar",
) -> Dict[str, int]:
    n_core = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params.core)))
    n_seeg = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params.seeg)))
    if params.lowrank is not None:
        n_lr = int(sum(
            int(val.size)
            for k in LowRankRegionParams._fields
            if not (freeze_region_embed and k == "region_embed")
            for val in (getattr(params.lowrank, k),)
            if val is not None
        ))
    else:
        n_lr = 0
    n_pr = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params.pred_head))) if params.pred_head is not None else 0
    total = n_core + n_lr + n_seeg + n_pr
    # Compute active_total excluding dead/frozen/tied-duplicate parameters
    dead = 0
    if freeze_conn_mult:
        dead += int(params.core.conn_log_mult.size)
    elif c_anat is not None:
        dead += int(onp.sum(onp.asarray(c_anat) == 0.0))
    if precision_mode not in ("dual", "static_gain"):
        dead += int(params.core.prec_log_beta.size)
    elif tie_prec_beta and params.core.prec_log_beta.shape[0] > 1:
        dead += int(params.core.prec_log_beta.size - 1)
    if tie_node_bias and params.core.b_node.shape[0] > 1:
        dead += int(params.core.b_node.size - params.core.b_node.shape[1])
    if seeg_readout_mode == "linear_y":
        dead += int(params.seeg.seeg_y_mix.size)
    if freeze_region_embed and params.lowrank is not None:
        # Frozen zero harmonic columns cannot activate their regional deltas.
        zero_columns = onp.all(onp.asarray(params.lowrank.region_embed) == 0.0, axis=0)
        dead += sum(
            int(onp.asarray(val)[zero_columns].size)
            for k in LowRankRegionParams._fields
            if k != "region_embed"
            for val in (getattr(params.lowrank, k),)
            if val is not None
        )
    return {
        "core": n_core,
        "lowrank": n_lr,
        "seeg_monitor": n_seeg,
        "pred_head": n_pr,
        "total": total,
        "active_total": total - dead,
    }


def _make_task_banks(dm: int):
    # Channel 0 strictly reserved for M1 motor readout.
    # Visual stimuli live on 2 orthogonal feature axes (color ch 1..4 x shape ch 5..8) so
    # conjunction search has true feature-sharing distractor competition in V1!
    colors = onp.zeros((4, dm), dtype=onp.float32)
    shapes = onp.zeros((4, dm), dtype=onp.float32)
    for i in range(4):
        colors[i, 1 + i] = 1.35
        shapes[i, 5 + i] = 1.35

    # 4 canonical visual items (color_i + shape_i) for oddball & 2-back
    vis = colors + shapes

    # 6 tonic PFC rule vectors (last 12 channels of d_model)
    rules = onp.zeros((6, dm), dtype=onp.float32)
    for r in range(6):
        c0 = max(10, dm - 12 + 2 * r)
        rules[r, [c0, min(c0 + 1, dm - 1)]] = 1.8
    # 0: ds000116 Oddball, 1: ds000148 2-Back, 2: ds003500 Search,
    # 3: sEEG Speech, 4: sEEG Music, 5: sEEG Rest
    return vis, colors, shapes, rules


def sample_ds000116_batch(
    rng: onp.random.Generator,
    B: int,
    dm: int,
    n_regions: int = 100,
    p300_window_mode: str = "legacy_early",
):
    """Shortcut-free visual oddball: equal 1.0x gain & randomized standard identity per sequence."""
    if p300_window_mode == "legacy_early":
        t_trial = T_TRIAL
        t_seq = T_SEQ_OPEN
    elif p300_window_mode == "late_300_500ms":
        t_trial = T_TRIAL_116_LATE
        t_seq = T_SEQ_116_LATE
    else:
        raise ValueError(f"Unknown p300_window_mode={p300_window_mode!r}")

    vis, _, _, rules = _make_task_banks(dm)
    ext = onp.zeros((t_seq, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[0][None, :]
        std_item = int(rng.integers(0, 4))
        dev_pool = [c for c in range(4) if c != std_item]
        for j in range(N_TRIALS):
            t0 = T_CUE + j * t_trial
            is_tgt = (j >= 2) and (rng.random() < 0.25)
            item = int(rng.choice(dev_pool)) if is_tgt else std_item
            if is_tgt:
                lbl[b, j] = 1.0
            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += vis[item][None, :]
    return jnp.asarray(ext), jnp.asarray(lbl)


def sample_ds000148_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    """Figural 2-Back with explicit 1-Back lures in V1."""
    vis, _, _, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_lure = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[1][None, :]
        items = onp.zeros((N_TRIALS,), dtype=onp.int32)
        items[0] = int(rng.integers(0, 4))
        items[1] = int(rng.choice([c for c in range(4) if c != items[0]]))
        for j in range(2, N_TRIALS):
            u = rng.random()
            if u < 0.35:
                items[j] = items[j - 2]
                lbl[b, j] = 1.0
            elif u < 0.65 and items[j - 1] != items[j - 2]:
                items[j] = items[j - 1]
                is_lure[b, j] = 1.0
            else:
                foils = [c for c in range(4) if c not in (items[j - 2], items[j - 1])]
                items[j] = int(rng.choice(foils))
        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += vis[items[j]][None, :]
    return jnp.asarray(ext), jnp.asarray(lbl), jnp.asarray(is_lure)


def sample_ds003500_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    """Shortcut-free Feature/Conjunction Visual Search with true retinotopic binding in V1!

    - Single: 1 item presented across one retinotopic V1 slot.
    - Array: 2 equal-gain (1.0x) items placed in disjoint retinotopic V1 slots (`v1_a` vs `v1_b`).
    - On Array-Conjunction trials, Present = {(tc, ts), (oc, os)} vs Absent = {(tc, os), (oc, ts)},
      so BOTH Present and Absent have the EXACT same pooled V1 feature sum (tc + oc + ts + os).
      No pooled linear bag-of-features classifier can exceed chance (0.50) on Array-Conjunction!
    """
    _, colors, shapes, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_arr = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_conj = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    v1_a = v1[0::2]
    v1_b = v1[1::2] if len(v1) > 1 else v1
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]

    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[2][None, :]
        tc, ts = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        tgt_vec = colors[tc] + shapes[ts]
        other_c = [c for c in range(4) if c != tc]
        other_s = [s for s in range(4) if s != ts]
        for vn in v1:
            ext[2 : T_CUE - 2, b, vn, :] += tgt_vec[None, :]

        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            arr = rng.random() < 0.50
            conj = rng.random() < 0.50
            is_arr[b, j] = 1.0 if arr else 0.0
            is_conj[b, j] = 1.0 if conj else 0.0
            present = (j >= 2) and (rng.random() < 0.50)

            oc = int(rng.choice(other_c))
            os_ = int(rng.choice(other_s))
            if present:
                lbl[b, j] = 1.0
                item_a = tgt_vec.copy()
                item_b = (colors[oc] + shapes[os_]) if arr else None
            else:
                if arr and conj:
                    # Exact illusory-conjunction pair: pooled sum == tc + oc + ts + os_ (identical to present!)
                    item_a = colors[tc] + shapes[os_]
                    item_b = colors[oc] + shapes[ts]
                elif conj:
                    item_a = (colors[tc] + shapes[os_]) if (rng.random() < 0.5) else (colors[oc] + shapes[ts])
                    item_b = None
                else:
                    item_a = colors[oc] + shapes[os_]
                    item_b = (colors[int(rng.choice(other_c))] + shapes[int(rng.choice(other_s))]) if arr else None

            # Randomize which retinotopic slot holds item_a vs item_b so slot identity cannot leak target!
            slots_a, slots_b = (v1_a, v1_b) if (rng.random() < 0.5) else (v1_b, v1_a)
            for vn in slots_a:
                ext[t0 : t0 + T_ON, b, vn, :] += item_a[None, :]
            if item_b is not None:
                for vn in slots_b:
                    ext[t0 : t0 + T_ON, b, vn, :] += item_b[None, :]
    return jnp.asarray(ext), jnp.asarray(lbl), jnp.asarray(is_arr), jnp.asarray(is_conj)


def _cos_sim(a: jax.Array, b: jax.Array) -> jax.Array:
    a_c = a - jnp.mean(a)
    b_c = b - jnp.mean(b)
    return jnp.sum(a_c * b_c) / (jnp.linalg.norm(a_c) * jnp.linalg.norm(b_c) + 1e-8)


def _compute_auroc_np(scores: onp.ndarray, labels: onp.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(onp.mean((diff > 0).astype(onp.float32) + 0.5 * (diff == 0).astype(onp.float32)))


def _adamw_init(params: UnifiedParams):
    return (
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jnp.int32(0),
    )


def _adamw_step(params, grads, opt_state, lr, clip_norm=1.5, wd=1e-4):
    m, v, step = opt_state
    step_n = step + jnp.int32(1)
    gnorm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)) + 1e-12)
    scale = jnp.minimum(1.0, clip_norm / gnorm)
    grads_c = jax.tree_util.tree_map(lambda g: g * scale, grads)
    m_n = jax.tree_util.tree_map(lambda mi, gi: 0.9 * mi + 0.1 * gi, m, grads_c)
    v_n = jax.tree_util.tree_map(lambda vi, gi: 0.999 * vi + 0.001 * (gi ** 2), v, grads_c)
    bc1 = 1.0 - 0.9 ** step_n
    bc2 = 1.0 - 0.999 ** step_n
    p_n = jax.tree_util.tree_map(
        lambda pi, mi, vi: pi * (1.0 - lr * wd) - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + 1e-8),
        params, m_n, v_n,
    )
    return p_n, (m_n, v_n, step_n), gnorm


def _build_audio_ext_seq(
    seeg_p: SeegMonitorParams,
    stim_btf: jax.Array,
    n_regions: int,
    a1_idx: jax.Array,
    pfc_idx: jax.Array,
    cond_rule: jax.Array,
) -> jax.Array:
    stim_tbf = jnp.swapaxes(stim_btf, 0, 1)  # (T, B, F)
    T, B, F = stim_tbf.shape
    w_in_dim = int(seeg_p.W_audio_in.shape[0])
    if w_in_dim % F != 0:
        raise ValueError(f"W_audio_in input dim {w_in_dim} not divisible by stim feature dim {F}")
    n_taps = w_in_dim // F
    if n_taps > 1:
        taps = [stim_tbf] + [
            jnp.concatenate([jnp.zeros((k, B, F), dtype=stim_tbf.dtype), stim_tbf[:-k]], axis=0)
            for k in range(1, n_taps)
        ]
        stim_in = jnp.concatenate(taps, axis=-1)
    else:
        stim_in = stim_tbf
    aud_drive = jnp.einsum("tbf,fd->tbd", stim_in, seeg_p.W_audio_in)
    T, B, dm = aud_drive.shape
    ext = jnp.zeros((T, B, n_regions, dm), dtype=jnp.float32)
    ext = ext.at[:, :, a1_idx, :].add(aud_drive[:, :, None, :])
    ext = ext.at[:, :, pfc_idx, :].add(cond_rule[None, None, None, :])
    return ext


def _predictive_contrastive_loss(
    y_assoc_tbd: jax.Array,
    W: jax.Array,
    b: jax.Array,
    tgt_btd: jax.Array,
    mask_bt: jax.Array,
    w0: int,
    tau: float = 0.25,
) -> Tuple[jax.Array, jax.Array]:
    """Causal anticipatory embedding prediction loss (cosine + cross-epoch InfoNCE) from associative cortex."""
    # y_assoc_tbd: (T_v, B, d_model), tgt_btd: (B, T, D_tgt), mask_bt: (B, T)
    pred_raw = jnp.einsum("tbd,df->tbf", y_assoc_tbd, W) + b[None, None, :]
    pred_n = pred_raw / (jnp.linalg.norm(pred_raw, axis=-1, keepdims=True) + 1e-6)
    tgt_tbf = jnp.swapaxes(tgt_btd, 0, 1)[w0:]
    tgt_n = tgt_tbf / (jnp.linalg.norm(tgt_tbf, axis=-1, keepdims=True) + 1e-6)
    msk_tb = jnp.swapaxes(mask_bt, 0, 1)[w0:]
    w_sum = jnp.sum(msk_tb) + 1e-6

    pos_cos = jnp.sum(pred_n * tgt_n, axis=-1)  # (T_v, B)
    mean_cos = jnp.sum(msk_tb * pos_cos) / w_sum
    l_cos = 1.0 - mean_cos

    # Cross-epoch contrastive pool: stride-4 targets across batch -> (K, D_tgt)
    T_v, B, F = pred_n.shape
    stride = max(1, T_v // 16)
    pool_t = tgt_n[::stride]          # (S, B, F)
    pool_m = msk_tb[::stride]         # (S, B)
    pool_k = pool_t.reshape(-1, F)    # (K, F)
    pool_mk = pool_m.reshape(-1)      # (K,)

    # Similarities between every (t, b) prediction and pool targets: (T_v, B, K)
    sim_all = jnp.einsum("tbf,kf->tbk", pred_n, pool_k) / tau
    # Exclude near-identical targets (same word across adjacent frames) from negative denominator
    tgt_sim = jnp.einsum("tbf,kf->tbk", tgt_n, pool_k)
    neg_valid = (pool_mk[None, None, :] > 0.5) & (tgt_sim < 0.97)
    neg_logits = jnp.where(neg_valid, sim_all, -1e4)
    pos_logit = (pos_cos / tau)[..., None]
    denom = jax.nn.logsumexp(jnp.concatenate([pos_logit, neg_logits], axis=-1), axis=-1)
    l_nce = jnp.sum(msk_tb * (denom - pos_logit[..., 0])) / w_sum
    return 0.5 * l_cos + 0.5 * l_nce, mean_cos


def _seeg_temporal_corr_and_mse(
    pred_tbn: jax.Array,
    tgt_tbn: jax.Array,
    parcel_weight: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    p_c = pred_tbn - jnp.mean(pred_tbn, axis=0, keepdims=True)
    t_c = tgt_tbn - jnp.mean(tgt_tbn, axis=0, keepdims=True)
    num = jnp.sum(p_c * t_c, axis=0)
    den = jnp.sqrt(jnp.sum(p_c ** 2, axis=0) * jnp.sum(t_c ** 2, axis=0) + 1e-8)
    r_parcel = jnp.mean(num / den, axis=0)
    w_norm = parcel_weight / (jnp.sum(parcel_weight) + 1e-8)
    corr_loss = 1.0 - jnp.sum(w_norm * r_parcel)
    mse_parcel = jnp.mean((pred_tbn - tgt_tbn) ** 2, axis=(0, 1))
    mse_loss = jnp.sum(w_norm * mse_parcel)
    return corr_loss, mse_loss, r_parcel


def _compute_dynamical_summary(hga_tbn: onp.ndarray, cov_mask: onp.ndarray, dt_s: float = 0.025) -> Dict[str, float]:
    """Compute intrinsic timescale tau_1e (s) and high-frequency switching rate on (T, B, N)."""
    if not onp.any(cov_mask) or hga_tbn.shape[0] < 2:
        return {"tau_1e_s": 0.0, "diff_norm_std": 0.0}
    X = hga_tbn[:, :, cov_mask]  # (T, B, Nc)
    Xc = X - X.mean(axis=0, keepdims=True)
    var = (Xc ** 2).mean(axis=0) + 1e-8
    T = Xc.shape[0]
    max_lag = min(40, T // 3)
    acfs = []
    for lag in range(1, max_lag + 1):
        c = (Xc[:-lag] * Xc[lag:]).mean(axis=0) / var
        acfs.append(float(onp.mean(c)))
    tau_1e = float(max_lag * dt_s)
    for lag, val in enumerate(acfs, start=1):
        if val <= 1.0 / onp.e:
            tau_1e = float(lag * dt_s)
            break
    # Normalized temporal derivative energy (proxy for dynamic switching / complexity)
    diff_std = float(onp.mean(onp.std(onp.diff(Xc, axis=0), axis=0) / onp.sqrt(var)))
    return {"tau_1e_s": round(tau_1e, 4), "diff_norm_std": round(diff_std, 4)}


def _slice_stim_features(arr: onp.ndarray, use_tribe: bool) -> onp.ndarray:
    if use_tribe or arr.shape[-1] <= 16:
        return arr.astype(onp.float32)
    return arr[..., :16].astype(onp.float32)


def evaluate_multitask(
    params: UnifiedParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    cfg: MultiTaskTrainerConfig,
    openneuro_data: Dict[str, jax.Array],
    seeg_data: Dict[str, jax.Array],
    L_eeg: jax.Array,
    eval_batches_open: Tuple[Any, Any, Any],
    eval_batches_ext: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate ONE shared model on strictly held-out OpenNeuro (up to 9 tasks) + 3-condition sEEG."""
    _validate_trainer_config(cfg)
    n_regions = hp.n_regions
    use_bold_op = cfg.bold_mode in ("hrf", "bw")
    core_mat = _materialize_core_params(
        params,
        n_regions,
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
    )
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    m1_lh_idx = jnp.asarray([i for i in M1_LH_NODES if i < n_regions] or [0], dtype=jnp.int32)
    m1_rh_idx = jnp.asarray([i for i in M1_RH_NODES if i < n_regions] or [0], dtype=jnp.int32)
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    assoc_idx = jnp.asarray([i for i in ASSOC_PRED_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    win_resp_116, win_bold_116, win_erp_116 = _ds000116_trial_windows(cfg.p300_window_mode)
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j, triu_j_j = jnp.asarray(triu_i, dtype=jnp.int32), jnp.asarray(triu_j, dtype=jnp.int32)
    _, _, _, rules = _make_task_banks(hp.d_model)
    rule_sp = jnp.asarray(rules[3], dtype=jnp.float32)
    rule_mu = jnp.asarray(rules[4], dtype=jnp.float32)
    rule_re = jnp.asarray(rules[5], dtype=jnp.float32)

    def _masked_mean(arr, mask):
        w = mask[..., None]
        return jnp.sum(arr * w, axis=(0, 1)) / (jnp.sum(w) + 1e-6)

    def _fc_mat_corr(fc_sim, emp_fc):
        return _cos_sim(fc_sim[triu_i_j, triu_j_j], emp_fc[triu_i_j, triu_j_j])

    def _fc_corr(bold_tbn, emp_fc):
        fc_sim = compute_within_run_fc(jnp.swapaxes(bold_tbn, 0, 1))
        return _fc_mat_corr(fc_sim, emp_fc)

    def _add_intrinsic_noise_eval(ext_b: jax.Array, task_seed: int) -> jax.Array:
        if cfg.intrinsic_noise_std <= 0.0:
            return ext_b
        noise = jax.random.normal(jax.random.PRNGKey(8800 + int(task_seed)), ext_b.shape) * jnp.float32(
            cfg.intrinsic_noise_std
        )
        return ext_b + noise

    def _trial_feats(ext_b, w_resp=None, w_bold=None, w_erp=None, task_seed: int = 0):
        wr = win_idx if w_resp is None else w_resp
        wb = win_idx if w_bold is None else w_bold
        we = win_idx if w_erp is None else w_erp
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        ext_in = _add_intrinsic_noise_eval(ext_b, task_seed)
        _, diag = rollout_multitask(core_mat, static, st0, ext_in, hp, use_checkpoint=False)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[wr, :], axis=1).T
        logits = core_mat.readout_scale * resp + core_mat.readout_bias
        bold_drive = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bold_tr = jnp.swapaxes(jnp.mean(bold_drive[wb, :, :], axis=1), 0, 1)
        erp_drive = diag.y[..., 0] + 0.5 * diag.hga_dendritic
        erp_tr = jnp.swapaxes(jnp.mean(erp_drive[we, :, :], axis=1), 0, 1)
        return jax.nn.sigmoid(logits)[:, 2:], bold_tr[:, 2:], erp_tr[:, 2:], bold_drive[T_CUE:], bold_drive

    def _eval_seeg_cond(cond: str, cond_rule: jax.Array, add_rest_noise: bool = False):
        stim_val = seeg_data[f"{cond}_stim_val"]
        ext = _build_audio_ext_seq(params.seeg, stim_val, n_regions, a1_idx, pfc_idx, cond_rule)
        if add_rest_noise:
            ext = ext + jax.random.normal(jax.random.PRNGKey(321), ext.shape) * 0.05
        st0 = make_zero_state(stim_val.shape[0], hp, max_lag)
        _, diag = rollout_multitask(core_mat, static, st0, ext, hp, use_checkpoint=False)
        w0 = cfg.seeg_warmup_steps
        pred = _predict_seeg_hga(params.seeg, diag.hga_dendritic[w0:], diag.y[w0:], cfg.seeg_readout_mode)
        y_assoc = jnp.mean(diag.y[w0:, :, assoc_idx, :], axis=2)
        return pred, y_assoc

    ev116, ev148, ev3500 = eval_batches_open
    with jax.default_matmul_precision(cfg.matmul_precision):
        p1, b1, erp1, bs1, bd1_full = _trial_feats(
            ev116[0], w_resp=win_resp_116, w_bold=win_bold_116, w_erp=win_erp_116, task_seed=116
        )
        p2, b2, _, bs2, bd2_full = _trial_feats(ev148[0], task_seed=148)
        p3, b3, _, bs3, bd3_full = _trial_feats(ev3500[0], task_seed=3500)
        pred_sp, y_assoc_sp = _eval_seeg_cond("speech", rule_sp)
        pred_mu, y_assoc_mu = _eval_seeg_cond("music", rule_mu) if "music_stim_val" in seeg_data else (None, None)
        pred_re, _ = _eval_seeg_cond("rest", rule_re, add_rest_noise=True) if "rest_stim_val" in seeg_data else (None, None)
        jax.block_until_ready(pred_sp)

    # OpenNeuro held-out metrics (both train and test reported explicitly for transparency!)
    t1 = ev116[1][:, 2:]
    p300_s = L_eeg @ (_masked_mean(erp1, t1) - _masked_mean(erp1, 1.0 - t1))
    if use_bold_op:
        d1_des = jnp.stack([t1, 1.0 - t1], axis=-1)
        b1_out = _bold_from_trials(b1, d1_des, jnp.mean(bd1_full[4:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=116)
        glm1 = b1_out["glm_betas"][0] - b1_out["glm_betas"][1]
        fc1_r = _fc_mat_corr(b1_out["fc_total"], openneuro_data["d116_test_fc"])
        fc1_resid_r = _fc_mat_corr(b1_out["fc_residual"], openneuro_data["d116_test_fc"])
    else:
        glm1 = _masked_mean(b1, t1) - _masked_mean(b1, 1.0 - t1)
        fc1_r = _fc_corr(bs1, openneuro_data["d116_test_fc"])
        fc1_resid_r = None
    m116 = {
        "beh_auroc": round(_compute_auroc_np(onp.asarray(p1), onp.asarray(t1)), 4),
        "train_glm_tgt_std_cos": round(float(_cos_sim(glm1, openneuro_data["d116_train_glm_tgt_std"])), 4),
        "test_glm_tgt_std_cos": round(float(_cos_sim(glm1, openneuro_data["d116_test_glm_tgt_std"])), 4),
        "test_p300_topo_cos": round(float(_cos_sim(p300_s, openneuro_data["d116_test_p300"])), 4),
        "test_fc_r": round(float(fc1_r), 4),
    }
    if fc1_resid_r is not None:
        m116["test_fc_resid_r"] = round(float(fc1_resid_r), 4)

    t2, lu2 = ev148[1][:, 2:], ev148[2][:, 2:]
    d2 = jnp.clip(1.0 - t2 - lu2, 0.0, 1.0)
    if use_bold_op:
        d2_des = jnp.stack([t2, lu2, d2], axis=-1)
        b2_out = _bold_from_trials(b2, d2_des, jnp.mean(bd2_full[4:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=148)
        glm2_td = b2_out["glm_betas"][0] - b2_out["glm_betas"][2]
        glm2_ld = b2_out["glm_betas"][1] - b2_out["glm_betas"][2]
        fc2_r = _fc_mat_corr(b2_out["fc_total"], openneuro_data["d148_test_fc"])
        fc2_resid_r = _fc_mat_corr(b2_out["fc_residual"], openneuro_data["d148_test_fc"])
    else:
        glm2_td = _masked_mean(b2, t2) - _masked_mean(b2, d2)
        glm2_ld = _masked_mean(b2, lu2) - _masked_mean(b2, d2)
        fc2_r = _fc_corr(bs2, openneuro_data["d148_test_fc"])
        fc2_resid_r = None
    p2_np, t2_np, lu2_np = onp.asarray(p2), onp.asarray(t2), onp.asarray(lu2)
    auroc_tl = _compute_auroc_np(
        onp.concatenate([p2_np[t2_np > 0.5], p2_np[lu2_np > 0.5]]),
        onp.concatenate([onp.ones(int((t2_np > 0.5).sum())), onp.zeros(int((lu2_np > 0.5).sum()))]),
    )
    m148 = {
        "beh_auroc": round(_compute_auroc_np(p2_np, t2_np), 4),
        "beh_tgt_vs_lure_auroc": round(auroc_tl, 4),
        "train_glm_tgt_dist_cos": round(float(_cos_sim(glm2_td, openneuro_data["d148_train_glm_tgt_dist"])), 4),
        "test_glm_tgt_dist_cos": round(float(_cos_sim(glm2_td, openneuro_data["d148_test_glm_tgt_dist"])), 4),
        "train_glm_lure_dist_cos": round(float(_cos_sim(glm2_ld, openneuro_data["d148_train_glm_lure_dist"])), 4),
        "test_glm_lure_dist_cos": round(float(_cos_sim(glm2_ld, openneuro_data["d148_test_glm_lure_dist"])), 4),
        "test_fc_r": round(float(fc2_r), 4),
    }
    if fc2_resid_r is not None:
        m148["test_fc_resid_r"] = round(float(fc2_resid_r), 4)

    t3, arr3, conj3 = ev3500[1][:, 2:], ev3500[2][:, 2:], ev3500[3][:, 2:]
    if use_bold_op:
        d3_des = jnp.stack(
            [arr3 * conj3, arr3 * (1.0 - conj3), (1.0 - arr3) * conj3, (1.0 - arr3) * (1.0 - conj3)],
            axis=-1,
        )
        b3_out = _bold_from_trials(
            b3, d3_des, jnp.mean(bd3_full[T_CUE - 2 : T_CUE], axis=(0, 1)), cfg.bold_mode, seed=3500
        )
        b3_gb = b3_out["glm_betas"]
        glm3_as = 0.5 * (b3_gb[0] + b3_gb[1]) - 0.5 * (b3_gb[2] + b3_gb[3])
        glm3_cf = 0.5 * (b3_gb[0] + b3_gb[2]) - 0.5 * (b3_gb[1] + b3_gb[3])
        fc3_r = _fc_mat_corr(b3_out["fc_total"], openneuro_data["d3500_test_fc"])
        fc3_resid_r = _fc_mat_corr(b3_out["fc_residual"], openneuro_data["d3500_test_fc"])
    else:
        glm3_as = _masked_mean(b3, arr3) - _masked_mean(b3, 1.0 - arr3)
        glm3_cf = _masked_mean(b3, conj3) - _masked_mean(b3, 1.0 - conj3)
        fc3_r = _fc_corr(bs3, openneuro_data["d3500_test_fc"])
        fc3_resid_r = None
    m3500 = {
        "beh_auroc": round(_compute_auroc_np(onp.asarray(p3), onp.asarray(t3)), 4),
        "train_glm_arr_sng_cos": round(float(_cos_sim(glm3_as, openneuro_data["d3500_train_glm_arr_sng"])), 4),
        "test_glm_arr_sng_cos": round(float(_cos_sim(glm3_as, openneuro_data["d3500_test_glm_arr_sng"])), 4),
        "train_glm_conj_feat_cos": round(float(_cos_sim(glm3_cf, openneuro_data["d3500_train_glm_conj_feat"])), 4),
        "test_glm_conj_feat_cos": round(float(_cos_sim(glm3_cf, openneuro_data["d3500_test_glm_conj_feat"])), 4),
        "test_fc_r": round(float(fc3_r), 4),
    }
    if fc3_resid_r is not None:
        m3500["test_fc_resid_r"] = round(float(fc3_resid_r), 4)

    # Leak-free sEEG held-out metrics (using top10_train_idx selected strictly on train!)
    def _summarize_seeg(cond: str, pred_tbn: jax.Array):
        w0 = cfg.seeg_warmup_steps
        pw = seeg_data[f"{cond}_parcel_weight"]
        cov_eval = onp.asarray(seeg_data[f"{cond}_parcel_cov_eval"]).astype(bool)
        top10_tr = onp.asarray(seeg_data[f"{cond}_top10_train_idx"]).astype(onp.int32)
        val_ceil = onp.asarray(seeg_data[f"{cond}_parcel_val_unseen_r"])
        # _eval_seeg_cond already trimmed prediction warmup; trim targets once too.
        pred_etn = jnp.swapaxes(pred_tbn, 0, 1)
        tr_scores = score_seeg(pred_etn, seeg_data[f"{cond}_hga_val_traincohort"][:, w0:],
                               cov_eval, parcel_weights=pw, top10_indices=top10_tr,
                               auditory_indices=AUDITORY_TEMPORAL_NODES)
        un_scores = score_seeg(pred_etn, seeg_data[f"{cond}_hga_val_unseencohort"][:, w0:],
                               cov_eval, parcel_weights=pw, top10_indices=top10_tr,
                               auditory_indices=AUDITORY_TEMPORAL_NODES)
        def metric(subset, name="r"):
            return round(float(un_scores[subset][name]), 4)
        dyn = _compute_dynamical_summary(onp.asarray(pred_tbn), cov_eval, dt_s=cfg.dt_ms / 1000.0)
        top10_cov = cov_eval & onp.isin(onp.arange(n_regions), top10_tr)
        rh_t10 = float(onp.mean(val_ceil[top10_cov])) if top10_cov.any() else 0.0
        rh_cov = float(onp.mean(val_ceil[cov_eval])) if cov_eval.any() else 0.0
        return {
            "val_r_cov_unseen": metric("covered"),
            "val_r_cov_traincohort": round(float(tr_scores["covered"]["r"]), 4),
            "val_r_top10_tr_unseen": metric("top10"),
            "val_r_covered_minus_top10_unseen": metric("covered_minus_top10"),
            "val_r_auditory_unseen": metric("auditory"),
            "val_r_non_auditory_anat_unseen": metric("non_auditory_anat"),
            # Legacy aliases: 'nonaud' historically meant covered minus train top10,
            # NOT an anatomical complement. New consumers should use explicit names.
            "val_r_nonaud_unseen": metric("covered_minus_top10"),
            "val_r_aud_temp_unseen": metric("auditory"),
            "scores_unseen": {k: {m: round(float(v), 6) for m, v in scores.items()}
                              for k, scores in un_scores.items()},
            "emp_split_half_r_top10_tr": round(rh_t10, 4),
            "emp_split_half_r_cov": round(rh_cov, 4),
            "est_noiseless_ceiling_top10_tr": round(float(onp.sqrt(max(rh_t10, 0.0))), 4),
            "est_noiseless_ceiling_cov": round(float(onp.sqrt(max(rh_cov, 0.0))), 4),
            "val_mse_unseen": metric("covered", "weighted_mse"),
            "val_r2_pooled_unseen": metric("covered", "r2_pooled"),
            "val_r2_mean_parcel_unseen": metric("covered", "r2_mean_parcel"),
            "sim_dynamics": dyn,
        }

    out: Dict[str, Any] = {
        "ds000116_test": m116,
        "ds000148_test": m148,
        "ds003500_test": m3500,
        "seeg_speech_val": _summarize_seeg("speech", pred_sp),
    }
    if params.pred_head is not None and "speech_nextword_tgt_val" in seeg_data:
        _, nw_cos = _predictive_contrastive_loss(
            y_assoc_sp, params.pred_head.W_lex_pred, params.pred_head.b_lex_pred,
            seeg_data["speech_nextword_tgt_val"], seeg_data["speech_nextword_mask_val"], cfg.seeg_warmup_steps,
        )
        out["seeg_speech_val"]["val_nextword_cos"] = round(float(nw_cos), 4)
    if pred_mu is not None:
        out["seeg_music_val"] = _summarize_seeg("music", pred_mu)
        if params.pred_head is not None and "music_nextchroma_tgt_val" in seeg_data:
            _, mc_cos = _predictive_contrastive_loss(
                y_assoc_mu, params.pred_head.W_music_pred, params.pred_head.b_music_pred,
                seeg_data["music_nextchroma_tgt_val"], seeg_data["music_nextchroma_mask_val"], cfg.seeg_warmup_steps,
            )
            out["seeg_music_val"]["val_nextchroma_cos"] = round(float(mc_cos), 4)
    if pred_re is not None:
        cov_re = onp.asarray(seeg_data["rest_parcel_cov_eval"]).astype(bool)
        w0 = cfg.seeg_warmup_steps
        emp_re = onp.asarray(jnp.swapaxes(seeg_data["rest_hga_val_unseencohort"], 0, 1)[w0:])
        out["seeg_rest_val"] = {
            "sim_dynamics": _compute_dynamical_summary(onp.asarray(pred_re), cov_re, dt_s=cfg.dt_ms / 1000.0),
            "emp_dynamics": _compute_dynamical_summary(emp_re, cov_re, dt_s=cfg.dt_ms / 1000.0),
        }

    def _glm_scores(contrasts):
        """Log both splits whenever present, independently of training switches."""
        scores = {}
        for name, (prediction, target_template) in contrasts.items():
            for split in ("train", "test"):
                key = target_template.format(split=split)
                if key in openneuro_data:
                    scores[f"{split}_glm_{name}_cos"] = round(float(_cos_sim(prediction, openneuro_data[key])), 4)
        return scores

    # --- Extended 6 Open-fMIND tasks (P1..P6) evaluation when targets & batches are present ---
    ext_b = eval_batches_ext or {}
    with jax.default_matmul_precision(cfg.matmul_precision):
        # P1: ds000030 Stop-Signal
        if "stopsignal" in ext_b and "d30_test_glm_stop_go" in openneuro_data:
            b_st_in = ext_b["stopsignal"]
            win_stop = jnp.asarray([onp.arange(T_CUE + j * T_TRIAL_STOP + 2, T_CUE + j * T_TRIAL_STOP + 9) for j in range(N_TRIALS)])
            st0_s = make_zero_state(b_st_in[0].shape[1], hp, max_lag)
            _, d_st = rollout_multitask(core_mat, static, st0_s, _add_intrinsic_noise_eval(b_st_in[0], 301), hp, use_checkpoint=False)
            m1_rh = jnp.mean(d_st.y[:, :, m1_rh_idx, 0], axis=-1)
            m1_lh = jnp.mean(d_st.y[:, :, m1_lh_idx, 0], axis=-1)
            pl = jax.nn.sigmoid(core_mat.readout_scale * jnp.transpose(m1_rh[win_stop, :], (2, 0, 1)) + core_mat.readout_bias)[:, 2:, :]
            pr = jax.nn.sigmoid(core_mat.readout_scale * jnp.transpose(m1_lh[win_stop, :], (2, 0, 1)) + core_mat.readout_bias)[:, 2:, :]
            bd_st = d_st.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_st.y ** 2, axis=-1) + 1e-8)
            bt_st = jnp.swapaxes(jnp.mean(bd_st[win_stop, :, :], axis=1), 0, 1)[:, 2:, :]
            bc_st = jnp.mean(bd_st[4:T_CUE, :, :], axis=(0, 1))
            pl_np, pr_np = onp.asarray(pl), onp.asarray(pr)
            gd_np, is_np, ssd_np = onp.asarray(b_st_in[1][:, 2:]), onp.asarray(b_st_in[2][:, 2:]), onp.asarray(b_st_in[3][:, 2:])
            p_peak = onp.maximum(pl_np, pr_np).max(axis=-1)
            resp_s = p_peak >= 0.5
            pl_m, pr_m = pl_np[:, :, :5].mean(axis=-1), pr_np[:, :, :5].mean(axis=-1)
            pred_d = (pr_m > pl_m).astype(onp.float32)
            go_m, st_m = is_np < 0.5, is_np > 0.5
            go_tgt = onp.where(gd_np[go_m] < 0.5, pl_m[go_m], pr_m[go_m])
            go_nt = onp.where(gd_np[go_m] < 0.5, pr_m[go_m], pl_m[go_m])
            go_auroc = _compute_auroc_np(onp.concatenate([go_tgt, go_nt]), onp.concatenate([onp.ones(len(go_tgt)), onp.zeros(len(go_nt))]))
            sv_auroc = _compute_auroc_np(onp.concatenate([p_peak[go_m], p_peak[st_m]]), onp.concatenate([onp.ones(int(go_m.sum())), onp.zeros(int(st_m.sum()))]))
            is_st_j, is_go_j, ssd_j = b_st_in[2][:, 2:], 1.0 - b_st_in[2][:, 2:], b_st_in[3][:, 2:]
            # Post-stop reactive inhibition accuracy (causally valid: tau >= ssd + 2, after stop signal arrives)
            tau_vals = onp.arange(2, 9)[None, None, :]
            post_mask = tau_vals >= (ssd_np[..., None] + 2)
            p_max_both = onp.maximum(pl_np, pr_np)
            post_peak = onp.where(post_mask, p_max_both, 0.0).max(axis=-1)
            post_inh = post_peak < 0.5
            # Align GLM masks with training loss (early_j: ssd<=2 vs late_j: ssd>=3) so train/eval are consistent
            early_j = is_st_j * (ssd_j <= 2).astype(jnp.float32)
            late_j = is_st_j * (ssd_j >= 3).astype(jnp.float32)
            if use_bold_op:
                st_out = _bold_from_trials(
                    bt_st, jnp.stack([early_j, late_j, is_go_j], axis=-1), bc_st, cfg.bold_mode, seed=301
                )
                glm_sg = st_out["glm_betas"][0] - st_out["glm_betas"][2]
                glm_us = st_out["glm_betas"][1] - st_out["glm_betas"][0]
                glm_gb = st_out["glm_betas"][2]
                st_fc_r = _fc_mat_corr(st_out["fc_total"], openneuro_data["d30_test_fc"])
                st_fc_resid_r = _fc_mat_corr(st_out["fc_residual"], openneuro_data["d30_test_fc"])
            else:
                glm_sg = _masked_mean(bt_st, early_j) - _masked_mean(bt_st, is_go_j)
                glm_us = _masked_mean(bt_st, late_j) - _masked_mean(bt_st, early_j)
                glm_gb = _masked_mean(bt_st, is_go_j) - bc_st
                st_fc_r = _fc_corr(bd_st[T_CUE:], openneuro_data["d30_test_fc"])
                st_fc_resid_r = None
            m_stop = {
                "go_dir_acc": round(float(onp.mean(resp_s[go_m] & (pred_d[go_m] == gd_np[go_m]))), 4) if go_m.any() else 0.0,
                "go_auroc": round(go_auroc, 4),
                "stop_post_inh_acc": round(float(onp.mean(post_inh[st_m])), 4) if st_m.any() else 0.0,
                "stop_full_win_inh_acc": round(float(onp.mean(~resp_s[st_m])), 4) if st_m.any() else 0.0,
                "stop_vs_go_auroc": round(sv_auroc, 4),
                **_glm_scores({
                    "stop_go": (glm_sg, "d30_{split}_glm_stop_go"),
                    "unsucc_succ": (glm_us, "d30_{split}_glm_unsucc_succ"),
                    "go_base": (glm_gb, "d30_{split}_glm_go_base"),
                }),
                "test_fc_r": round(float(st_fc_r), 4),
            }
            if st_fc_resid_r is not None:
                m_stop["test_fc_resid_r"] = round(float(st_fc_resid_r), 4)
            out["ds000030_stopsignal_test"] = m_stop

        # P2: ds004302 Speech Hierarchy
        if "d4302_hc_test_sent_gt_rev" in openneuro_data and cfg.w_4302 > 0.0:
            rng_43 = onp.random.default_rng(2026)
            sp_val_np = onp.asarray(seeg_data["speech_stim_val"])
            b_ev = sp_val_np.shape[0]
            stim_4c = make_ds004302_speech_hierarchy_batch(sp_val_np, rng_43, B=None, t_steps=None)
            ext_4c = _build_audio_ext_seq(params.seeg, stim_4c, n_regions, a1_idx, pfc_idx, rule_sp)
            _, d_4c = rollout_multitask(core_mat, static, make_zero_state(stim_4c.shape[0], hp, max_lag), ext_4c, hp, use_checkpoint=False)
            w0 = cfg.seeg_warmup_steps
            b_4c = d_4c.hga_dendritic[w0:] + 0.5 * jnp.sqrt(jnp.mean(d_4c.y[w0:] ** 2, axis=-1) + 1e-8)
            if use_bold_op:
                ep_b4n = jnp.swapaxes(jnp.mean(b_4c.reshape(b_4c.shape[0], 4, b_ev, n_regions), axis=0), 0, 1)
                des_4c = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, :, :], (b_ev, 4, 4))
                o43 = _bold_from_trials(ep_b4n, des_4c, None, cfg.bold_mode, seed=4302)
                m_4c = o43["glm_betas"]
                fc43_r = _fc_mat_corr(o43["fc_total"], openneuro_data["d4302_hc_test_fc"])
                fc43_resid_r = _fc_mat_corr(o43["fc_residual"], openneuro_data["d4302_hc_test_fc"])
            else:
                m_4c = jnp.mean(b_4c.reshape(b_4c.shape[0], 4, b_ev, n_regions), axis=(0, 2))
                fc43_r = _fc_corr(b_4c, openneuro_data["d4302_hc_test_fc"])
                fc43_resid_r = None
            contrasts = {
                "sent_rev": (m_4c[0] - m_4c[2], "d4302_hc_{split}_sent_gt_rev"),
                "sent_word": (m_4c[0] - m_4c[1], "d4302_hc_{split}_sent_gt_word"),
                "word_rev": (m_4c[1] - m_4c[2], "d4302_hc_{split}_word_gt_rev"),
                "rev_wn": (m_4c[2] - m_4c[3], "d4302_hc_{split}_rev_gt_wn"),
                "sent_wn": (m_4c[0] - m_4c[3], "d4302_hc_{split}_sent_gt_wn"),
                "word_wn": (m_4c[1] - m_4c[3], "d4302_hc_{split}_word_gt_wn"),
            }
            scores_43 = _glm_scores(contrasts)
            # Keep historical P2 keys as aliases of the canonical train/test_glm keys.
            for name, (_, template) in contrasts.items():
                for split in ("train", "test"):
                    key = f"{split}_glm_{name}_cos"
                    if key in scores_43:
                        legacy_name = template.format(split=split).removeprefix("d4302_hc_")
                        scores_43[f"{legacy_name}_cos"] = scores_43[key]
            m_43 = {
                **scores_43,
                "test_fc_r": round(float(fc43_r), 4),
            }
            if fc43_resid_r is not None:
                m_43["test_fc_resid_r"] = round(float(fc43_resid_r), 4)
            out["ds004302_test"] = m_43

        # P3: ds000030 Task-Switch
        if "taskswitch" in ext_b and "d030sw_test_glm_sw_ns" in openneuro_data:
            b_sw = ext_b["taskswitch"]
            wr_sw = jnp.asarray([onp.arange(T_CUE_SW + j * T_TRIAL_SW + 8, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)])
            wf_sw = jnp.asarray([onp.arange(T_CUE_SW + j * T_TRIAL_SW + 1, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)])
            ws_sw = jnp.asarray([onp.arange(T_CUE_SW + j * T_TRIAL_SW + 7, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)])
            _, d_sw = rollout_multitask(core_mat, static, make_zero_state(b_sw[0].shape[1], hp, max_lag), _add_intrinsic_noise_eval(b_sw[0], 303), hp, use_checkpoint=False)
            m1_sw = jnp.mean(d_sw.y[:, :, m1_idx, 0], axis=-1)
            lg_sw = (core_mat.readout_scale * jnp.mean(m1_sw[wr_sw, :], axis=1).T + core_mat.readout_bias)[:, 1:]
            p_sw = jax.nn.sigmoid(lg_sw)
            bd_sw = d_sw.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_sw.y ** 2, axis=-1) + 1e-8)
            bf_sw = jnp.swapaxes(jnp.mean(bd_sw[wf_sw, :, :], axis=1), 0, 1)[:, 1:]
            bs_sw = jnp.swapaxes(jnp.mean(bd_sw[ws_sw, :, :], axis=1), 0, 1)[:, 1:]
            t_sw, m_sw, m_in, m_lo = b_sw[1][:, 1:], b_sw[2][:, 1:], b_sw[3][:, 1:], b_sw[4][:, 1:]
            p_np, t_np = onp.asarray(p_sw), onp.asarray(t_sw) > 0.5
            sw_np, in_np = onp.asarray(m_sw) > 0.5, onp.asarray(m_in) > 0.5
            corr = (p_np >= 0.5) == t_np
            if use_bold_op:
                sw_des = jnp.stack([jnp.ones_like(m_sw), m_sw - 0.5, m_in - 0.5, m_lo - 0.5], axis=-1)
                sw_out = _bold_from_trials(bf_sw, sw_des, jnp.mean(bd_sw[2:T_CUE_SW], axis=(0, 1)), cfg.bold_mode, seed=303)
                glm_sw, glm_in, glm_lo = sw_out["glm_betas"][1], sw_out["glm_betas"][2], sw_out["glm_betas"][3]
                sw_fc_r = _fc_mat_corr(sw_out["fc_total"], openneuro_data["d030sw_test_fc"])
                sw_fc_resid_r = _fc_mat_corr(sw_out["fc_residual"], openneuro_data["d030sw_test_fc"])
            else:
                glm_sw = _masked_mean(bf_sw, m_sw) - _masked_mean(bf_sw, 1.0 - m_sw)
                glm_in = _masked_mean(bs_sw, m_in) - _masked_mean(bs_sw, 1.0 - m_in)
                glm_lo = _masked_mean(bf_sw, m_lo) - _masked_mean(bf_sw, 1.0 - m_lo)
                sw_fc_r = _fc_corr(bd_sw[T_CUE_SW:], openneuro_data["d030sw_test_fc"])
                sw_fc_resid_r = None
            m_sw_out = {
                "beh_auroc": round(_compute_auroc_np(p_np, onp.asarray(t_sw)), 4),
                "beh_acc_all": round(float(onp.mean(corr)), 4),
                "beh_acc_sw": round(float(onp.mean(corr[sw_np])), 4) if sw_np.any() else 0.0,
                "beh_acc_incong": round(float(onp.mean(corr[in_np])), 4) if in_np.any() else 0.0,
                "beh_acc_sw_incong": round(float(onp.mean(corr[sw_np & in_np])), 4) if (sw_np & in_np).any() else 0.0,
                "train_glm_sw_ns_cos": round(float(_cos_sim(glm_sw, openneuro_data["d030sw_train_glm_sw_ns"])), 4),
                "test_glm_sw_ns_cos": round(float(_cos_sim(glm_sw, openneuro_data["d030sw_test_glm_sw_ns"])), 4),
                "train_glm_incong_cong_cos": round(float(_cos_sim(glm_in, openneuro_data["d030sw_train_glm_incong_cong"])), 4),
                "test_glm_incong_cong_cos": round(float(_cos_sim(glm_in, openneuro_data["d030sw_test_glm_incong_cong"])), 4),
                "test_glm_long_short_csi_cos": round(float(_cos_sim(glm_lo, openneuro_data["d030sw_test_glm_long_short_csi"])), 4),
                "test_fc_r": round(float(sw_fc_r), 4),
            }
            if sw_fc_resid_r is not None:
                m_sw_out["test_fc_resid_r"] = round(float(sw_fc_resid_r), 4)
            out["ds000030_taskswitch_test"] = m_sw_out

        # P4: ds001715 DTS
        if "dts" in ext_b and "dts_test_fc" in openneuro_data:
            b_d = ext_b["dts"]
            w_dts = jnp.asarray([onp.arange(T_CUE_DTS + j * T_TRIAL_DTS, T_CUE_DTS + j * T_TRIAL_DTS + T_ON_DTS) for j in range(N_TRIALS_DTS)])
            _, d_d = rollout_multitask(core_mat, static, make_zero_state(b_d[0].shape[1], hp, max_lag), _add_intrinsic_noise_eval(b_d[0], 1715), hp, use_checkpoint=False)
            l_ch = min(DTS_M1_LEFT_CH, hp.d_model - 1)
            dv_tb = core_mat.readout_scale * (jnp.mean(d_d.y[:, :, m1_idx, 0], axis=-1) - jnp.mean(d_d.y[:, :, m1_idx, l_ch], axis=-1))
            dv_tr = onp.asarray(jnp.transpose(dv_tb[w_dts, :], (2, 0, 1)))
            p_r = 1.0 / (1.0 + onp.exp(-onp.clip(dv_tr[:, :, 4:].mean(axis=-1), -20.0, 20.0)))
            vm = onp.asarray(b_d[2]) > 0.5
            lbl_d = onp.asarray(b_d[1])
            bd_d = d_d.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_d.y ** 2, axis=-1) + 1e-8)
            bt_d = jnp.swapaxes(jnp.mean(bd_d[w_dts[:, 2:], :, :], axis=1), 0, 1)
            u_w = b_d[3] - jnp.mean(b_d[3])
            if use_bold_op:
                dts_des = jnp.stack([jnp.ones_like(u_w), u_w, b_d[4] - 0.5, b_d[5] - 0.5], axis=-1)
                dts_out = _bold_from_trials(bt_d, dts_des, jnp.mean(bd_d[:T_CUE_DTS], axis=(0, 1)), cfg.bold_mode, seed=1715)
                glm_u, glm_c, glm_rw = dts_out["glm_betas"][1], dts_out["glm_betas"][2], dts_out["glm_betas"][3]
                dts_fc_r = _fc_mat_corr(dts_out["fc_total"], openneuro_data["dts_test_fc"])
                dts_fc_resid_r = _fc_mat_corr(dts_out["fc_residual"], openneuro_data["dts_test_fc"])
            else:
                glm_u = jnp.sum(bt_d * u_w[..., None], axis=(0, 1)) / (jnp.sum(u_w * u_w) + 1e-6)
                glm_c = _masked_mean(bt_d, b_d[4]) - _masked_mean(bt_d, 1.0 - b_d[4])
                glm_rw = _masked_mean(bt_d, b_d[5]) - _masked_mean(bt_d, 1.0 - b_d[5])
                dts_fc_r = _fc_corr(bd_d[T_CUE_DTS:], openneuro_data["dts_test_fc"])
                dts_fc_resid_r = None
            m_dts = {
                "beh_auroc": round(_compute_auroc_np(p_r[vm], lbl_d[vm]), 4),
                "beh_acc_ev_opt": round(float(onp.mean((p_r[vm] >= 0.5) == (lbl_d[vm] > 0.5))), 4),
                "train_glm_unc_cos": round(float(_cos_sim(glm_u, openneuro_data["dts_train_glm_unc"])), 4),
                "test_glm_unc_cos": round(float(_cos_sim(glm_u, openneuro_data["dts_test_glm_unc"])), 4),
                "train_glm_conf_cos": round(float(_cos_sim(glm_c, openneuro_data["dts_train_glm_conf"])), 4),
                "test_glm_conf_cos": round(float(_cos_sim(glm_c, openneuro_data["dts_test_glm_conf"])), 4),
                "test_glm_rewdiff_cos": round(float(_cos_sim(glm_rw, openneuro_data["dts_test_glm_rewdiff"])), 4),
                "test_fc_r": round(float(dts_fc_r), 4),
            }
            if dts_fc_resid_r is not None:
                m_dts["test_fc_resid_r"] = round(float(dts_fc_resid_r), 4)
            out["ds001715_dts_test"] = m_dts

        # P5: ds000030 BART
        if "bart" in ext_b and "bart_test_fc" in openneuro_data:
            b_ba = ext_b["bart"]
            _, d_ba = rollout_multitask(core_mat, static, make_zero_state(b_ba[0].shape[1], hp, max_lag), _add_intrinsic_noise_eval(b_ba[0], 305), hp, use_checkpoint=False)
            m1_ba = jnp.mean(d_ba.y[:, :, m1_idx, 0], axis=-1)
            p_ba = jax.nn.sigmoid(core_mat.readout_scale * jnp.mean(m1_ba[win_idx, :], axis=1).T + core_mat.readout_bias)
            bd_ba = d_ba.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_ba.y ** 2, axis=-1) + 1e-8)
            bt_ba = jnp.swapaxes(jnp.mean(bd_ba[win_idx, :, :], axis=1), 0, 1)
            dec_m = onp.asarray(b_ba[2]) > 0.5
            acc_b, exp_b, cash_b, pv_b = b_ba[3], b_ba[4], b_ba[5], b_ba[6]
            p_m = jnp.sum(pv_b * acc_b) / (jnp.sum(acc_b) + 1e-6)
            w_r = (pv_b - p_m) * acc_b
            if use_bold_op:
                ba_des = jnp.stack([acc_b, w_r, exp_b, cash_b], axis=-1)
                ba_out = _bold_from_trials(bt_ba, ba_des, jnp.mean(bd_ba[2:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=305)
                glm_rk = ba_out["glm_betas"][1]
                glm_ea = ba_out["glm_betas"][2] - ba_out["glm_betas"][0]
                glm_ca = ba_out["glm_betas"][3] - ba_out["glm_betas"][0]
                ba_fc_r = _fc_mat_corr(ba_out["fc_total"], openneuro_data["bart_test_fc"])
                ba_fc_resid_r = _fc_mat_corr(ba_out["fc_residual"], openneuro_data["bart_test_fc"])
            else:
                glm_rk = jnp.sum(bt_ba * w_r[..., None], axis=(0, 1)) / (jnp.sum(jnp.abs(w_r)) + 1e-6)
                glm_ea = _masked_mean(bt_ba, exp_b) - _masked_mean(bt_ba, acc_b)
                glm_ca = _masked_mean(bt_ba, cash_b) - _masked_mean(bt_ba, acc_b)
                ba_fc_r = _fc_corr(bd_ba[T_CUE:], openneuro_data["bart_test_fc"])
                ba_fc_resid_r = None
            m_bart = {
                "beh_cash_vs_pump_auroc": round(_compute_auroc_np(onp.asarray(p_ba)[dec_m], onp.asarray(b_ba[1])[dec_m]), 4),
                **_glm_scores({
                    "risk_param": (glm_rk, "bart_{split}_glm_risk_param"),
                    "explode_accept": (glm_ea, "bart_{split}_glm_explode_accept"),
                    "cashout_accept": (glm_ca, "bart_{split}_glm_cashout_accept"),
                }),
                "test_fc_r": round(float(ba_fc_r), 4),
            }
            if ba_fc_resid_r is not None:
                m_bart["test_fc_resid_r"] = round(float(ba_fc_resid_r), 4)
            out["ds000030_bart_test"] = m_bart

        # P6: ds000212 ASD ToM & Moral Intention
        if "ds212" in ext_b and "d212_test_fb_belief_photo" in openneuro_data:
            b_2 = ext_b["ds212"]
            wr_2 = jnp.asarray([onp.arange(T_CUE + e * T_EP_212 + 10, T_CUE + e * T_EP_212 + 14) for e in range(N_EP_212)])
            wb_2 = jnp.asarray([onp.arange(T_CUE + e * T_EP_212 + 5, T_CUE + e * T_EP_212 + 14) for e in range(N_EP_212)])
            _, d_2 = rollout_multitask(core_mat, static, make_zero_state(b_2[0].shape[1], hp, max_lag), _add_intrinsic_noise_eval(b_2[0], 212), hp, use_checkpoint=False)
            m1_2 = jnp.mean(d_2.y[:, :, m1_idx, 0], axis=-1)
            p_2 = jax.nn.sigmoid(core_mat.readout_scale * jnp.mean(m1_2[wr_2, :], axis=1).T + core_mat.readout_bias)
            bd_2 = d_2.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(d_2.y ** 2, axis=-1) + 1e-8)
            be_2 = jnp.swapaxes(jnp.mean(bd_2[wb_2, :, :], axis=1), 0, 1)
            p2_np, t2_np = onp.asarray(p_2), onp.asarray(b_2[1])
            bel_np, cf_np, ut_np = onp.asarray(b_2[2]), onp.asarray(b_2[7]), onp.asarray(b_2[8])
            mbc = (bel_np > 0.5) & (cf_np > 0.5)
            mpc = (bel_np < 0.5) & (cf_np > 0.5)
            mut = ut_np > 0.5
            if use_bold_op:
                d2_des = jnp.stack([jnp.ones_like(b_2[2]), b_2[2] - 0.5, b_2[3] - b_2[4], b_2[5] - b_2[6]], axis=-1)
                o2 = _bold_from_trials(be_2, d2_des, jnp.mean(bd_2[2:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=212)
                g2_fb, g2_ai, g2_hn = o2["glm_betas"][1], o2["glm_betas"][2], o2["glm_betas"][3]
                fc212_r = _fc_mat_corr(o2["fc_total"], openneuro_data["d212_test_fc"])
                fc212_resid_r = _fc_mat_corr(o2["fc_residual"], openneuro_data["d212_test_fc"])
            else:
                g2_fb = _masked_mean(be_2, b_2[2]) - _masked_mean(be_2, 1.0 - b_2[2])
                g2_ai = _masked_mean(be_2, b_2[3]) - _masked_mean(be_2, b_2[4])
                g2_hn = _masked_mean(be_2, b_2[5]) - _masked_mean(be_2, b_2[6])
                fc212_r = _fc_corr(bd_2[T_CUE:], openneuro_data["d212_test_fc"])
                fc212_resid_r = None
            m_212 = {
                "beh_auroc_all": round(_compute_auroc_np(p2_np, t2_np), 4),
                "beh_auroc_belief_conflict": round(_compute_auroc_np(p2_np[mbc], t2_np[mbc]), 4) if mbc.any() else 0.5,
                "beh_auroc_photo_conflict": round(_compute_auroc_np(p2_np[mpc], t2_np[mpc]), 4) if mpc.any() else 0.5,
                "beh_auroc_upd_true": round(_compute_auroc_np(p2_np[mut], t2_np[mut]), 4) if mut.any() else 0.5,
                "train_glm_fb_belief_photo_cos": round(float(_cos_sim(g2_fb, openneuro_data["d212_train_fb_belief_photo"])), 4),
                "test_glm_fb_belief_photo_cos": round(float(_cos_sim(g2_fb, openneuro_data["d212_test_fb_belief_photo"])), 4),
                "train_glm_dis_acc_int_harm_cos": round(float(_cos_sim(g2_ai, openneuro_data["d212_train_dis_acc_int_harm"])), 4),
                "test_glm_dis_acc_int_harm_cos": round(float(_cos_sim(g2_ai, openneuro_data["d212_test_dis_acc_int_harm"])), 4),
                "train_glm_dis_harm_neutral_cos": round(float(_cos_sim(g2_hn, openneuro_data["d212_train_dis_harm_neutral"])), 4),
                "test_glm_dis_harm_neutral_cos": round(float(_cos_sim(g2_hn, openneuro_data["d212_test_dis_harm_neutral"])), 4),
                "test_fc_r": round(float(fc212_r), 4),
            }
            if fc212_resid_r is not None:
                m_212["test_fc_resid_r"] = round(float(fc212_resid_r), 4)
            out["ds000212_tom_test"] = m_212

    return out


def train_multitask(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    openneuro_npz: Dict[str, onp.ndarray],
    seeg_npz: Dict[str, onp.ndarray],
    verbose: bool = True,
) -> Tuple[UnifiedParams, MultiTaskStatic, Dict[str, Any]]:
    """Run unified multi-task GPU training and return `(params, static, report)`."""
    _validate_trainer_config(cfg)
    t_start = time.perf_counter()
    c_anat = anatomy["c_anat"]
    lengths = anatomy["lengths"]
    h_lvl = anatomy["h_lvl"]
    ras_17 = anatomy["ras_17"]
    n_regions = int(c_anat.shape[0])

    data_metadata: Dict[str, Any] = {}
    open_dev: Dict[str, jax.Array] = {}
    for k, v in openneuro_npz.items():
        arr = onp.asarray(v)
        if arr.dtype.kind in ("U", "S", "O"):
            data_metadata[k] = arr.item() if arr.ndim == 0 else arr.tolist()
        else:
            open_dev[k] = jnp.asarray(arr, dtype=jnp.float32)

    # Slice stimulus features (16 fast vs 32 fast+TRIBE) consistently across all sEEG conditions
    seeg_proc: Dict[str, onp.ndarray] = {}
    for k, v in seeg_npz.items():
        arr = onp.asarray(v)
        if arr.dtype.kind in ("U", "S", "O"):
            data_metadata[k] = arr.item() if arr.ndim == 0 else arr.tolist()
            continue
        if k.startswith("music_pred_") and arr.ndim == 0:
            data_metadata[k] = arr.item()
        if k.endswith("_stim_train") or k.endswith("_stim_val"):
            seeg_proc[k] = _slice_stim_features(arr, cfg.use_tribe_features)
        else:
            seeg_proc[k] = arr

    seeg_dev = {
        k: jnp.asarray(
            v,
            dtype=jnp.bool_ if v.dtype == onp.bool_ else (jnp.int32 if onp.issubdtype(v.dtype, onp.integer) else jnp.float32),
        )
        for k, v in seeg_proc.items()
    }
    L_eeg = build_dipole_eeg_leadfield(ras_17, onp.asarray(openneuro_npz["d116_eeg_xyz"]))

    n_audio_feats = int(seeg_proc["speech_stim_train"].shape[-1])
    music_pred_dim = (
        int(seeg_proc["music_nextchroma_tgt_train"].shape[-1])
        if "music_nextchroma_tgt_train" in seeg_proc
        else 12
    )
    params, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), c_anat, lengths, h_lvl,
        n_audio_feats=n_audio_feats, music_pred_dim=music_pred_dim,
    )
    freeze_embed = cfg.region_basis_mode == "harmonic"
    use_bold_op = cfg.bold_mode in ("hrf", "bw")
    p_counts = count_trainable_params(
        params,
        freeze_region_embed=freeze_embed,
        c_anat=static.C_anat,
        precision_mode=cfg.precision_mode,
        freeze_conn_mult=cfg.freeze_conn_mult,
        tie_node_bias=cfg.tie_node_bias,
        tie_prec_beta=cfg.tie_prec_beta,
        seeg_readout_mode=cfg.seeg_readout_mode,
    )

    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    m1_lh_idx = jnp.asarray([i for i in M1_LH_NODES if i < n_regions] or [0], dtype=jnp.int32)
    m1_rh_idx = jnp.asarray([i for i in M1_RH_NODES if i < n_regions] or [0], dtype=jnp.int32)
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    assoc_idx = jnp.asarray([i for i in ASSOC_PRED_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    win_resp_116, win_bold_116, win_erp_116 = _ds000116_trial_windows(cfg.p300_window_mode)
    win_stop_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL_STOP + 2, T_CUE + j * T_TRIAL_STOP + 9) for j in range(N_TRIALS)]
    )
    tau_stop_grid = jnp.arange(2, 9, dtype=jnp.int32)[None, None, :]
    win_resp_sw = jnp.asarray(
        [onp.arange(T_CUE_SW + j * T_TRIAL_SW + 8, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)]
    )
    win_full_sw = jnp.asarray(
        [onp.arange(T_CUE_SW + j * T_TRIAL_SW + 1, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)]
    )
    win_stim_sw = jnp.asarray(
        [onp.arange(T_CUE_SW + j * T_TRIAL_SW + 7, T_CUE_SW + j * T_TRIAL_SW + 12) for j in range(N_TRIALS_SW)]
    )
    dts_win_idx = jnp.asarray(
        [onp.arange(T_CUE_DTS + j * T_TRIAL_DTS, T_CUE_DTS + j * T_TRIAL_DTS + T_ON_DTS) for j in range(N_TRIALS_DTS)]
    )
    dts_ramp_w = jnp.linspace(0.25, 1.0, T_ON_DTS - 4, dtype=jnp.float32)
    dts_ramp_w = dts_ramp_w / jnp.sum(dts_ramp_w)
    win_resp_212 = jnp.asarray(
        [onp.arange(T_CUE + e * T_EP_212 + 10, T_CUE + e * T_EP_212 + 14) for e in range(N_EP_212)]
    )
    win_bold_212 = jnp.asarray(
        [onp.arange(T_CUE + e * T_EP_212 + 5, T_CUE + e * T_EP_212 + 14) for e in range(N_EP_212)]
    )
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j, triu_j_j = jnp.asarray(triu_i, dtype=jnp.int32), jnp.asarray(triu_j, dtype=jnp.int32)
    _, _, _, rules = _make_task_banks(hp.d_model)
    rule_sp = jnp.asarray(rules[3], dtype=jnp.float32)
    rule_mu = jnp.asarray(rules[4], dtype=jnp.float32)

    def _masked_mean(arr, mask):
        w = mask[..., None]
        return jnp.sum(arr * w, axis=(0, 1)) / (jnp.sum(w) + 1e-6)

    def _bce(logits, tgt, pos_w=2.0):
        bce = jnp.maximum(logits, 0.0) - logits * tgt + jnp.logaddexp(0.0, -jnp.abs(logits))
        return jnp.mean(bce * jnp.where(tgt > 0.5, pos_w, 1.0))

    def _fc_mat_corr(fc_sim, emp_fc):
        return _cos_sim(fc_sim[triu_i_j, triu_j_j], emp_fc[triu_i_j, triu_j_j])

    def _fc_corr(bold_tbn, emp_fc):
        fc_sim = compute_within_run_fc(jnp.swapaxes(bold_tbn, 0, 1))
        return _fc_mat_corr(fc_sim, emp_fc)

    def _mat_core(up: UnifiedParams) -> MultiTaskParams:
        return _materialize_core_params(
            up,
            n_regions,
            freeze_region_embed=freeze_embed,
            freeze_conn_mult=cfg.freeze_conn_mult,
            tie_node_bias=cfg.tie_node_bias,
            tie_prec_beta=cfg.tie_prec_beta,
        )

    def _basis_reg(up: UnifiedParams) -> jax.Array:
        if up.lowrank is None or cfg.basis_l2 <= 0.0:
            return jnp.float32(0.0)
        leaves = [
            val
            for k in LowRankRegionParams._fields
            if k != "region_embed"
            for val in (getattr(up.lowrank, k),)
            if val is not None
        ]
        ms = sum(jnp.mean(x * x) for x in leaves) / float(max(len(leaves), 1))
        return jnp.float32(cfg.basis_l2) * ms

    def _add_intrinsic_noise_train(ext_b: jax.Array, noise_key: jax.Array, task_id: int) -> jax.Array:
        if cfg.intrinsic_noise_std <= 0.0:
            return ext_b
        noise = jax.random.normal(jax.random.fold_in(noise_key, task_id), ext_b.shape) * jnp.float32(
            cfg.intrinsic_noise_std
        )
        return ext_b + noise

    def _trial_feats(up: UnifiedParams, ext_b, w_resp=None, w_bold=None, w_erp=None, noise_key=None, task_id: int = 0):
        wr = win_idx if w_resp is None else w_resp
        wb = win_idx if w_bold is None else w_bold
        we = win_idx if w_erp is None else w_erp
        p_core = _mat_core(up)
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        ext_in = _add_intrinsic_noise_train(ext_b, noise_key, task_id) if noise_key is not None else ext_b
        _, diag = rollout_multitask(p_core, static, st0, ext_in, hp, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[wr, :], axis=1).T
        logits = p_core.readout_scale * resp + p_core.readout_bias
        bold_drive = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bold_tr = jnp.swapaxes(jnp.mean(bold_drive[wb, :, :], axis=1), 0, 1)
        erp_drive = diag.y[..., 0] + 0.5 * diag.hga_dendritic
        erp_tr = jnp.swapaxes(jnp.mean(erp_drive[we, :, :], axis=1), 0, 1)
        return logits, bold_tr, erp_tr, bold_drive[T_CUE:], bold_drive

    def loss_116(up: UnifiedParams, ext_b, lbl_b, noise_key=None):
        logits, bold_tr, erp_tr, bold_seq, bd_full = _trial_feats(
            up, ext_b, w_resp=win_resp_116, w_bold=win_bold_116, w_erp=win_erp_116,
            noise_key=noise_key, task_id=116,
        )
        tgt = lbl_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=2.5)
        if not _train_neural(cfg, "ds000116"):
            return l_beh + _basis_reg(up)
        b_v, e_v = bold_tr[:, 2:], erp_tr[:, 2:]
        if use_bold_op:
            des = jnp.stack([tgt, 1.0 - tgt], axis=-1)
            bo = _bold_from_trials(b_v, des, jnp.mean(bd_full[4:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=116)
            glm_sim = bo["glm_betas"][0] - bo["glm_betas"][1]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d116_train_fc"])
        else:
            glm_sim = _masked_mean(b_v, tgt) - _masked_mean(b_v, 1.0 - tgt)
            l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d116_train_fc"])
        l_glm = 1.0 - _cos_sim(glm_sim, open_dev["d116_train_glm_tgt_std"])
        p300_scalp = L_eeg @ (_masked_mean(e_v, tgt) - _masked_mean(e_v, 1.0 - tgt))
        l_eeg = 1.0 - _cos_sim(p300_scalp, open_dev["d116_train_p300"])
        return l_beh + 0.50 * l_glm + 0.35 * l_eeg + 0.25 * l_fc + _basis_reg(up)

    def loss_148(up: UnifiedParams, ext_b, lbl_b, lure_b, noise_key=None):
        logits, bold_tr, _, bold_seq, bd_full = _trial_feats(up, ext_b, noise_key=noise_key, task_id=148)
        tgt, lure = lbl_b[:, 2:], lure_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=2.0)
        if not _train_neural(cfg, "ds000148"):
            return l_beh + _basis_reg(up)
        dist = jnp.clip(1.0 - tgt - lure, 0.0, 1.0)
        b_v = bold_tr[:, 2:]
        if use_bold_op:
            des = jnp.stack([tgt, lure, dist], axis=-1)
            bo = _bold_from_trials(b_v, des, jnp.mean(bd_full[4:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=148)
            glm_td = bo["glm_betas"][0] - bo["glm_betas"][2]
            glm_ld = bo["glm_betas"][1] - bo["glm_betas"][2]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d148_train_fc"])
        else:
            glm_td = _masked_mean(b_v, tgt) - _masked_mean(b_v, dist)
            glm_ld = _masked_mean(b_v, lure) - _masked_mean(b_v, dist)
            l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d148_train_fc"])
        l_glm = 0.35 * (1.0 - _cos_sim(glm_td, open_dev["d148_train_glm_tgt_dist"])) + \
                0.35 * (1.0 - _cos_sim(glm_ld, open_dev["d148_train_glm_lure_dist"]))
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_3500(up: UnifiedParams, ext_b, lbl_b, arr_b, conj_b, noise_key=None):
        logits, bold_tr, _, bold_seq, bd_full = _trial_feats(up, ext_b, noise_key=noise_key, task_id=3500)
        tgt = lbl_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=1.5)
        if not _train_neural(cfg, "ds003500"):
            return l_beh + _basis_reg(up)
        arr, conj = arr_b[:, 2:], conj_b[:, 2:]
        b_v = bold_tr[:, 2:]
        if use_bold_op:
            des = jnp.stack(
                [arr * conj, arr * (1.0 - conj), (1.0 - arr) * conj, (1.0 - arr) * (1.0 - conj)],
                axis=-1,
            )
            bo = _bold_from_trials(
                b_v, des, jnp.mean(bd_full[T_CUE - 2 : T_CUE], axis=(0, 1)), cfg.bold_mode, seed=3500
            )
            gb = bo["glm_betas"]
            glm_as = 0.5 * (gb[0] + gb[1]) - 0.5 * (gb[2] + gb[3])
            glm_cf = 0.5 * (gb[0] + gb[2]) - 0.5 * (gb[1] + gb[3])
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d3500_train_fc"])
        else:
            glm_as = _masked_mean(b_v, arr) - _masked_mean(b_v, 1.0 - arr)
            glm_cf = _masked_mean(b_v, conj) - _masked_mean(b_v, 1.0 - conj)
            l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d3500_train_fc"])
        l_glm = 0.35 * (1.0 - _cos_sim(glm_as, open_dev["d3500_train_glm_arr_sng"]))
        if cfg.supervise_d3500_conj_feat:
            l_glm = l_glm + 0.10 * (1.0 - _cos_sim(glm_cf, open_dev["d3500_train_glm_conj_feat"]))
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    # --- Extended 6 Open-fMIND task losses (P1..P6) ---
    # Optimization flags only: evaluation remains driven by held-out target
    # availability, not by neural supervision. P2 has no behavioral labels.
    has_stop = (cfg.w_stopsignal > 0.0) and (not _train_neural(cfg, "ds000030_stopsignal") or ("d30_train_glm_stop_go" in open_dev))
    has_4302 = (cfg.w_4302 > 0.0) and _train_neural(cfg, "ds004302") and ("d4302_hc_train_sent_gt_rev" in open_dev)
    has_sw = (cfg.w_taskswitch > 0.0) and (not _train_neural(cfg, "ds000030_taskswitch") or ("d030sw_train_glm_sw_ns" in open_dev))
    has_dts = (cfg.w_dts > 0.0) and (not _train_neural(cfg, "ds001715") or ("dts_train_fc" in open_dev))
    has_bart = (cfg.w_bart > 0.0) and (not _train_neural(cfg, "ds000030_bart") or ("bart_train_fc" in open_dev))
    has_212 = (cfg.w_212 > 0.0) and (not _train_neural(cfg, "ds000212") or ("d212_train_fb_belief_photo" in open_dev))
    avh_blk = cfg.seeg_checkpoint_block if (cfg.seeg_checkpoint_block > 1 and cfg.avh_epoch_steps % cfg.seeg_checkpoint_block == 0) else 0

    def loss_stopsignal(up: UnifiedParams, ext_b, go_dir_b, is_stop_b, ssd_b, noise_key=None):
        p_core = _mat_core(up)
        ext_in = _add_intrinsic_noise_train(ext_b, noise_key, 301) if noise_key is not None else ext_b
        _, diag = rollout_multitask(p_core, static, make_zero_state(ext_b.shape[1], hp, max_lag), ext_in, hp, use_checkpoint=True)
        m1_rh = jnp.mean(diag.y[:, :, m1_rh_idx, 0], axis=-1)
        m1_lh = jnp.mean(diag.y[:, :, m1_lh_idx, 0], axis=-1)
        lg_l = p_core.readout_scale * jnp.transpose(m1_rh[win_stop_idx, :], (2, 0, 1))[:, 2:, :] + p_core.readout_bias
        lg_r = p_core.readout_scale * jnp.transpose(m1_lh[win_stop_idx, :], (2, 0, 1))[:, 2:, :] + p_core.readout_bias
        gd_v, st_v, ssd_v = go_dir_b[:, 2:, None], is_stop_b[:, 2:, None], ssd_b[:, 2:, None]
        go_m = (1.0 - st_v) * (tau_stop_grid <= 6).astype(jnp.float32)
        st_m = st_v * (tau_stop_grid >= (ssd_v + 2)).astype(jnp.float32)
        tot_m = go_m + 1.5 * st_m
        tl, tr = go_m * (1.0 - gd_v), go_m * gd_v
        bl = (jnp.maximum(lg_l, 0.0) - lg_l * tl + jnp.logaddexp(0.0, -jnp.abs(lg_l))) * jnp.where(tl > 0.5, 2.0, 1.0)
        br = (jnp.maximum(lg_r, 0.0) - lg_r * tr + jnp.logaddexp(0.0, -jnp.abs(lg_r))) * jnp.where(tr > 0.5, 2.0, 1.0)
        l_beh = 0.5 * jnp.sum((bl + br) * tot_m) / (jnp.sum(tot_m) + 1e-6)
        if not _train_neural(cfg, "ds000030_stopsignal"):
            return l_beh + _basis_reg(up)
        bd = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bt = jnp.swapaxes(jnp.mean(bd[win_stop_idx, :, :], axis=1), 0, 1)[:, 2:, :]
        bc = jnp.mean(bd[4:T_CUE, :, :], axis=(0, 1))
        st2, go2, s2 = is_stop_b[:, 2:], 1.0 - is_stop_b[:, 2:], ssd_b[:, 2:]
        es2, ls2 = st2 * (s2 <= 2).astype(jnp.float32), st2 * (s2 >= 3).astype(jnp.float32)
        if use_bold_op:
            bo = _bold_from_trials(bt, jnp.stack([es2, ls2, go2], axis=-1), bc, cfg.bold_mode, seed=301)
            glm_sg, glm_us, glm_gb = bo["glm_betas"][0] - bo["glm_betas"][2], bo["glm_betas"][1] - bo["glm_betas"][0], bo["glm_betas"][2]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d30_train_fc"])
        else:
            glm_sg = _masked_mean(bt, es2) - _masked_mean(bt, go2)
            glm_us = _masked_mean(bt, ls2) - _masked_mean(bt, es2)
            glm_gb = _masked_mean(bt, go2) - bc
            l_fc = 1.0 - _fc_corr(bd[T_CUE:], open_dev["d30_train_fc"])
        l_glm = (
            0.45 * (1.0 - _cos_sim(glm_sg, open_dev["d30_train_glm_stop_go"]))
            + 0.15 * (1.0 - _cos_sim(glm_us, open_dev["d30_train_glm_unsucc_succ"]))
            + 0.15 * (1.0 - _cos_sim(glm_gb, open_dev["d30_train_glm_go_base"]))
        )
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_4302(up: UnifiedParams, stim_4c_btf):
        # P2 has neural targets only (no behavioral labels in this repository).
        if not _train_neural(cfg, "ds004302"):
            return jnp.float32(0.0)
        p_core = _mat_core(up)
        ext_4c = _build_audio_ext_seq(up.seeg, stim_4c_btf, n_regions, a1_idx, pfc_idx, rule_sp)
        _, diag = rollout_multitask(
            p_core, static, make_zero_state(stim_4c_btf.shape[0], hp, max_lag), ext_4c, hp,
            use_checkpoint=True, checkpoint_block=avh_blk, inner_checkpoint=True,
        )
        w0 = cfg.seeg_warmup_steps
        b4 = diag.hga_dendritic[w0:] + 0.5 * jnp.sqrt(jnp.mean(diag.y[w0:] ** 2, axis=-1) + 1e-8)
        b_ev4 = stim_4c_btf.shape[0] // 4
        if use_bold_op:
            ep_b4n = jnp.swapaxes(jnp.mean(b4.reshape(b4.shape[0], 4, b_ev4, n_regions), axis=0), 0, 1)
            des_4c = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, :, :], (b_ev4, 4, 4))
            bo = _bold_from_trials(ep_b4n, des_4c, None, cfg.bold_mode, seed=4302)
            m4 = bo["glm_betas"]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d4302_hc_train_fc"])
        else:
            m4 = jnp.mean(b4.reshape(b4.shape[0], 4, b_ev4, n_regions), axis=(0, 2))
            l_fc = 1.0 - _fc_corr(b4, open_dev["d4302_hc_train_fc"])
        l_glm = (
            0.40 * (1.0 - _cos_sim(m4[0] - m4[2], open_dev["d4302_hc_train_sent_gt_rev"]))
            + 0.30 * (1.0 - _cos_sim(m4[0] - m4[1], open_dev["d4302_hc_train_sent_gt_word"]))
            + 0.30 * (1.0 - _cos_sim(m4[2] - m4[3], open_dev["d4302_hc_train_rev_gt_wn"]))
        )
        return l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_taskswitch(up: UnifiedParams, ext_b, lbl_b, sw_b, inc_b, lcsi_b, _alt_b, noise_key=None):
        p_core = _mat_core(up)
        ext_in = _add_intrinsic_noise_train(ext_b, noise_key, 303) if noise_key is not None else ext_b
        _, diag = rollout_multitask(p_core, static, make_zero_state(ext_b.shape[1], hp, max_lag), ext_in, hp, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        lg = p_core.readout_scale * jnp.mean(m1[win_resp_sw, :], axis=1).T + p_core.readout_bias
        l_beh = _bce(lg[:, 1:], lbl_b[:, 1:], pos_w=1.0)
        if not _train_neural(cfg, "ds000030_taskswitch"):
            return l_beh + _basis_reg(up)
        bd = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bf = jnp.swapaxes(jnp.mean(bd[win_full_sw, :, :], axis=1), 0, 1)[:, 1:]
        bs = jnp.swapaxes(jnp.mean(bd[win_stim_sw, :, :], axis=1), 0, 1)[:, 1:]
        msw, minc, mlo = sw_b[:, 1:], inc_b[:, 1:], lcsi_b[:, 1:]
        if use_bold_op:
            sw_des = jnp.stack([jnp.ones_like(msw), msw - 0.5, minc - 0.5, mlo - 0.5], axis=-1)
            bo = _bold_from_trials(bf, sw_des, jnp.mean(bd[2:T_CUE_SW], axis=(0, 1)), cfg.bold_mode, seed=303)
            glm_sw, glm_in, glm_lo = bo["glm_betas"][1], bo["glm_betas"][2], bo["glm_betas"][3]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d030sw_train_fc"])
        else:
            glm_sw = _masked_mean(bf, msw) - _masked_mean(bf, 1.0 - msw)
            glm_in = _masked_mean(bs, minc) - _masked_mean(bs, 1.0 - minc)
            glm_lo = _masked_mean(bf, mlo) - _masked_mean(bf, 1.0 - mlo)
            l_fc = 1.0 - _fc_corr(bd[T_CUE_SW:], open_dev["d030sw_train_fc"])
        l_glm = (
            0.35 * (1.0 - _cos_sim(glm_sw, open_dev["d030sw_train_glm_sw_ns"]))
            + 0.20 * (1.0 - _cos_sim(glm_in, open_dev["d030sw_train_glm_incong_cong"]))
            + 0.20 * (1.0 - _cos_sim(glm_lo, open_dev["d030sw_train_glm_long_short_csi"]))
        )
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_dts(up: UnifiedParams, ext_b, lbl_r, vmask, unc_z, inc_d, diff_d, noise_key=None):
        p_core = _mat_core(up)
        ext_in = _add_intrinsic_noise_train(ext_b, noise_key, 1715) if noise_key is not None else ext_b
        _, diag = rollout_multitask(p_core, static, make_zero_state(ext_b.shape[1], hp, max_lag), ext_in, hp, use_checkpoint=True)
        l_ch = min(DTS_M1_LEFT_CH, hp.d_model - 1)
        dv_tb = p_core.readout_scale * (jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1) - jnp.mean(diag.y[:, :, m1_idx, l_ch], axis=-1))
        dv_acc = jnp.transpose(dv_tb[dts_win_idx, :], (2, 0, 1))[:, :, 4:]
        bce_s = jnp.maximum(dv_acc, 0.0) - dv_acc * lbl_r[:, :, None] + jnp.logaddexp(0.0, -jnp.abs(dv_acc))
        l_beh = jnp.sum(jnp.sum(bce_s * dts_ramp_w[None, None, :], axis=-1) * vmask) / (jnp.sum(vmask) + 1e-6)
        if not _train_neural(cfg, "ds001715"):
            return l_beh + _basis_reg(up)
        bd = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bt = jnp.swapaxes(jnp.mean(bd[dts_win_idx[:, 2:], :, :], axis=1), 0, 1)
        u_w = unc_z - jnp.mean(unc_z)
        if use_bold_op:
            dts_des = jnp.stack([jnp.ones_like(u_w), u_w, inc_d - 0.5, diff_d - 0.5], axis=-1)
            bo = _bold_from_trials(bt, dts_des, jnp.mean(bd[:T_CUE_DTS], axis=(0, 1)), cfg.bold_mode, seed=1715)
            glm_u, glm_c, glm_rw = bo["glm_betas"][1], bo["glm_betas"][2], bo["glm_betas"][3]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["dts_train_fc"])
        else:
            glm_u = jnp.sum(bt * u_w[..., None], axis=(0, 1)) / (jnp.sum(u_w * u_w) + 1e-6)
            glm_c = _masked_mean(bt, inc_d) - _masked_mean(bt, 1.0 - inc_d)
            glm_rw = _masked_mean(bt, diff_d) - _masked_mean(bt, 1.0 - diff_d)
            l_fc = 1.0 - _fc_corr(bd[T_CUE_DTS:], open_dev["dts_train_fc"])
        l_glm = (
            0.25 * (1.0 - _cos_sim(glm_u, open_dev["dts_train_glm_unc"]))
            + 0.25 * (1.0 - _cos_sim(glm_c, open_dev["dts_train_glm_conf"]))
            + 0.25 * (1.0 - _cos_sim(glm_rw, open_dev["dts_train_glm_rewdiff"]))
        )
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_bart(up: UnifiedParams, ext_b, lbl_cash_b, dec_mask_b, is_acc_b, is_exp_b, is_cash_b, pval_b, noise_key=None):
        logits, bold_tr, _, bold_seq, bd_full = _trial_feats(up, ext_b, noise_key=noise_key, task_id=305)
        bce = jnp.maximum(logits, 0.0) - logits * lbl_cash_b + jnp.logaddexp(0.0, -jnp.abs(logits))
        w_b = dec_mask_b * jnp.where(lbl_cash_b > 0.5, 2.5, 1.0)
        l_beh = jnp.sum(bce * w_b) / (jnp.sum(w_b) + 1e-6)
        if not _train_neural(cfg, "ds000030_bart"):
            return l_beh + _basis_reg(up)
        pm = jnp.sum(pval_b * is_acc_b) / (jnp.sum(is_acc_b) + 1e-6)
        wr = (pval_b - pm) * is_acc_b
        if use_bold_op:
            ba_des = jnp.stack([is_acc_b, wr, is_exp_b, is_cash_b], axis=-1)
            bo = _bold_from_trials(bold_tr, ba_des, jnp.mean(bd_full[2:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=305)
            glm_r, glm_ea, glm_ca = bo["glm_betas"][1], bo["glm_betas"][2] - bo["glm_betas"][0], bo["glm_betas"][3] - bo["glm_betas"][0]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["bart_train_fc"])
        else:
            glm_r = jnp.sum(bold_tr * wr[..., None], axis=(0, 1)) / (jnp.sum(jnp.abs(wr)) + 1e-6)
            glm_ea = _masked_mean(bold_tr, is_exp_b) - _masked_mean(bold_tr, is_acc_b)
            glm_ca = _masked_mean(bold_tr, is_cash_b) - _masked_mean(bold_tr, is_acc_b)
            l_fc = 1.0 - _fc_corr(bold_seq, open_dev["bart_train_fc"])
        l_glm = (
            0.35 * (1.0 - _cos_sim(glm_r, open_dev["bart_train_glm_risk_param"]))
            + 0.35 * (1.0 - _cos_sim(glm_ea, open_dev["bart_train_glm_explode_accept"]))
            + 0.20 * (1.0 - _cos_sim(glm_ca, open_dev["bart_train_glm_cashout_accept"]))
        )
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    def loss_212(up: UnifiedParams, ext_b, lbl_b, bel_b, ah_b, ih_b, hm_b, nu_b, cf_b, ut_b, noise_key=None):
        p_core = _mat_core(up)
        ext_in = _add_intrinsic_noise_train(ext_b, noise_key, 212) if noise_key is not None else ext_b
        _, diag = rollout_multitask(p_core, static, make_zero_state(ext_b.shape[1], hp, max_lag), ext_in, hp, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        lg = p_core.readout_scale * jnp.mean(m1[win_resp_212, :], axis=1).T + p_core.readout_bias
        bce_r = jnp.maximum(lg, 0.0) - lg * lbl_b + jnp.logaddexp(0.0, -jnp.abs(lg))
        ep_w = 1.0 + 0.75 * cf_b + 0.50 * ut_b
        l_beh = jnp.sum(bce_r * ep_w) / (jnp.sum(ep_w) + 1e-6)
        if not _train_neural(cfg, "ds000212"):
            return l_beh + _basis_reg(up)
        bd = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        be = jnp.swapaxes(jnp.mean(bd[win_bold_212, :, :], axis=1), 0, 1)
        if use_bold_op:
            d2_des = jnp.stack([jnp.ones_like(bel_b), bel_b - 0.5, ah_b - ih_b, hm_b - nu_b], axis=-1)
            bo = _bold_from_trials(be, d2_des, jnp.mean(bd[2:T_CUE], axis=(0, 1)), cfg.bold_mode, seed=212)
            g2_fb, g2_ai, g2_hn = bo["glm_betas"][1], bo["glm_betas"][2], bo["glm_betas"][3]
            l_fc = 1.0 - _fc_mat_corr(bo["fc_total"], open_dev["d212_train_fc"])
        else:
            g2_fb = _masked_mean(be, bel_b) - _masked_mean(be, 1.0 - bel_b)
            g2_ai = _masked_mean(be, ah_b) - _masked_mean(be, ih_b)
            g2_hn = _masked_mean(be, hm_b) - _masked_mean(be, nu_b)
            l_fc = 1.0 - _fc_corr(bd[T_CUE:], open_dev["d212_train_fc"])
        l_glm = (
            0.50 * (1.0 - _cos_sim(g2_fb, open_dev["d212_train_fb_belief_photo"]))
            + 0.20 * (1.0 - _cos_sim(g2_ai, open_dev["d212_train_dis_acc_int_harm"]))
            + 0.20 * (1.0 - _cos_sim(g2_hn, open_dev["d212_train_dis_harm_neutral"]))
        )
        return l_beh + l_glm + 0.25 * l_fc + _basis_reg(up)

    seeg_t_ep = int(seeg_proc["speech_stim_train"].shape[1])
    seeg_blk = cfg.seeg_checkpoint_block if (cfg.seeg_checkpoint_block > 1 and seeg_t_ep % cfg.seeg_checkpoint_block == 0) else 0
    pw_sp = seeg_dev["speech_parcel_weight"]
    has_music = cfg.include_seeg_music and ("music_stim_train" in seeg_proc) and (cfg.w_seeg_music > 0.0)
    pw_mu = seeg_dev["music_parcel_weight"] if has_music else pw_sp
    has_lex_pred = (cfg.w_lex_pred > 0.0) and ("speech_nextword_tgt_train" in seeg_proc)
    has_music_pred = has_music and (cfg.w_music_pred > 0.0) and ("music_nextchroma_tgt_train" in seeg_proc)

    def _loss_seeg_cond(up: UnifiedParams, stim_btf, hga_btn, cond_rule, pw_c, pred_tgt=None, pred_mask=None, is_speech=True):
        p_core = _mat_core(up)
        ext_s = _build_audio_ext_seq(up.seeg, stim_btf, n_regions, a1_idx, pfc_idx, cond_rule)
        st0 = make_zero_state(stim_btf.shape[0], hp, max_lag)
        _, diag = rollout_multitask(
            p_core, static, st0, ext_s, hp,
            use_checkpoint=True, checkpoint_block=seeg_blk, inner_checkpoint=True,
        )
        w0 = cfg.seeg_warmup_steps
        pred = _predict_seeg_hga(up.seeg, diag.hga_dendritic[w0:], diag.y[w0:], cfg.seeg_readout_mode)
        tgt = jnp.swapaxes(hga_btn, 0, 1)[w0:]
        l_corr, l_mse, _ = _seeg_temporal_corr_and_mse(pred, tgt, pw_c)
        loss = l_corr + 0.25 * l_mse + _basis_reg(up)
        if cfg.seeg_readout_mode == "linear_y" and up.seeg.W_seeg_y is not None:
            loss = loss + jnp.float32(1e-3) * jnp.mean(up.seeg.W_seeg_y ** 2)
        if up.pred_head is not None and pred_tgt is not None and pred_mask is not None:
            y_assoc = jnp.mean(diag.y[w0:, :, assoc_idx, :], axis=2)
            if is_speech and has_lex_pred:
                l_pr, _ = _predictive_contrastive_loss(
                    y_assoc, up.pred_head.W_lex_pred, up.pred_head.b_lex_pred, pred_tgt, pred_mask, w0
                )
                loss = loss + jnp.float32(cfg.w_lex_pred) * l_pr
            elif (not is_speech) and has_music_pred:
                l_pr, _ = _predictive_contrastive_loss(
                    y_assoc, up.pred_head.W_music_pred, up.pred_head.b_music_pred, pred_tgt, pred_mask, w0
                )
                loss = loss + jnp.float32(cfg.w_music_pred) * l_pr
        return loss

    def _norm_tree(g):
        nrm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)) + 1e-12)
        return jax.tree_util.tree_map(lambda x: x / nrm, g)

    w_mu_eff = cfg.w_seeg_music if has_music else 0.0
    w_st_eff = cfg.w_stopsignal if has_stop else 0.0
    w_43_eff = cfg.w_4302 if has_4302 else 0.0
    w_sw_eff = cfg.w_taskswitch if has_sw else 0.0
    w_dt_eff = cfg.w_dts if has_dts else 0.0
    w_ba_eff = cfg.w_bart if has_bart else 0.0
    w_21_eff = cfg.w_212 if has_212 else 0.0
    w_sum = max(
        cfg.w_116 + cfg.w_148 + cfg.w_3500 + cfg.w_seeg_speech + w_mu_eff
        + w_st_eff + w_43_eff + w_sw_eff + w_dt_eff + w_ba_eff + w_21_eff,
        1e-8,
    )

    with jax.default_matmul_precision(cfg.matmul_precision):
        @jax.jit
        def train_step(up, opt_st, b116, b148, b3500, bsp, bmu, b_ext, lr, noise_key):
            grads_acc = jax.tree_util.tree_map(jnp.zeros_like, up)
            l1 = l2 = l3 = l4 = l5 = jnp.float32(0.0)
            l_st = l_43 = l_sw = l_dt = l_ba = l_21 = jnp.float32(0.0)
            if cfg.w_116 > 0.0:
                l1, g1 = jax.value_and_grad(lambda p, *args: loss_116(p, *args, noise_key=noise_key))(up, *b116)
                g1_u = _norm_tree(g1) if cfg.balanced_grad else g1
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_116 / w_sum) * b, grads_acc, g1_u)
            if cfg.w_148 > 0.0:
                l2, g2 = jax.value_and_grad(lambda p, *args: loss_148(p, *args, noise_key=noise_key))(up, *b148)
                g2_u = _norm_tree(g2) if cfg.balanced_grad else g2
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_148 / w_sum) * b, grads_acc, g2_u)
            if cfg.w_3500 > 0.0:
                l3, g3 = jax.value_and_grad(lambda p, *args: loss_3500(p, *args, noise_key=noise_key))(up, *b3500)
                g3_u = _norm_tree(g3) if cfg.balanced_grad else g3
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_3500 / w_sum) * b, grads_acc, g3_u)
            if cfg.w_seeg_speech > 0.0:
                if has_lex_pred:
                    l4, g4 = jax.value_and_grad(
                        lambda p, s, h, pt, pm: _loss_seeg_cond(p, s, h, rule_sp, pw_sp, pt, pm, True)
                    )(up, *bsp)
                else:
                    l4, g4 = jax.value_and_grad(
                        lambda p, s, h: _loss_seeg_cond(p, s, h, rule_sp, pw_sp)
                    )(up, bsp[0], bsp[1])
                g4_u = _norm_tree(g4) if cfg.balanced_grad else g4
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_seeg_speech / w_sum) * b, grads_acc, g4_u)
            if has_music:
                if has_music_pred:
                    l5, g5 = jax.value_and_grad(
                        lambda p, s, h, pt, pm: _loss_seeg_cond(p, s, h, rule_mu, pw_mu, pt, pm, False)
                    )(up, *bmu)
                else:
                    l5, g5 = jax.value_and_grad(
                        lambda p, s, h: _loss_seeg_cond(p, s, h, rule_mu, pw_mu)
                    )(up, bmu[0], bmu[1])
                g5_u = _norm_tree(g5) if cfg.balanced_grad else g5
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_mu_eff / w_sum) * b, grads_acc, g5_u)
            if has_stop:
                l_st, g_st = jax.value_and_grad(lambda p, *args: loss_stopsignal(p, *args, noise_key=noise_key))(up, *b_ext["stopsignal"])
                g_st_u = _norm_tree(g_st) if cfg.balanced_grad else g_st
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_st_eff / w_sum) * b, grads_acc, g_st_u)
            if has_4302:
                l_43, g_43 = jax.value_and_grad(loss_4302)(up, b_ext["d4302"])
                g_43_u = _norm_tree(g_43) if cfg.balanced_grad else g_43
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_43_eff / w_sum) * b, grads_acc, g_43_u)
            if has_sw:
                l_sw, g_sw = jax.value_and_grad(lambda p, *args: loss_taskswitch(p, *args, noise_key=noise_key))(up, *b_ext["taskswitch"])
                g_sw_u = _norm_tree(g_sw) if cfg.balanced_grad else g_sw
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_sw_eff / w_sum) * b, grads_acc, g_sw_u)
            if has_dts:
                l_dt, g_dt = jax.value_and_grad(lambda p, *args: loss_dts(p, *args, noise_key=noise_key))(up, *b_ext["dts"])
                g_dt_u = _norm_tree(g_dt) if cfg.balanced_grad else g_dt
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_dt_eff / w_sum) * b, grads_acc, g_dt_u)
            if has_bart:
                l_ba, g_ba = jax.value_and_grad(lambda p, *args: loss_bart(p, *args, noise_key=noise_key))(up, *b_ext["bart"])
                g_ba_u = _norm_tree(g_ba) if cfg.balanced_grad else g_ba
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_ba_eff / w_sum) * b, grads_acc, g_ba_u)
            if has_212:
                l_21, g_21 = jax.value_and_grad(lambda p, *args: loss_212(p, *args, noise_key=noise_key))(up, *b_ext["ds212"])
                g_21_u = _norm_tree(g_21) if cfg.balanced_grad else g_21
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (w_21_eff / w_sum) * b, grads_acc, g_21_u)
            if cfg.freeze_conn_mult:
                grads_acc = grads_acc._replace(
                    core=grads_acc.core._replace(
                        conn_log_mult=jnp.zeros_like(grads_acc.core.conn_log_mult)
                    )
                )
            # Log pre-renormalization combined gradient norm so telemetry is not trivially 1.0!
            raw_gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(grads_acc)) + 1e-12)
            if cfg.balanced_grad:
                grads_acc = _norm_tree(grads_acc)
            up_n, opt_n, _ = _adamw_step(
                up, grads_acc, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay
            )
            gn = raw_gn
            if freeze_embed and up_n.lowrank is not None:
                # Keep connectome-harmonic basis strictly invariant (immune to AdamW weight decay)
                up_n = up_n._replace(
                    lowrank=up_n.lowrank._replace(region_embed=up.lowrank.region_embed)
                )
            if cfg.freeze_conn_mult:
                # Keep frozen conn_log_mult strictly invariant (immune to AdamW weight decay)
                up_n = up_n._replace(
                    core=up_n.core._replace(conn_log_mult=up.core.conn_log_mult)
                )
            return up_n, opt_n, (l1, l2, l3, l4, l5, l_st, l_43, l_sw, l_dt, l_ba, l_21), gn

        rng_ev = onp.random.default_rng(777)
        ev_b = min(32, max(16, cfg.batch_openneuro * 2))
        ev_open = (
            sample_ds000116_batch(
                rng_ev, ev_b, cfg.d_model, n_regions, p300_window_mode=cfg.p300_window_mode
            ),
            sample_ds000148_batch(rng_ev, ev_b, cfg.d_model, n_regions),
            sample_ds003500_batch(rng_ev, ev_b, cfg.d_model, n_regions),
        )
        ev_ext: Dict[str, Any] = {}
        if "d30_test_glm_stop_go" in open_dev:
            ev_ext["stopsignal"] = sample_ds000030_stopsignal_batch(rng_ev, max(ev_b, 32), cfg.d_model, n_regions)
        if "d030sw_test_glm_sw_ns" in open_dev:
            ev_ext["taskswitch"] = sample_ds000030_taskswitch_batch(rng_ev, max(ev_b, 32), cfg.d_model, n_regions)
        if "dts_test_fc" in open_dev:
            ev_ext["dts"] = sample_ds001715_dts_batch(rng_ev, 48, cfg.d_model, n_regions, noise_std=cfg.dts_noise_std)
        if "bart_test_fc" in open_dev:
            ev_ext["bart"] = sample_ds000030_bart_batch(rng_ev, ev_b, cfg.d_model, n_regions)
        if "d212_test_fb_belief_photo" in open_dev:
            ev_ext["ds212"] = sample_ds000212_tom_batch(rng_ev, ev_b, cfg.d_model, n_regions)

        sp_stim_tr, sp_hga_tr = seeg_proc["speech_stim_train"], seeg_proc["speech_hga_train"]
        sp_pt_tr = seeg_proc.get("speech_nextword_tgt_train") if has_lex_pred else None
        sp_pm_tr = seeg_proc.get("speech_nextword_mask_train") if has_lex_pred else None
        n_sp = sp_stim_tr.shape[0]
        if has_music:
            mu_stim_tr, mu_hga_tr = seeg_proc["music_stim_train"], seeg_proc["music_hga_train"]
            mu_pt_tr = seeg_proc.get("music_nextchroma_tgt_train") if has_music_pred else None
            mu_pm_tr = seeg_proc.get("music_nextchroma_mask_train") if has_music_pred else None
            n_mu = mu_stim_tr.shape[0]
        else:
            mu_stim_tr, mu_hga_tr, mu_pt_tr, mu_pm_tr, n_mu = sp_stim_tr, sp_hga_tr, None, None, n_sp

        opt_st = _adamw_init(params)
        rng_tr = onp.random.default_rng(cfg.seed + 100)
        rng_ext = onp.random.default_rng(cfg.seed + 200)
        step_ms = []
        loss_trace = []

        for s in range(cfg.n_steps):
            b116 = sample_ds000116_batch(
                rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions, p300_window_mode=cfg.p300_window_mode
            )
            b148 = sample_ds000148_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b3500 = sample_ds003500_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            i_sp = rng_tr.integers(0, n_sp, size=(cfg.batch_seeg,))
            if has_lex_pred:
                assert sp_pt_tr is not None and sp_pm_tr is not None
                bsp = (jnp.asarray(sp_stim_tr[i_sp]), jnp.asarray(sp_hga_tr[i_sp]),
                       jnp.asarray(sp_pt_tr[i_sp]), jnp.asarray(sp_pm_tr[i_sp]))
            else:
                bsp = (jnp.asarray(sp_stim_tr[i_sp]), jnp.asarray(sp_hga_tr[i_sp]))
            i_mu = rng_tr.integers(0, n_mu, size=(cfg.batch_seeg,))
            if has_music_pred:
                assert mu_pt_tr is not None and mu_pm_tr is not None
                bmu = (jnp.asarray(mu_stim_tr[i_mu]), jnp.asarray(mu_hga_tr[i_mu]),
                       jnp.asarray(mu_pt_tr[i_mu]), jnp.asarray(mu_pm_tr[i_mu]))
            else:
                bmu = (jnp.asarray(mu_stim_tr[i_mu]), jnp.asarray(mu_hga_tr[i_mu]))
            b_ext: Dict[str, Any] = {}
            if has_stop:
                b_ext["stopsignal"] = sample_ds000030_stopsignal_batch(rng_ext, cfg.batch_openneuro, cfg.d_model, n_regions)
            if has_4302:
                b_ext["d4302"] = make_ds004302_speech_hierarchy_batch(sp_stim_tr, rng_ext, B=cfg.batch_4302, t_steps=cfg.avh_epoch_steps)
            if has_sw:
                b_ext["taskswitch"] = sample_ds000030_taskswitch_batch(rng_ext, cfg.batch_openneuro, cfg.d_model, n_regions)
            if has_dts:
                b_ext["dts"] = sample_ds001715_dts_batch(rng_ext, cfg.batch_openneuro, cfg.d_model, n_regions, noise_std=cfg.dts_noise_std)[:6]
            if has_bart:
                b_ext["bart"] = sample_ds000030_bart_batch(rng_ext, cfg.batch_openneuro, cfg.d_model, n_regions)
            if has_212:
                b_ext["ds212"] = sample_ds000212_tom_batch(rng_ext, cfg.batch_openneuro, cfg.d_model, n_regions)

            if s < cfg.warmup_steps:
                lr_v = cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
            else:
                cos_d = 0.5 * (1.0 + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(cfg.n_steps - cfg.warmup_steps, 1)))
                lr_v = cfg.lr_min + (cfg.lr_max - cfg.lr_min) * cos_d

            t0 = time.perf_counter()
            step_noise_key = jax.random.PRNGKey(cfg.seed + 5000 + s)
            params, opt_st, losses_all, gn = train_step(
                params, opt_st, b116, b148, b3500, bsp, bmu, b_ext, jnp.float32(lr_v), step_noise_key
            )
            l1, l2, l3, l4, l5, l_st, l_43, l_sw, l_dt, l_ba, l_21 = losses_all
            jax.block_until_ready(l1)
            if s >= 1:
                step_ms.append((time.perf_counter() - t0) * 1000.0)

            if s == 0 or (s + 1) % max(cfg.eval_every, 1) == 0 or s == cfg.n_steps - 1:
                row_tr = {
                    "step": int(s),
                    "l116": round(float(l1), 4),
                    "l148": round(float(l2), 4),
                    "l3500": round(float(l3), 4),
                    "lspeech": round(float(l4), 4),
                    "lmusic": round(float(l5), 4),
                    "gnorm": round(float(gn), 4),
                }
                ext_log = []
                for flag, k_l, v_l in (
                    (has_stop, "lstop", l_st), (has_4302, "l4302", l_43), (has_sw, "lsw", l_sw),
                    (has_dts, "ldts", l_dt), (has_bart, "lbart", l_ba), (has_212, "l212", l_21),
                ):
                    if flag:
                        row_tr[k_l] = round(float(v_l), 4)
                        ext_log.append(f"{k_l}={float(v_l):.3f}")
                loss_trace.append(row_tr)
                if verbose:
                    ext_s = (" | " + " ".join(ext_log)) if ext_log else ""
                    print(
                        f"step {s:4d}/{cfg.n_steps} | l116={float(l1):.3f} l148={float(l2):.3f} "
                        f"l3500={float(l3):.3f} lsp={float(l4):.3f} lmu={float(l5):.3f}{ext_s}",
                        flush=True,
                    )

        final_eval = evaluate_multitask(
            params, static, hp, max_lag, cfg, open_dev, seeg_dev, L_eeg, ev_open, eval_batches_ext=ev_ext
        )

    mem = jax.devices()[0].memory_stats() or {}
    report = {
        "config": cfg._asdict(),
        "param_counts": p_counts,
        "device": str(jax.devices()[0]),
        "max_lag": int(max_lag),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "step_median_ms": round(float(onp.median(step_ms)), 1) if step_ms else 0.0,
        "peak_vram_mb": round(mem.get("peak_bytes_in_use", 0) / (1024 ** 2), 1),
        "loss_trace": loss_trace,
        "final_eval": final_eval,
    }
    if data_metadata:
        report["data_metadata"] = data_metadata
    return params, static, report


def save_multitask_checkpoint(
    out_npz: str,
    params: UnifiedParams,
    cfg: MultiTaskTrainerConfig,
    report: Optional[Dict[str, Any]] = None,
    static: Optional[MultiTaskStatic] = None,
) -> str:
    """Save UnifiedParams + frozen static (W_K, W_V) + config/metrics cleanly (zero pickle)."""
    arrays = {}
    for k in params.core._fields:
        val = getattr(params.core, k)
        if val is not None:
            arrays[f"core__{k}"] = onp.asarray(val)
    for k in params.seeg._fields:
        val = getattr(params.seeg, k)
        if val is not None:
            arrays[f"seeg__{k}"] = onp.asarray(val)
    if params.lowrank is not None:
        for k in params.lowrank._fields:
            val = getattr(params.lowrank, k)
            if val is not None:
                arrays[f"lowrank__{k}"] = onp.asarray(val)
    if params.pred_head is not None:
        for k in params.pred_head._fields:
            val = getattr(params.pred_head, k)
            if val is not None:
                arrays[f"pred_head__{k}"] = onp.asarray(val)
    if static is not None:
        arrays["static__W_K"] = onp.asarray(static.W_K)
        arrays["static__W_V"] = onp.asarray(static.W_V)
        if static.thal_basis is not None:
            arrays["static__thal_basis"] = onp.asarray(static.thal_basis)
        if static.strf_alphas is not None:
            arrays["static__strf_alphas"] = onp.asarray(static.strf_alphas)
    arrays["meta__config_json"] = onp.array(json.dumps(cfg._asdict()))
    if report is not None:
        arrays["meta__report_json"] = onp.array(json.dumps(report))
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    onp.savez_compressed(out_npz, **arrays)
    return out_npz


def load_multitask_checkpoint(
    ckpt_npz: str,
) -> Tuple[UnifiedParams, MultiTaskTrainerConfig, Dict[str, Any], Dict[str, jax.Array]]:
    """Load UnifiedParams, config, report, and saved static tensors (`W_K`, `W_V`, optional `thal_basis`/`strf_alphas`)."""
    d = onp.load(ckpt_npz, allow_pickle=False)
    core_required = (
        "W_Q", "W_Y", "W_E", "W_gate_ret", "b_gate_ret", "W_gate_err", "b_gate_err",
        "W_loc", "b_node", "conn_log_mult", "prec_log_beta", "readout_scale", "readout_bias",
    )
    core_kwargs: dict[str, Any] = {}
    for k in MultiTaskParams._fields:
        key_f = f"core__{k}"
        if key_f in d.files:
            core_kwargs[k] = jnp.asarray(d[key_f])
        elif k in core_required:
            raise KeyError(f"Missing required checkpoint array {key_f!r}")
        else:
            core_kwargs[k] = None
    core = MultiTaskParams(**core_kwargs)
    seeg_kwargs: dict[str, Any] = {}
    for k in SeegMonitorParams._fields:
        key_f = f"seeg__{k}"
        if key_f in d.files:
            seeg_kwargs[k] = jnp.asarray(d[key_f])
        elif k == "W_seeg_y":
            seeg_kwargs[k] = None
        else:
            raise KeyError(f"Missing required checkpoint array {key_f!r}")
    seeg = SeegMonitorParams(**seeg_kwargs)
    if any(k.startswith("lowrank__") for k in d.files):
        lr_required = (
            "region_embed", "dW_Q", "dW_Y", "dW_E",
            "dW_gate_ret", "db_gate_ret", "dW_gate_err", "db_gate_err", "dW_loc",
        )
        lr_kwargs: dict[str, Any] = {}
        for k in LowRankRegionParams._fields:
            key_f = f"lowrank__{k}"
            if key_f in d.files:
                lr_kwargs[k] = jnp.asarray(d[key_f])
            elif k in lr_required:
                raise KeyError(f"Missing required checkpoint array {key_f!r}")
            else:
                lr_kwargs[k] = None
        lowrank: Optional[LowRankRegionParams] = LowRankRegionParams(**lr_kwargs)
    else:
        lowrank = None
    pred_head = (
        PredictiveHeadParams(**{k: jnp.asarray(d[f"pred_head__{k}"]) for k in PredictiveHeadParams._fields})
        if any(k.startswith("pred_head__") for k in d.files)
        else None
    )
    cfg_data = json.loads(str(d["meta__config_json"]))
    cfg_data["holdout_neural_tasks"] = tuple(cfg_data.get("holdout_neural_tasks", ()))
    # Backwards-compatible defaults for checkpoints predating Stage 1A / Stage 4 config fields
    cfg_data.setdefault("bold_mode", "instant")
    cfg_data.setdefault("freeze_conn_mult", False)
    cfg_data.setdefault("tie_node_bias", False)
    cfg_data.setdefault("tie_prec_beta", False)
    cfg_data.setdefault("supervise_d3500_conj_feat", False)
    cfg_data.setdefault("seeg_readout_mode", "scalar")
    cfg_data.setdefault("p300_window_mode", "legacy_early")
    cfg_data.setdefault("seeg_a1_lags", 0)
    cfg_data.setdefault("nr_eps_lin", 0.0)
    cfg_data.setdefault("b_node_init", -0.35)
    cfg_data.setdefault("thal_rank", 0)
    cfg_data.setdefault("thal_scale", 0.35)
    cfg_data.setdefault("use_conj_coincidence", False)
    cfg_data.setdefault("trainable_kv", False)
    cfg_data.setdefault("temporal_basis_k", 0)
    cfg_data.setdefault("use_subspace_routing", False)
    cfg_data.setdefault("sustained_kv_mix", 0.0)
    cfg_data.setdefault("intrinsic_noise_std", 0.0)
    cfg = MultiTaskTrainerConfig(**cfg_data)
    rep = json.loads(str(d["meta__report_json"])) if "meta__report_json" in d.files else {}
    static_saved = {
        k[len("static__") :]: jnp.asarray(d[k])
        for k in d.files
        if k.startswith("static__")
    }
    return UnifiedParams(core=core, seeg=seeg, lowrank=lowrank, pred_head=pred_head), cfg, rep, static_saved
