"""Unified 4-task GPU trainer for vbjax.multitask_ct_mhsa on Schaefer-100.

Trains ONE shared-weight `MultiTaskCTMHSA` whole-brain circuit jointly across:
  1. OpenNeuro ds000116 (Visual Oddball: Behavior + fMRI GLM + 34-ch EEG P300 + FC)
  2. OpenNeuro ds000148 (Figural 2-Back w/ 1-Back Lures: Behavior + fMRI GLM + FC)
  3. OpenNeuro ds003500 (Visual Search: Behavior + fMRI GLM + FC)
  4. Anonymized sEEG Speech HGA epochs (40 Hz / dt=25 ms intracranial HGA across Schaefer-100)

Uses per-task normalized gradient balancing (`g_k / ||g_k||`), `tensorfloat32` matmuls
with `float32` synaptic state carry `M`, and 2-level nested checkpointing for long sEEG epochs.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as onp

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
    # Core architecture (Test 4 validated defaults)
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
    # Optimization
    n_steps: int = 400
    lr_max: float = 3.5e-3
    lr_min: float = 3.5e-4
    warmup_steps: int = 20
    weight_decay: float = 1e-4
    clip_norm: float = 1.5
    matmul_precision: str = "tensorfloat32"
    seed: int = 42
    # Multi-task balancing & batching
    balanced_grad: bool = True
    w_116: float = 1.0
    w_148: float = 1.0
    w_3500: float = 1.0
    w_seeg: float = 1.0
    batch_openneuro: int = 12
    batch_seeg: int = 8
    seeg_checkpoint_block: int = 20
    seeg_warmup_steps: int = 20
    eval_every: int = 100


class SeegMonitorParams(NamedTuple):
    W_speech_in: jax.Array   # (16, d_model) acoustic/onset/surprisal projection into A1
    seeg_scale: jax.Array    # (N,) per-parcel HGA gain
    seeg_bias: jax.Array     # (N,) per-parcel HGA offset
    seeg_y_mix: jax.Array    # () scalar mixing weight on y[..., 0]


class UnifiedParams(NamedTuple):
    core: MultiTaskParams
    seeg: SeegMonitorParams


# Anatomically pinned bilateral Schaefer-100 (17-Network) ROI groups
V1_NODES = (2, 53, 0, 50)
A1_NODES = (9, 60)
AUDITORY_TEMPORAL_NODES = (9, 60, 40, 41, 49, 82, 97, 98)
FEF_NODES = (19, 69)
PFC_NODES = (31, 32, 80, 81)
M1_NODES = (7, 8, 56, 57)

T_CUE, T_TRIAL, T_ON, N_TRIALS = 12, 8, 3, 9
T_SEQ_OPEN = T_CUE + N_TRIALS * T_TRIAL  # 84 steps


def load_schaefer100_anatomy(schaefer_npz: str) -> Dict[str, Any]:
    """Load Schaefer-100 HCP connectome, Yeo-17 hierarchy levels, and parcel masks."""
    d = onp.load(schaefer_npz, allow_pickle=False)
    sc_raw = d["sc_raw"].astype(onp.float32)
    lengths = d["lengths"].astype(onp.float32)
    ras_17 = d["ras_17"].astype(onp.float32)
    labels = [str(x) for x in d["labels_17"]]
    c_anat = normalize_connectome(sc_raw, log_transform=True)

    h_lvl = onp.full((100,), 0.55, dtype=onp.float32)
    vis_extra = []
    for i, lab in enumerate(labels):
        if any(k in lab for k in ("VisCent", "VisPeri", "SomMotA", "SomMotB")):
            h_lvl[i] = 0.05
        elif any(k in lab for k in ("ContA", "ContB", "ContC", "Default", "Limbic", "TempPar")):
            h_lvl[i] = 0.95
        if "VisCent_ExStr" in lab or "VisPeri_ExStr" in lab:
            vis_extra.append(i)
    return {
        "c_anat": c_anat,
        "lengths": jnp.asarray(lengths, dtype=jnp.float32),
        "ras_17": ras_17,
        "labels": labels,
        "h_lvl": jnp.asarray(h_lvl, dtype=jnp.float32),
        "vis_extra": tuple(vis_extra),
    }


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
    )


def init_unified_params(
    cfg: MultiTaskTrainerConfig,
    key: jax.Array,
    c_anat: jax.Array,
    lengths: jax.Array,
    h_lvl: jax.Array,
    n_speech_feats: int = 16,
) -> Tuple[UnifiedParams, MultiTaskStatic, MultiTaskCTMHSAHyperparameters, int]:
    n_regions = int(c_anat.shape[0])
    hp = make_core_hp(cfg, n_regions=n_regions)
    k_core, k_sp = jax.random.split(key)
    core_p, static, max_lag = init_multitask_ct_mhsa(
        hp, k_core, c_anat, lengths, hierarchy_levels=h_lvl
    )
    seeg_p = SeegMonitorParams(
        W_speech_in=jax.random.normal(k_sp, (n_speech_feats, cfg.d_model))
        * float(0.6 / onp.sqrt(n_speech_feats)),
        seeg_scale=jnp.ones((n_regions,), dtype=jnp.float32) * 3.0,
        seeg_bias=jnp.zeros((n_regions,), dtype=jnp.float32),
        seeg_y_mix=jnp.array(0.25, dtype=jnp.float32),
    )
    return UnifiedParams(core=core_p, seeg=seeg_p), static, hp, max_lag


def _make_task_banks(dm: int):
    # Channel 0 strictly reserved for M1 motor readout
    vis = onp.zeros((6, dm), dtype=onp.float32)
    for i in range(6):
        vis[i, [1 + 2 * i, 2 + 2 * i]] = 1.6  # channels 1..12
    load_vec = onp.zeros((dm,), dtype=onp.float32)
    load_vec[[13, 14]] = 1.2
    conj_vec = onp.zeros((dm,), dtype=onp.float32)
    conj_vec[[15, 16]] = 1.2
    rules = onp.zeros((4, dm), dtype=onp.float32)
    rules[0, [dm - 8, dm - 7]] = 1.8  # ds000116 Oddball
    rules[1, [dm - 6, dm - 5]] = 1.8  # ds000148 2-Back
    rules[2, [dm - 4, dm - 3]] = 1.8  # ds003500 Visual Search
    rules[3, [dm - 2, dm - 1]] = 1.8  # sEEG Naturalistic Speech
    return vis, load_vec, conj_vec, rules


def sample_ds000116_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
    vis, _, _, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[0][None, :]
        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            is_tgt = (j >= 2) and (rng.random() < 0.25)
            item = 1 if is_tgt else 0
            if is_tgt:
                lbl[b, j] = 1.0
            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += vis[item][None, :] * (1.25 if is_tgt else 1.0)
    return jnp.asarray(ext), jnp.asarray(lbl)


def sample_ds000148_batch(rng: onp.random.Generator, B: int, dm: int, n_regions: int = 100):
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


def sample_ds003500_batch(
    rng: onp.random.Generator,
    B: int,
    dm: int,
    vis_extra: Tuple[int, ...],
    n_regions: int = 100,
):
    vis, load_vec, conj_vec, rules = _make_task_banks(dm)
    ext = onp.zeros((T_SEQ_OPEN, B, n_regions, dm), dtype=onp.float32)
    lbl = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_arr = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    is_conj = onp.zeros((B, N_TRIALS), dtype=onp.float32)
    v1 = [i for i in V1_NODES if i < n_regions] or [0]
    pfc = [i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)]
    fef = [i for i in FEF_NODES if i < n_regions] or [min(3, n_regions - 1)]
    vex = [i for i in vis_extra if i < n_regions] or [min(1, n_regions - 1)]
    for b in range(B):
        for p in pfc:
            ext[:, b, p, :] += rules[2][None, :]
        tgt = int(rng.integers(0, 4))
        for vn in v1:
            ext[2 : T_CUE - 2, b, vn, :] += vis[tgt][None, :]
        dists = [c for c in range(4) if c != tgt]
        for j in range(N_TRIALS):
            t0 = T_CUE + j * T_TRIAL
            arr = (b + j) % 2 == 1
            conj = ((b // 2) + j) % 2 == 1
            is_arr[b, j] = 1.0 if arr else 0.0
            is_conj[b, j] = 1.0 if conj else 0.0
            present = (j >= 2) and (rng.random() < 0.50)
            if present:
                lbl[b, j] = 1.0
                item = tgt
            else:
                item = int(rng.choice(dists))
            for vn in v1:
                ext[t0 : t0 + T_ON, b, vn, :] += vis[item][None, :]
            if arr:
                for ex in vex:
                    ext[t0 : t0 + T_ON + 1, b, ex, :] += load_vec[None, :]
            if conj:
                for fn in fef:
                    ext[t0 : t0 + T_ON + 2, b, fn, :] += conj_vec[None, :]
                for ex in vex[:4]:
                    ext[t0 : t0 + T_ON + 1, b, ex, :] += 0.6 * conj_vec[None, :]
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
        params,
        m_n,
        v_n,
    )
    return p_n, (m_n, v_n, step_n), gnorm


def _build_seeg_ext_seq(
    seeg_p: SeegMonitorParams,
    stim_btf: jax.Array,
    n_regions: int,
    a1_idx: jax.Array,
    pfc_idx: jax.Array,
    speech_rule: jax.Array,
) -> jax.Array:
    """Project numeric speech features `(B, T, F)` into `(T, B, N, d_model)` external drive."""
    stim_tbf = jnp.swapaxes(stim_btf, 0, 1)  # (T, B, F)
    aud_drive = jnp.einsum("tbf,fd->tbd", stim_tbf, seeg_p.W_speech_in)  # (T, B, d_model)
    T, B, dm = aud_drive.shape
    ext = jnp.zeros((T, B, n_regions, dm), dtype=jnp.float32)
    ext = ext.at[:, :, a1_idx, :].add(aud_drive[:, :, None, :])
    ext = ext.at[:, :, pfc_idx, :].add(speech_rule[None, None, None, :])
    return ext


def _seeg_temporal_corr_and_mse(
    pred_tbn: jax.Array,
    tgt_tbn: jax.Array,
    parcel_weight: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Compute per-parcel temporal Pearson r across `(T, B)` and weighted (corr_loss, mse)."""
    # Flatten (T, B) -> (M, N) per parcel (or mean across B of per-epoch temporal r)
    p_c = pred_tbn - jnp.mean(pred_tbn, axis=0, keepdims=True)
    t_c = tgt_tbn - jnp.mean(tgt_tbn, axis=0, keepdims=True)
    num = jnp.sum(p_c * t_c, axis=0)  # (B, N)
    den = jnp.sqrt(jnp.sum(p_c ** 2, axis=0) * jnp.sum(t_c ** 2, axis=0) + 1e-8)
    r_bn = num / den
    r_parcel = jnp.mean(r_bn, axis=0)  # (N,)
    w_norm = parcel_weight / (jnp.sum(parcel_weight) + 1e-8)
    corr_loss = 1.0 - jnp.sum(w_norm * r_parcel)
    mse_parcel = jnp.mean((pred_tbn - tgt_tbn) ** 2, axis=(0, 1))
    mse_loss = jnp.sum(w_norm * mse_parcel)
    return corr_loss, mse_loss, r_parcel


def evaluate_multitask(
    params: UnifiedParams,
    static: MultiTaskStatic,
    hp: MultiTaskCTMHSAHyperparameters,
    max_lag: int,
    cfg: MultiTaskTrainerConfig,
    openneuro_data: Dict[str, jax.Array],
    seeg_data: Dict[str, jax.Array],
    L_eeg: jax.Array,
    vis_extra: Tuple[int, ...],
    eval_batches_open: Tuple[Any, Any, Any],
) -> Dict[str, Any]:
    """Evaluate ONE shared model on strictly held-out OpenNeuro + anonymized sEEG splits."""
    n_regions = hp.n_regions
    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    aud_temp_idx = onp.array([i for i in AUDITORY_TEMPORAL_NODES if i < n_regions], dtype=onp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j, triu_j_j = jnp.asarray(triu_i, dtype=jnp.int32), jnp.asarray(triu_j, dtype=jnp.int32)
    _, _, _, rules = _make_task_banks(hp.d_model)
    speech_rule = jnp.asarray(rules[3], dtype=jnp.float32)

    def _masked_mean(arr, mask):
        w = mask[..., None]
        return jnp.sum(arr * w, axis=(0, 1)) / (jnp.sum(w) + 1e-6)

    def _fc_corr(bold_tbn, emp_fc):
        X = bold_tbn.reshape(-1, n_regions)
        Xc = X - jnp.mean(X, axis=0, keepdims=True)
        Xn = Xc / (jnp.linalg.norm(Xc, axis=0, keepdims=True) + 1e-6)
        fc_sim = Xn.T @ Xn
        return _cos_sim(fc_sim[triu_i_j, triu_j_j], emp_fc[triu_i_j, triu_j_j])

    def _trial_feats(p_core, ext_b):
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(p_core, static, st0, ext_b, hp, use_checkpoint=False)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        logits = p_core.readout_scale * resp + p_core.readout_bias
        bold_drive = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bold_tr = jnp.swapaxes(jnp.mean(bold_drive[win_idx, :, :], axis=1), 0, 1)
        erp_drive = diag.y[..., 0] + 0.5 * diag.hga_dendritic
        erp_tr = jnp.swapaxes(jnp.mean(erp_drive[win_idx, :, :], axis=1), 0, 1)
        return jax.nn.sigmoid(logits)[:, 2:], bold_tr[:, 2:], erp_tr[:, 2:], bold_drive[T_CUE:]

    ev116, ev148, ev3500 = eval_batches_open
    with jax.default_matmul_precision(cfg.matmul_precision):
        p1, b1, erp1, bs1 = _trial_feats(params.core, ev116[0])
        p2, b2, _, bs2 = _trial_feats(params.core, ev148[0])
        p3, b3, _, bs3 = _trial_feats(params.core, ev3500[0])

        # sEEG held-out validation epochs (unseen story tail)
        stim_val = seeg_data["stim_epochs_val"]  # (N_val, T_ep, 16)
        ext_seeg = _build_seeg_ext_seq(
            params.seeg, stim_val, n_regions, a1_idx, pfc_idx, speech_rule
        )
        st0_s = make_zero_state(stim_val.shape[0], hp, max_lag)
        _, diag_s = rollout_multitask(params.core, static, st0_s, ext_seeg, hp, use_checkpoint=False)
        w0 = cfg.seeg_warmup_steps
        raw_s = diag_s.hga_dendritic[w0:] + params.seeg.seeg_y_mix * diag_s.y[w0:, :, :, 0]
        pred_s = params.seeg.seeg_scale[None, None, :] * raw_s + params.seeg.seeg_bias[None, None, :]
        jax.block_until_ready(pred_s)

    # OpenNeuro held-out metrics
    t1 = ev116[1][:, 2:]
    glm1 = _masked_mean(b1, t1) - _masked_mean(b1, 1.0 - t1)
    p300_s = L_eeg @ (_masked_mean(erp1, t1) - _masked_mean(erp1, 1.0 - t1))
    m116 = {
        "beh_auroc": round(_compute_auroc_np(onp.asarray(p1), onp.asarray(t1)), 4),
        "test_glm_tgt_std_cos": round(float(_cos_sim(glm1, openneuro_data["d116_test_glm_tgt_std"])), 4),
        "test_p300_topo_cos": round(float(_cos_sim(p300_s, openneuro_data["d116_test_p300"])), 4),
        "test_fc_r": round(float(_fc_corr(bs1, openneuro_data["d116_test_fc"])), 4),
    }

    t2, lu2 = ev148[1][:, 2:], ev148[2][:, 2:]
    d2 = jnp.clip(1.0 - t2 - lu2, 0.0, 1.0)
    glm2_td = _masked_mean(b2, t2) - _masked_mean(b2, d2)
    glm2_ld = _masked_mean(b2, lu2) - _masked_mean(b2, d2)
    p2_np, t2_np, lu2_np = onp.asarray(p2), onp.asarray(t2), onp.asarray(lu2)
    auroc_tl = _compute_auroc_np(
        onp.concatenate([p2_np[t2_np > 0.5], p2_np[lu2_np > 0.5]]),
        onp.concatenate([onp.ones(int((t2_np > 0.5).sum())), onp.zeros(int((lu2_np > 0.5).sum()))]),
    )
    m148 = {
        "beh_auroc": round(_compute_auroc_np(p2_np, t2_np), 4),
        "beh_tgt_vs_lure_auroc": round(auroc_tl, 4),
        "test_glm_tgt_dist_cos": round(float(_cos_sim(glm2_td, openneuro_data["d148_test_glm_tgt_dist"])), 4),
        "test_glm_lure_dist_cos": round(float(_cos_sim(glm2_ld, openneuro_data["d148_test_glm_lure_dist"])), 4),
        "test_fc_r": round(float(_fc_corr(bs2, openneuro_data["d148_test_fc"])), 4),
    }

    t3, arr3, conj3 = ev3500[1][:, 2:], ev3500[2][:, 2:], ev3500[3][:, 2:]
    glm3_as = _masked_mean(b3, arr3) - _masked_mean(b3, 1.0 - arr3)
    glm3_cf = _masked_mean(b3, conj3) - _masked_mean(b3, 1.0 - conj3)
    m3500 = {
        "beh_auroc": round(_compute_auroc_np(onp.asarray(p3), onp.asarray(t3)), 4),
        "test_glm_arr_sng_cos": round(float(_cos_sim(glm3_as, openneuro_data["d3500_test_glm_arr_sng"])), 4),
        "test_glm_conj_feat_cos": round(float(_cos_sim(glm3_cf, openneuro_data["d3500_test_glm_conj_feat"])), 4),
        "test_fc_r": round(float(_fc_corr(bs3, openneuro_data["d3500_test_fc"])), 4),
    }

    # sEEG held-out metrics (both train-cohort tail & unseen-subject cohort tail!)
    pw = seeg_data["parcel_weight"]
    cov = onp.asarray(seeg_data["parcel_covered_mask"]).astype(bool)
    split_r = onp.asarray(seeg_data["parcel_split_r"])

    tgt_val_tr = jnp.swapaxes(seeg_data["hga_epochs_val_train_cohort"], 0, 1)[w0:]
    tgt_val_un = jnp.swapaxes(seeg_data["hga_epochs_val_unseen_cohort"], 0, 1)[w0:]
    _, mse_tr, r_tr_p = _seeg_temporal_corr_and_mse(pred_s, tgt_val_tr, pw)
    _, mse_un, r_un_p = _seeg_temporal_corr_and_mse(pred_s, tgt_val_un, pw)
    r_tr_np = onp.asarray(r_tr_p)
    r_un_np = onp.asarray(r_un_p)

    # Top-10 most reliable parcels by human split-half r
    cov_idx = onp.where(cov)[0]
    top10_idx = cov_idx[onp.argsort(split_r[cov_idx])[-min(10, len(cov_idx)) :]] if len(cov_idx) else onp.array([], dtype=onp.int32)
    aud_cov = [i for i in aud_temp_idx if cov[i]]

    m_seeg = {
        "val_tail_r_covered_traincohort": round(float(onp.mean(r_tr_np[cov])), 4) if cov.any() else 0.0,
        "val_tail_r_covered_unseencohort": round(float(onp.mean(r_un_np[cov])), 4) if cov.any() else 0.0,
        "val_tail_r_top10_traincohort": round(float(onp.mean(r_tr_np[top10_idx])), 4) if len(top10_idx) else 0.0,
        "val_tail_r_top10_unseencohort": round(float(onp.mean(r_un_np[top10_idx])), 4) if len(top10_idx) else 0.0,
        "val_tail_r_aud_temp_unseencohort": round(float(onp.mean(r_un_np[aud_cov])), 4) if aud_cov else 0.0,
        "human_split_r_top10_ceiling": round(float(onp.mean(split_r[top10_idx])), 4) if len(top10_idx) else 0.0,
        "val_tail_mse_unseencohort": round(float(mse_un), 4),
    }
    return {
        "ds000116_test": m116,
        "ds000148_test": m148,
        "ds003500_test": m3500,
        "seeg_speech_val": m_seeg,
    }


def train_multitask(
    cfg: MultiTaskTrainerConfig,
    anatomy: Dict[str, Any],
    openneuro_npz: Dict[str, onp.ndarray],
    seeg_npz: Dict[str, onp.ndarray],
    verbose: bool = True,
) -> Tuple[UnifiedParams, Dict[str, Any]]:
    """Run unified 4-task GPU training with per-task normalized gradient balancing."""
    t_start = time.perf_counter()
    c_anat = anatomy["c_anat"]
    lengths = anatomy["lengths"]
    h_lvl = anatomy["h_lvl"]
    ras_17 = anatomy["ras_17"]
    vis_extra = anatomy["vis_extra"]
    n_regions = int(c_anat.shape[0])

    open_dev = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in openneuro_npz.items()}
    seeg_dev = {
        k: jnp.asarray(v, dtype=jnp.bool_ if v.dtype == onp.bool_ else jnp.float32)
        for k, v in seeg_npz.items()
    }
    L_eeg = build_dipole_eeg_leadfield(ras_17, onp.asarray(openneuro_npz["d116_eeg_xyz"]))

    n_speech_feats = int(seeg_npz["stim_epochs_train"].shape[-1])
    params, static, hp, max_lag = init_unified_params(
        cfg, jax.random.PRNGKey(cfg.seed), c_anat, lengths, h_lvl, n_speech_feats=n_speech_feats
    )

    m1_idx = jnp.asarray([i for i in M1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    a1_idx = jnp.asarray([i for i in A1_NODES if i < n_regions] or [0], dtype=jnp.int32)
    pfc_idx = jnp.asarray([i for i in PFC_NODES if i < n_regions] or [min(2, n_regions - 1)], dtype=jnp.int32)
    win_idx = jnp.asarray(
        [onp.arange(T_CUE + j * T_TRIAL + 2, T_CUE + j * T_TRIAL + 7) for j in range(N_TRIALS)]
    )
    triu_i, triu_j = onp.triu_indices(n_regions, k=1)
    triu_i_j, triu_j_j = jnp.asarray(triu_i, dtype=jnp.int32), jnp.asarray(triu_j, dtype=jnp.int32)
    _, _, _, rules = _make_task_banks(hp.d_model)
    speech_rule = jnp.asarray(rules[3], dtype=jnp.float32)

    def _masked_mean(arr, mask):
        w = mask[..., None]
        return jnp.sum(arr * w, axis=(0, 1)) / (jnp.sum(w) + 1e-6)

    def _bce(logits, tgt, pos_w=2.0):
        bce = jnp.maximum(logits, 0.0) - logits * tgt + jnp.logaddexp(0.0, -jnp.abs(logits))
        return jnp.mean(bce * jnp.where(tgt > 0.5, pos_w, 1.0))

    def _fc_corr(bold_tbn, emp_fc):
        X = bold_tbn.reshape(-1, n_regions)
        Xc = X - jnp.mean(X, axis=0, keepdims=True)
        Xn = Xc / (jnp.linalg.norm(Xc, axis=0, keepdims=True) + 1e-6)
        fc_sim = Xn.T @ Xn
        return _cos_sim(fc_sim[triu_i_j, triu_j_j], emp_fc[triu_i_j, triu_j_j])

    def _trial_feats(p_core, ext_b):
        st0 = make_zero_state(ext_b.shape[1], hp, max_lag)
        _, diag = rollout_multitask(p_core, static, st0, ext_b, hp, use_checkpoint=True)
        m1 = jnp.mean(diag.y[:, :, m1_idx, 0], axis=-1)
        resp = jnp.mean(m1[win_idx, :], axis=1).T
        logits = p_core.readout_scale * resp + p_core.readout_bias
        bold_drive = diag.hga_dendritic + 0.5 * jnp.sqrt(jnp.mean(diag.y ** 2, axis=-1) + 1e-8)
        bold_tr = jnp.swapaxes(jnp.mean(bold_drive[win_idx, :, :], axis=1), 0, 1)
        erp_drive = diag.y[..., 0] + 0.5 * diag.hga_dendritic
        erp_tr = jnp.swapaxes(jnp.mean(erp_drive[win_idx, :, :], axis=1), 0, 1)
        return logits, bold_tr, erp_tr, bold_drive[T_CUE:]

    def loss_116(up: UnifiedParams, ext_b, lbl_b):
        logits, bold_tr, erp_tr, bold_seq = _trial_feats(up.core, ext_b)
        tgt = lbl_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=2.5)
        b_v, e_v = bold_tr[:, 2:], erp_tr[:, 2:]
        glm_sim = _masked_mean(b_v, tgt) - _masked_mean(b_v, 1.0 - tgt)
        l_glm = 1.0 - _cos_sim(glm_sim, open_dev["d116_train_glm_tgt_std"])
        p300_scalp = L_eeg @ (_masked_mean(e_v, tgt) - _masked_mean(e_v, 1.0 - tgt))
        l_eeg = 1.0 - _cos_sim(p300_scalp, open_dev["d116_train_p300"])
        l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d116_train_fc"])
        return l_beh + 0.50 * l_glm + 0.35 * l_eeg + 0.25 * l_fc

    def loss_148(up: UnifiedParams, ext_b, lbl_b, lure_b):
        logits, bold_tr, _, bold_seq = _trial_feats(up.core, ext_b)
        tgt, lure = lbl_b[:, 2:], lure_b[:, 2:]
        dist = jnp.clip(1.0 - tgt - lure, 0.0, 1.0)
        l_beh = _bce(logits[:, 2:], tgt, pos_w=2.0)
        b_v = bold_tr[:, 2:]
        glm_td = _masked_mean(b_v, tgt) - _masked_mean(b_v, dist)
        glm_ld = _masked_mean(b_v, lure) - _masked_mean(b_v, dist)
        l_glm = 0.35 * (1.0 - _cos_sim(glm_td, open_dev["d148_train_glm_tgt_dist"])) + \
                0.35 * (1.0 - _cos_sim(glm_ld, open_dev["d148_train_glm_lure_dist"]))
        l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d148_train_fc"])
        return l_beh + l_glm + 0.25 * l_fc

    def loss_3500(up: UnifiedParams, ext_b, lbl_b, arr_b, conj_b):
        logits, bold_tr, _, bold_seq = _trial_feats(up.core, ext_b)
        tgt, arr, conj = lbl_b[:, 2:], arr_b[:, 2:], conj_b[:, 2:]
        l_beh = _bce(logits[:, 2:], tgt, pos_w=1.5)
        b_v = bold_tr[:, 2:]
        glm_as = _masked_mean(b_v, arr) - _masked_mean(b_v, 1.0 - arr)
        glm_cf = _masked_mean(b_v, conj) - _masked_mean(b_v, 1.0 - conj)
        l_glm = 0.35 * (1.0 - _cos_sim(glm_as, open_dev["d3500_train_glm_arr_sng"])) + \
                0.35 * (1.0 - _cos_sim(glm_cf, open_dev["d3500_train_glm_conj_feat"]))
        l_fc = 1.0 - _fc_corr(bold_seq, open_dev["d3500_train_fc"])
        return l_beh + l_glm + 0.25 * l_fc

    seeg_t_ep = int(seeg_npz["stim_epochs_train"].shape[1])
    seeg_blk = cfg.seeg_checkpoint_block if (cfg.seeg_checkpoint_block > 1 and seeg_t_ep % cfg.seeg_checkpoint_block == 0) else 0
    pw_dev = seeg_dev["parcel_weight"]

    def loss_seeg(up: UnifiedParams, stim_btf, hga_btn):
        ext_s = _build_seeg_ext_seq(up.seeg, stim_btf, n_regions, a1_idx, pfc_idx, speech_rule)
        st0 = make_zero_state(stim_btf.shape[0], hp, max_lag)
        _, diag = rollout_multitask(
            up.core, static, st0, ext_s, hp,
            use_checkpoint=True, checkpoint_block=seeg_blk, inner_checkpoint=True,
        )
        w0 = cfg.seeg_warmup_steps
        raw = diag.hga_dendritic[w0:] + up.seeg.seeg_y_mix * diag.y[w0:, :, :, 0]
        pred = up.seeg.seeg_scale[None, None, :] * raw + up.seeg.seeg_bias[None, None, :]
        tgt = jnp.swapaxes(hga_btn, 0, 1)[w0:]
        l_corr, l_mse, _ = _seeg_temporal_corr_and_mse(pred, tgt, pw_dev)
        return l_corr + 0.25 * l_mse

    def _norm_tree(g):
        nrm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)) + 1e-12)
        return jax.tree_util.tree_map(lambda x: x / nrm, g)

    active_weights = (cfg.w_116, cfg.w_148, cfg.w_3500, cfg.w_seeg)
    w_sum_active = max(sum(active_weights), 1e-8)

    with jax.default_matmul_precision(cfg.matmul_precision):
        @jax.jit
        def train_step(up, opt_st, b116, b148, b3500, bseeg, lr):
            grads_acc = jax.tree_util.tree_map(jnp.zeros_like, up)
            l1 = l2 = l3 = l4 = jnp.float32(0.0)
            if cfg.w_116 > 0.0:
                l1, g1 = jax.value_and_grad(loss_116)(up, *b116)
                g1_u = _norm_tree(g1) if cfg.balanced_grad else g1
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_116 / w_sum_active) * b, grads_acc, g1_u)
            if cfg.w_148 > 0.0:
                l2, g2 = jax.value_and_grad(loss_148)(up, *b148)
                g2_u = _norm_tree(g2) if cfg.balanced_grad else g2
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_148 / w_sum_active) * b, grads_acc, g2_u)
            if cfg.w_3500 > 0.0:
                l3, g3 = jax.value_and_grad(loss_3500)(up, *b3500)
                g3_u = _norm_tree(g3) if cfg.balanced_grad else g3
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_3500 / w_sum_active) * b, grads_acc, g3_u)
            if cfg.w_seeg > 0.0:
                l4, g4 = jax.value_and_grad(loss_seeg)(up, *bseeg)
                g4_u = _norm_tree(g4) if cfg.balanced_grad else g4
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + (cfg.w_seeg / w_sum_active) * b, grads_acc, g4_u)
            up_n, opt_n, gn = _adamw_step(
                up, grads_acc, opt_st, lr=lr, clip_norm=cfg.clip_norm, wd=cfg.weight_decay
            )
            return up_n, opt_n, (l1, l2, l3, l4), gn

        # Fixed held-out evaluation batches for OpenNeuro tasks
        rng_ev = onp.random.default_rng(777)
        ev_b = min(32, max(16, cfg.batch_openneuro * 2))
        ev_open = (
            sample_ds000116_batch(rng_ev, ev_b, cfg.d_model, n_regions),
            sample_ds000148_batch(rng_ev, ev_b, cfg.d_model, n_regions),
            sample_ds003500_batch(rng_ev, ev_b, cfg.d_model, vis_extra, n_regions),
        )

        stim_tr_np = onp.asarray(seeg_npz["stim_epochs_train"], dtype=onp.float32)
        hga_tr_np = onp.asarray(seeg_npz["hga_epochs_train"], dtype=onp.float32)
        n_seeg_tr = stim_tr_np.shape[0]

        opt_st = _adamw_init(params)
        rng_tr = onp.random.default_rng(cfg.seed + 100)
        step_ms = []
        loss_trace = []
        eval_history = []

        for s in range(cfg.n_steps):
            b116 = sample_ds000116_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b148 = sample_ds000148_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, n_regions)
            b3500 = sample_ds003500_batch(rng_tr, cfg.batch_openneuro, cfg.d_model, vis_extra, n_regions)
            idx_s = rng_tr.integers(0, n_seeg_tr, size=(cfg.batch_seeg,))
            bseeg = (jnp.asarray(stim_tr_np[idx_s]), jnp.asarray(hga_tr_np[idx_s]))

            if s < cfg.warmup_steps:
                lr_v = cfg.lr_max * (s + 1) / max(cfg.warmup_steps, 1)
            else:
                cos_d = 0.5 * (1.0 + onp.cos(onp.pi * (s - cfg.warmup_steps) / max(cfg.n_steps - cfg.warmup_steps, 1)))
                lr_v = cfg.lr_min + (cfg.lr_max - cfg.lr_min) * cos_d

            t0 = time.perf_counter()
            params, opt_st, (l1, l2, l3, l4), gn = train_step(
                params, opt_st, b116, b148, b3500, bseeg, jnp.float32(lr_v)
            )
            jax.block_until_ready(l1)
            if s >= 1:
                step_ms.append((time.perf_counter() - t0) * 1000.0)

            if s == 0 or (s + 1) % max(cfg.eval_every, 1) == 0 or s == cfg.n_steps - 1:
                loss_trace.append({
                    "step": int(s),
                    "l116": round(float(l1), 4),
                    "l148": round(float(l2), 4),
                    "l3500": round(float(l3), 4),
                    "lseeg": round(float(l4), 4),
                    "gnorm": round(float(gn), 4),
                })
                if verbose:
                    print(
                        f"step {s:4d}/{cfg.n_steps} | l116={float(l1):.3f} l148={float(l2):.3f} "
                        f"l3500={float(l3):.3f} lseeg={float(l4):.3f} | gn={float(gn):.3f}",
                        flush=True,
                    )

        final_eval = evaluate_multitask(
            params, static, hp, max_lag, cfg, open_dev, seeg_dev, L_eeg, vis_extra, ev_open
        )
        eval_history.append({"step": cfg.n_steps, **final_eval})

    mem = jax.devices()[0].memory_stats() or {}
    report = {
        "config": cfg._asdict(),
        "device": str(jax.devices()[0]),
        "max_lag": int(max_lag),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "step_median_ms": round(float(onp.median(step_ms)), 1) if step_ms else 0.0,
        "peak_vram_mb": round(mem.get("peak_bytes_in_use", 0) / (1024 ** 2), 1),
        "loss_trace": loss_trace,
        "final_eval": final_eval,
    }
    return params, report


def save_multitask_checkpoint(
    out_npz: str,
    params: UnifiedParams,
    cfg: MultiTaskTrainerConfig,
    report: Optional[Dict[str, Any]] = None,
) -> str:
    """Save UnifiedParams + config/metrics cleanly as a portable `.npz` (no pickle)."""
    arrays = {}
    for k in params.core._fields:
        arrays[f"core__{k}"] = onp.asarray(getattr(params.core, k))
    for k in params.seeg._fields:
        arrays[f"seeg__{k}"] = onp.asarray(getattr(params.seeg, k))
    arrays["meta__config_json"] = onp.array(json.dumps(cfg._asdict()))
    if report is not None:
        arrays["meta__report_json"] = onp.array(json.dumps(report))
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    onp.savez_compressed(out_npz, **arrays)
    return out_npz


def load_multitask_checkpoint(ckpt_npz: str) -> Tuple[UnifiedParams, MultiTaskTrainerConfig, Dict[str, Any]]:
    """Load UnifiedParams, config, and optional report from `.npz` checkpoint."""
    d = onp.load(ckpt_npz, allow_pickle=False)
    core = MultiTaskParams(**{k: jnp.asarray(d[f"core__{k}"]) for k in MultiTaskParams._fields})
    seeg = SeegMonitorParams(**{k: jnp.asarray(d[f"seeg__{k}"]) for k in SeegMonitorParams._fields})
    cfg = MultiTaskTrainerConfig(**json.loads(str(d["meta__config_json"])))
    rep = json.loads(str(d["meta__report_json"])) if "meta__report_json" in d.files else {}
    return UnifiedParams(core=core, seeg=seeg), cfg, rep
